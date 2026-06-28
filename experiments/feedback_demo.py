# experiments/feedback_demo.py
"""
Demonstrates AMARS adaptive feedback loop across 10 simulated runs.
Starts with a deliberately wrong prior (KNN inflated, regression deflated)
to show AMARS self-correcting without human intervention.

Key fix: feedback records ALL agents each run, penalising poor MAE performers.
"""
import os
import sys
import json
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from config import RESULTS_DIR, RANDOM_SEED
from data_loader import load_dataset
from agents.repair_agents import get_numeric_agents
from agents.trust_agent import TrustAgent
from agents.selection_agent import SelectionAgent
from agents.feedback_agent import FeedbackAgent
from experiments.metrics import MetricsEngine

os.makedirs(RESULTS_DIR, exist_ok=True)

RUNS            = 10
CORRUPTION      = 0.10
DATASETS_TO_USE = ["titanic", "heart", "churn"]
COLUMN_MAP      = {"titanic": "Age", "heart": "age", "churn": "tenure"}

engine   = MetricsEngine()
selector = SelectionAgent(min_trust_threshold=0.70)

fb_path = os.path.join(RESULTS_DIR, "feedback_demo_log.json")
if os.path.exists(fb_path):
    os.remove(fb_path)


class DemoFeedbackAgent(FeedbackAgent):
    """
    Starts with wrong priors. Updates based on whether each agent's
    MAE is better or worse than the median MAE across all agents.
    This lets the system learn from comparative performance,
    not just binary pass/fail.
    """

    def __init__(self):
        self.log = []
        self._priors = {
            "mean":       0.65,
            "median":     0.70,
            "knn":        0.95,   # inflated
            "regression": 0.60,   # deflated
        }

    def record_all(self, column, agent_maes: dict):
        """
        Record performance for ALL agents.
        Agents with MAE below median are marked as passing,
        those above are marked as failing.
        """
        median_mae = np.median(list(agent_maes.values()))
        for method, mae in agent_maes.items():
            passed = bool(mae <= median_mae)
            self.log.append({
                "column":           column,
                "method":           method,
                "mae":              mae,
                "validation_passed": passed,
            })
        self._save()

    def updated_reliability(self) -> dict:
        defaults = dict(self._priors)
        recent   = self.log[-40:]  # last 40 entries = ~13 runs × 3 agents
        if not recent:
            return defaults

        from collections import defaultdict
        passes = defaultdict(list)
        for e in recent:
            passes[e["method"]].append(float(e["validation_passed"]))

        updated = dict(defaults)
        for method, results in passes.items():
            pass_rate = sum(results) / len(results)
            prior     = defaults.get(method, 0.70)
            # Strong update: 80% learned, 20% prior
            updated[method] = round(0.80 * pass_rate + 0.20 * prior, 4)

        # Update internal priors so they drift over time
        self._priors = updated
        return updated

    def _save(self):
        with open(fb_path, "w") as f:
            json.dump(self.log, f, indent=2)


feedback_agent  = DemoFeedbackAgent()
all_run_results = []

print("=" * 65)
print("AMARS — Feedback Loop Demonstration (Bad Prior Recovery)")
print(f"Datasets: {DATASETS_TO_USE}  |  Runs: {RUNS}")
print("Starting: KNN=0.95 (inflated)  Regression=0.60 (deflated)")
print("=" * 65)

for run in range(1, RUNS + 1):
    print(f"\n{'─'*65}")
    print(f"RUN {run}/{RUNS}  (seed={RANDOM_SEED + run})")
    print(f"{'─'*65}")

    np.random.seed(RANDOM_SEED + run)

    for dataset_name in DATASETS_TO_USE:
        col = COLUMN_MAP[dataset_name]
        df  = load_dataset(dataset_name)

        # Corrupt
        valid_idx   = df[df[col].notna()].index
        n_missing   = max(1, int(len(valid_idx) * CORRUPTION))
        missing_idx = np.random.choice(valid_idx, size=n_missing, replace=False)
        ground_truth = df.loc[missing_idx, col].copy()
        df_dirty     = df.copy()
        df_dirty.loc[missing_idx, col] = np.nan

        # Get current reliability
        updated_reliability = feedback_agent.updated_reliability()
        trust_agent = TrustAgent()
        trust_agent.METHOD_RELIABILITY.update(updated_reliability)

        # Repair all agents
        agents   = get_numeric_agents()
        repaired = {
            name: agent.repair(df_dirty, col)
            for name, agent in agents.items()
        }

        # Score
        scores = {
            name: trust_agent.calculate_trust_score(
                df_dirty, rdf, col, name, all_repaired=repaired
            )
            for name, rdf in repaired.items()
        }

        # Select
        try:
            best_method, best_score = selector.select_best_repair(scores)
        except ValueError:
            best_method = max(scores, key=scores.get)
            best_score  = scores[best_method]

        # Evaluate ALL agents against ground truth
        actual    = list(ground_truth.values)
        agent_maes = {}
        for name, rdf in repaired.items():
            preds = [rdf.loc[idx, col] for idx in missing_idx]
            agent_maes[name] = engine.calculate_mae(actual, preds)

        best_mae  = agent_maes[best_method]
        best_rmse = engine.calculate_rmse(
            actual,
            [repaired[best_method].loc[idx, col] for idx in missing_idx]
        )

        knn_r = round(updated_reliability.get("knn", 0), 3)
        reg_r = round(updated_reliability.get("regression", 0), 3)

        print(f"  {dataset_name}/{col}:")
        print(f"    priors     → knn={knn_r}, regression={reg_r}")
        print(f"    trust      → { {k: round(v,4) for k,v in sorted(scores.items(), key=lambda x: -x[1])} }")
        print(f"    agent MAEs → { {k: round(v,2) for k,v in sorted(agent_maes.items(), key=lambda x: x[1])} }")
        print(f"    selected   → {best_method.upper()}  MAE={best_mae}  RMSE={best_rmse}")

        # Record feedback for ALL agents
        feedback_agent.record_all(col, agent_maes)

        all_run_results.append({
            "run":       run,
            "dataset":   dataset_name,
            "column":    col,
            "method":    best_method,
            "trust":     round(float(best_score), 4),
            "mae":       best_mae,
            "rmse":      best_rmse,
            "knn_prior": knn_r,
            "reg_prior": reg_r,
        })

# ── Summary ──────────────────────────────────────────────────
print(f"\n{'='*65}")
print("FEEDBACK LOOP SUMMARY")
print(f"{'='*65}")

df_runs = pd.DataFrame(all_run_results)

print("\n── Method selected per run ──────────────────────────")
pivot = df_runs.pivot_table(
    index="run",
    columns="dataset",
    values="method",
    aggfunc=lambda x: x.iloc[0]
)
print(pivot.to_string())

print("\n── KNN vs Regression prior evolution ────────────────")
prior_evo = df_runs.groupby("run")[["knn_prior", "reg_prior"]].first()
print(prior_evo.to_string())

print("\n── MAE of selected method per run ───────────────────")
pivot_mae = df_runs.pivot_table(
    index="run",
    columns="dataset",
    values="mae",
    aggfunc="mean"
).round(4)
print(pivot_mae.to_string())

print("\n── Method selection frequency ───────────────────────")
print(df_runs.groupby(["dataset", "method"]).size().to_string())

print("\n── Final reliability priors ─────────────────────────")
final = feedback_agent.updated_reliability()
for method, score in sorted(final.items()):
    print(f"  {method}: {score}")

out_path = os.path.join(RESULTS_DIR, "feedback_demo_results.csv")
df_runs.to_csv(out_path, index=False)
print(f"\nExported → {out_path}")