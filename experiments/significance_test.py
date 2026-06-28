# experiments/significance_test.py
"""
Runs AMARS vs each baseline across 10 corruption seeds per column.
Reports Wilcoxon signed-rank p-values for each baseline comparison.
"""
import os
import sys
import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from config import DATASETS, DIRTY_DIR, RESULTS_DIR, RANDOM_SEED
from data_loader import load_dataset, get_target_cols
from agents.repair_agents import get_numeric_agents
from agents.repair_agents import MeanRepairAgent, MedianRepairAgent, KNNRepairAgent, RegressionRepairAgent
from agents.trust_agent import TrustAgent
from agents.selection_agent import SelectionAgent
from experiments.metrics import MetricsEngine

np.random.seed(RANDOM_SEED)
os.makedirs(RESULTS_DIR, exist_ok=True)

N_SEEDS     = 10
CORRUPTION  = 0.10
trust_agent = TrustAgent()
selector    = SelectionAgent(min_trust_threshold=0.70)
engine      = MetricsEngine()

BASELINES = {
    "always_mean":       MeanRepairAgent(),
    "always_median":     MedianRepairAgent(),
    "always_knn":        KNNRepairAgent(),
    "always_regression": RegressionRepairAgent(),
}

all_rows = []

for dataset_name in DATASETS:
    target_cols = get_target_cols(dataset_name)
    df_original = load_dataset(dataset_name)

    for col in target_cols.get("numeric", []):
        if col not in df_original.columns:
            continue

        print(f"\n── {dataset_name}/{col} ({N_SEEDS} seeds) ──")

        amars_maes = {bl: [] for bl in BASELINES}
        bl_maes    = {bl: [] for bl in BASELINES}

        for seed in range(N_SEEDS):
            np.random.seed(RANDOM_SEED + seed)

            valid_idx   = df_original[df_original[col].notna()].index
            n_missing   = max(1, int(len(valid_idx) * CORRUPTION))
            missing_idx = np.random.choice(valid_idx, size=n_missing, replace=False)

            ground_truth = df_original.loc[missing_idx, col].copy()
            df_dirty     = df_original.copy()
            df_dirty.loc[missing_idx, col] = np.nan

            actual = list(ground_truth.values)

            # AMARS
            agents   = get_numeric_agents()
            repaired = {
                name: agent.repair(df_dirty, col)
                for name, agent in agents.items()
            }
            scores = {
                name: trust_agent.calculate_trust_score(
                    df_dirty, rdf, col, name, all_repaired=repaired
                )
                for name, rdf in repaired.items()
            }
            try:
                best_method, _ = selector.select_best_repair(scores)
            except ValueError:
                best_method = max(scores, key=scores.get)

            amars_preds = [repaired[best_method].loc[idx, col] for idx in missing_idx]
            amars_mae   = engine.calculate_mae(actual, amars_preds)

            # Baselines
            for bl_name, bl_agent in BASELINES.items():
                bl_df    = bl_agent.repair(df_dirty, col)
                bl_preds = [bl_df.loc[idx, col] for idx in missing_idx]
                bl_mae   = engine.calculate_mae(actual, bl_preds)

                amars_maes[bl_name].append(amars_mae)
                bl_maes[bl_name].append(bl_mae)

        # Wilcoxon test per baseline
        for bl_name in BASELINES:
            a = np.array(amars_maes[bl_name])
            b = np.array(bl_maes[bl_name])
            diff = b - a  # positive = AMARS better

            try:
                if np.all(diff == 0):
                    stat, p = 0.0, 1.0
                else:
                    stat, p = wilcoxon(diff, alternative="greater")
            except Exception:
                stat, p = 0.0, 1.0

            win_rate = (a < b).mean()
            avg_improvement = ((b - a) / (b + 1e-9) * 100).mean()
            sig = "***" if p < 0.001 else ("**" if p < 0.01 else ("*" if p < 0.05 else "ns"))

            print(f"  vs {bl_name:20s}: win={win_rate:.0%}  avg_imp={avg_improvement:.1f}%  p={p:.4f} {sig}")

            all_rows.append({
                "Dataset":         dataset_name,
                "Column":          col,
                "Baseline":        bl_name,
                "WinRate":         round(win_rate, 3),
                "Avg_MAE_Imp%":    round(avg_improvement, 2),
                "Wilcoxon_p":      round(p, 4),
                "Significant":     sig,
                "AMARS_MAE_mean":  round(a.mean(), 4),
                "BL_MAE_mean":     round(b.mean(), 4),
            })

# Summary
print(f"\n{'='*70}")
print("STATISTICAL SIGNIFICANCE SUMMARY")
print(f"{'='*70}")

df_sig = pd.DataFrame(all_rows)

print("\n── Significance by baseline (aggregated) ────────────────")
for bl in BASELINES:
    subset = df_sig[df_sig["Baseline"] == bl]
    sig_count = (subset["Wilcoxon_p"] < 0.05).sum()
    avg_win   = subset["WinRate"].mean()
    avg_imp   = subset["Avg_MAE_Imp%"].mean()
    print(f"  {bl:22s}: {sig_count}/{len(subset)} significant (p<0.05) | avg win={avg_win:.0%} | avg imp={avg_imp:.1f}%")

print("\n── Full results ─────────────────────────────────────────")
print(df_sig.to_string(index=False))

out_path = os.path.join(RESULTS_DIR, "significance_tests.csv")
df_sig.to_csv(out_path, index=False)
print(f"\nExported → {out_path}")
