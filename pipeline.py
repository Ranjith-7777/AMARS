# pipeline.py
import os
import numpy as np
import pandas as pd

from config import DIRTY_DIR, RESULTS_DIR, RANDOM_SEED, MIN_TRUST_THRESHOLD
from agents.detection_agent import DetectionAgent
from agents.repair_agents import get_numeric_agents, get_categorical_agents
from agents.outlier_repair_agents import get_outlier_agents
from agents.type_repair_agents import get_type_agents
from agents.trust_agent import TrustAgent
from agents.selection_agent import SelectionAgent
from agents.validation_agent import ValidationAgent
from agents.trace_agent import TraceAgent
from agents.feedback_agent import FeedbackAgent
from experiments.metrics import MetricsEngine

np.random.seed(RANDOM_SEED)
os.makedirs(RESULTS_DIR, exist_ok=True)


def run_column_pipeline(
    dataset_name,
    df_dirty,
    column,
    col_type,
    feedback_agent,
    issue_type="missing_value",
    verbose=True,
):
    def vprint(*args):
        if verbose:
            print(*args)

    vprint(f"\n  ── Column: {column} ({col_type}, {issue_type}) ──────────────────")

    # ── 1. Detect ──────────────────────────────────────────
    detector = DetectionAgent(df_dirty)

    if issue_type == "missing_value":
        report = detector.detect_missing()
        if column not in report:
            vprint(f"  [SKIP] No missing values in {column}")
            return {}
        vprint(f"  Missing: {report[column]['count']} ({report[column]['percentage']}%)")

    elif issue_type == "outlier":
        report = detector.detect_outliers()
        if column not in report:
            vprint(f"  [SKIP] No outliers in {column}")
            return {}
        vprint(f"  Outliers: {report[column]['count']} ({report[column]['percentage']}%)")

    elif issue_type == "type_error":
        report = detector.detect_type_errors()
        if column not in report:
            vprint(f"  [SKIP] No type errors in {column}")
            return {}
        vprint(f"  Type errors: {report[column]['count']} ({report[column]['percentage']}%)")

    # ── 2. Select agents by issue type ─────────────────────
    if issue_type == "missing_value":
        agents = (
            get_numeric_agents() if col_type == "numeric"
            else get_categorical_agents()
        )
    elif issue_type == "outlier":
        agents = get_outlier_agents()
    elif issue_type == "type_error":
        agents = get_type_agents()
    else:
        vprint(f"  [SKIP] Unknown issue type: {issue_type}")
        return {}

    # ── 3. Repair ───────────────────────────────────────────
    repaired = {name: agent.repair(df_dirty, column) for name, agent in agents.items()}

    # ── 4. Trust scoring ────────────────────────────────────
    updated_reliability = feedback_agent.updated_reliability()
    trust_agent = TrustAgent()
    trust_agent.METHOD_RELIABILITY.update(updated_reliability)

    scores     = {}
    breakdowns = {}
    for name, rdf in repaired.items():
        scores[name]     = trust_agent.calculate_trust_score(
            df_dirty, rdf, column, name,
            all_repaired=repaired,
            issue_type=issue_type,
        )
        breakdowns[name] = trust_agent.score_breakdown(
            df_dirty, rdf, column, name,
            all_repaired=repaired,
            issue_type=issue_type,
        )

    # ── 5. Selection ────────────────────────────────────────
    # Outlier repair is inherently more disruptive � use lower threshold
        threshold = 0.50 if issue_type == "outlier" else MIN_TRUST_THRESHOLD
        selector = SelectionAgent(min_trust_threshold=threshold)
    try:
        best_method, best_score = selector.select_best_repair(scores)
    except ValueError:
        best_method = max(scores, key=scores.get)
        best_score  = scores[best_method]
        vprint(f"  [WARN] Fallback: {best_method}")

    vprint(f"  Selected: {best_method.upper()} (trust={round(float(best_score),4)})")

    # ── 6. Validation ───────────────────────────────────────
    selected_df = repaired[best_method]
    validator   = ValidationAgent()

    from data_loader import load_dataset
    try:
        df_original = load_dataset(dataset_name)
    except Exception:
        df_original = df_dirty

    if issue_type == "outlier":
        # Use df_dirty as reference — checks repair didn't add NEW nulls
        # beyond what was already in the dirty dataset
        passed, checks = validator.validate_outlier_repair(
            df_dirty, selected_df, column
        )
    elif col_type == "categorical":
        passed, checks = validator.validate_categorical(
            df_original, selected_df, column
        )
    else:
        passed, checks = validator.validate_repair(
            df_original, selected_df, column
        )

    
    # ── 7. Metrics ──────────────────────────────────────────
    metrics_result = {}
    gt_path = os.path.join(DIRTY_DIR, f"{dataset_name}_gt_{column}.csv")

    if os.path.exists(gt_path) and issue_type == "missing_value":
        gt = pd.read_csv(gt_path, index_col=0)
        gt.columns = [column]

        actual_values      = []
        method_predictions = {name: [] for name in repaired}

        for idx, row in gt.iterrows():
            idx = int(idx)
            if idx not in df_dirty.index:
                continue
            actual_values.append(row[column])
            for name, rdf in repaired.items():
                method_predictions[name].append(rdf.loc[idx, column])

        if actual_values:
            engine = MetricsEngine()

            if col_type == "numeric":
                metrics_result = {
                    name: {
                        "MAE":  engine.calculate_mae(actual_values, preds),
                        "RMSE": engine.calculate_rmse(actual_values, preds),
                        "R2":   engine.calculate_r2(actual_values, preds),
                    }
                    for name, preds in method_predictions.items()
                }
            else:
                # Categorical — accuracy + F1
                metrics_result = {
                    name: {
                        "Accuracy": engine.calculate_accuracy(actual_values, preds),
                        "F1":       engine.calculate_f1(actual_values, preds),
                    }
                    for name, preds in method_predictions.items()
                }

    # ── 8. Feedback ─────────────────────────────────────────
    best_metrics = metrics_result.get(best_method, {})
    feedback_agent.record(
        column=column,
        method=best_method,
        trust_score=round(float(best_score), 4),
        mae=best_metrics.get("MAE", None),
        rmse=best_metrics.get("RMSE", None),
        validation_passed=passed,
    )

    # ── 9. Trace ────────────────────────────────────────────
    trace_agent = TraceAgent()
    trace = trace_agent.generate_trace(
        column=column,
        issue_type=issue_type,
        scores={k: round(float(v), 4) for k, v in scores.items()},
        selected_method=best_method,
        validation_result=passed,
        validation_checks=checks,
        score_breakdowns=breakdowns,
    )
    trace_path = os.path.join(
        RESULTS_DIR, f"trace_{dataset_name}_{column}_{issue_type}.json"
    )
    trace_agent.save_trace(trace, path=trace_path)

    return {
        "dataset":      dataset_name,
        "column":       column,
        "col_type":     col_type,
        "issue_type":   issue_type,
        "best_method":  best_method,
        "best_trust":   round(float(best_score), 4),
        "validation":   passed,
        "trust_scores": {k: round(float(v), 4) for k, v in scores.items()},
        "metrics":      metrics_result,
    }