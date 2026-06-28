# main.py
import os
import pandas as pd


from config import DATASETS, DIRTY_DIR, RESULTS_DIR, RESULTS_CSV
from data_loader import load_dataset, get_target_cols, get_domain
from agents.detection_agent import DetectionAgent
from agents.feedback_agent import FeedbackAgent
from pipeline import run_column_pipeline

os.makedirs(RESULTS_DIR, exist_ok=True)
os.makedirs(DIRTY_DIR, exist_ok=True)

# Auto-reset feedback log for clean paper run
import shutil
_fb = os.path.join(RESULTS_DIR, "feedback_log.json")
if os.path.exists(_fb):
    shutil.copy(_fb, _fb.replace(".json", "_backup.json"))
    os.remove(_fb)
    print("Feedback log reset (backup saved)")

feedback_agent = FeedbackAgent()
all_results    = []

print("=" * 60)
print("AMARS — Adaptive Multi-Agent Repair Selection")
print("=" * 60)

for dataset_name in DATASETS:
    dirty_path = os.path.join(DIRTY_DIR, f"{dataset_name}_dirty.csv")
    if not os.path.exists(dirty_path):
        print(f"\n[SKIP] {dataset_name}: run corrupt_multi.py first")
        continue

    print(f"\n{'='*60}")
    print(f"Dataset: {dataset_name.upper()} — {get_domain(dataset_name)}")
    print(f"{'='*60}")

    df_dirty    = pd.read_csv(dirty_path)
    target_cols = get_target_cols(dataset_name)
    detector    = DetectionAgent(df_dirty)
    full_report = detector.detect_all()

    # ── A. Missing value repair ─────────────────────────────
    print("\n[MISSING VALUE REPAIR]")
    for col in target_cols.get("numeric", []):
        if col not in df_dirty.columns:
            continue
        result = run_column_pipeline(
            dataset_name, df_dirty, col, "numeric",
            feedback_agent, issue_type="missing_value"
        )
        if result:
            all_results.append(result)

    for col in target_cols.get("categorical", []):
        if col not in df_dirty.columns:
            continue
        result = run_column_pipeline(
            dataset_name, df_dirty, col, "categorical",
            feedback_agent, issue_type="missing_value"
        )
        if result:
            all_results.append(result)

    # ── B. Outlier repair ───────────────────────────────────
    outlier_cols = list(full_report["outliers"].keys())
    if outlier_cols:
        print("\n[OUTLIER REPAIR]")
    for col in outlier_cols:
        # Only repair numeric target columns
        if col not in target_cols.get("numeric", []):
            continue
        result = run_column_pipeline(
            dataset_name, df_dirty, col, "numeric",
            feedback_agent, issue_type="outlier"
        )
        if result:
            all_results.append(result)

    # ── C. Type error repair ────────────────────────────────
    type_error_cols = list(full_report["type_errors"].keys())
    if type_error_cols:
        print("\n[TYPE ERROR REPAIR]")
    for col in type_error_cols:
        if col not in df_dirty.columns:
            continue
        # Attempt coercion and check how many values survive as valid numeric
        coerced = pd.to_numeric(df_dirty[col], errors="coerce")
        valid_numeric_ratio = coerced.notna().sum() / max(len(df_dirty[col].dropna()), 1)
        if valid_numeric_ratio < 0.90:
            print(f"  [SKIP] {col}: only {round(valid_numeric_ratio*100,1)}% cleanly numeric after coercion — treating as categorical")
            continue
        result = run_column_pipeline(
            dataset_name, df_dirty, col, "numeric",
            feedback_agent, issue_type="type_error"
        )
        if result:
            all_results.append(result)

    # ── D. Print detection summary ──────────────────────────
    print(f"\n  Detection summary:")
    for issue_type, cols in full_report.items():
        print(f"    [{issue_type.upper()}] {len(cols)} column(s): {list(cols.keys())}")

# ── Summary table ───────────────────────────────────────
print(f"\n{'='*60}")
print("AMARS — Summary Results")
print(f"{'='*60}")

rows = []
for r in all_results:
    best = r["best_method"]
    m    = r["metrics"].get(best, {})
    if r["col_type"] == "numeric":
        rows.append({
            "Dataset":     r["dataset"],
            "Column":      r["column"],
            "Issue":       r["issue_type"],
            "Best Method": r["best_method"].upper(),
            "Trust":       r["best_trust"],
            "Valid":       "✓" if r["validation"] else "✗",
            "MAE":         m.get("MAE", "-"),
            "RMSE":        m.get("RMSE", "-"),
            "R2":          m.get("R2", "-"),
            "Accuracy":    "-",
            "F1":          "-",
        })
    else:
        rows.append({
            "Dataset":     r["dataset"],
            "Column":      r["column"],
            "Issue":       r["issue_type"],
            "Best Method": r["best_method"].upper(),
            "Trust":       r["best_trust"],
            "Valid":       "✓" if r["validation"] else "✗",
            "MAE":         "-",
            "RMSE":        "-",
            "R2":          "-",
            "Accuracy":    m.get("Accuracy", "-"),
            "F1":          m.get("F1", "-"),
        })

summary_df = pd.DataFrame(rows)
print(summary_df.to_string(index=False))
summary_df.to_csv(RESULTS_CSV, index=False)
print(f"\nResults exported → {RESULTS_CSV}")