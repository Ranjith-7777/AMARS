# experiments/corrupt_multi.py
"""
Run once to generate dirty versions + ground truth for all datasets.
Usage: python experiments/corrupt_multi.py
"""
import os
import sys
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from config import DATASETS, DIRTY_DIR, MISSING_RATE, RANDOM_SEED
from data_loader import load_dataset, get_target_cols

np.random.seed(RANDOM_SEED)
os.makedirs(DIRTY_DIR, exist_ok=True)


def corrupt_dataset(name: str):
    print(f"\n── Corrupting: {name} ──────────────────────────")
    df = load_dataset(name)
    target_cols = get_target_cols(name)
    all_targets = target_cols["numeric"] + target_cols["categorical"]

    dirty_df = df.copy()
    ground_truth_records = {}

    for col in all_targets:
        if col not in df.columns:
            print(f"  [SKIP] {col} not in dataframe")
            continue

        valid_rows  = df[df[col].notna()].index
        n_missing   = max(1, int(len(valid_rows) * MISSING_RATE))
        missing_idx = np.random.choice(valid_rows, size=n_missing, replace=False)

        ground_truth_records[col] = df.loc[missing_idx, col].copy()
        dirty_df.loc[missing_idx, col] = np.nan

        print(f"  {col}: injected {n_missing} missing values")

    dirty_path = os.path.join(DIRTY_DIR, f"{name}_dirty.csv")
    dirty_df.to_csv(dirty_path, index=False)
    print(f"  Saved dirty → {dirty_path}")

    for col, gt_series in ground_truth_records.items():
        gt_path = os.path.join(DIRTY_DIR, f"{name}_gt_{col}.csv")
        gt_series.to_frame(name=col).to_csv(gt_path, index=True)
        print(f"  Saved GT   → {gt_path}")