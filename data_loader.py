# data_loader.py
"""
Unified dataset loader.
Handles all dataset-specific quirks (no headers, special NA markers,
encoded missing values, type coercions) in one place.
"""
import pandas as pd
import numpy as np
from config import DATASETS, RANDOM_SEED


def load_dataset(name: str) -> pd.DataFrame:
    """Load and clean a registered dataset by name."""
    if name not in DATASETS:
        raise ValueError(f"Unknown dataset '{name}'. Available: {list(DATASETS.keys())}")

    cfg = DATASETS[name]
    kwargs = {
        "filepath_or_buffer": cfg["path"],
        "sep":                cfg["sep"],
        "header":             cfg["header"],
        "na_values":          cfg["na_values"],
    }
    if "col_names" in cfg:
        kwargs["names"] = cfg["col_names"]

    df = pd.read_csv(**kwargs)

    # ── Dataset-specific post-load fixes ──────────────
    if name == "adult":
        # Strip whitespace from all string columns
        str_cols = df.select_dtypes(include="object").columns
        df[str_cols] = df[str_cols].apply(lambda c: c.str.strip())

    if name == "heart":
        # Columns ca and thal loaded as object due to '?' — coerce to float
        for col in ["ca", "thal"]:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    if name == "churn":
        # TotalCharges is string with spaces — coerce to float
        df["TotalCharges"] = pd.to_numeric(
            df["TotalCharges"].astype(str).str.strip(),
            errors="coerce"
        )
        # SeniorCitizen is 0/1 int — leave as is

    if name == "bank":
        # pdays=999 means "not contacted" — treat as NaN
        df["pdays"] = df["pdays"].replace(999, np.nan)

    return df


def get_target_cols(name: str) -> dict:
    """Return {'numeric': [...], 'categorical': [...]} for a dataset."""
    return DATASETS[name]["target_cols"]


def get_domain(name: str) -> str:
    return DATASETS[name].get("domain", "Unknown")