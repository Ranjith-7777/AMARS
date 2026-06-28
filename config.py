# config.py
import os

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# ── Paths ──────────────────────────────────────────────
RAW_DIR      = os.path.join(BASE_DIR, "data", "raw")
DIRTY_DIR    = os.path.join(BASE_DIR, "data", "dirty")
RESULTS_DIR  = os.path.join(BASE_DIR, "results")
RESULTS_CSV  = os.path.join(RESULTS_DIR, "experiment_results.csv")
TRACE_JSON   = os.path.join(RESULTS_DIR, "repair_trace.json")
FEEDBACK_JSON= os.path.join(RESULTS_DIR, "feedback_log.json")

# ── Dataset registry ───────────────────────────────────
# Each entry defines how to load the dataset and which
# columns to target for repair experiments.
DATASETS = {
    "titanic": {
        "path":        os.path.join(RAW_DIR, "titanic.csv"),
        "sep":         ",",
        "header":      0,
        "na_values":   ["", " ", "NA", "N/A", "nan"],
        "target_cols": {
            "numeric":     ["Age", "Fare"],
            "categorical": ["Embarked"],
        },
        "domain": "Transportation",
    },
    "adult": {
        "path":        os.path.join(RAW_DIR, "adult.data"),
        "sep":         ",",
        "header":      None,
        "na_values":   ["?", " ?", ""],
        "col_names":   [
            "age", "workclass", "fnlwgt", "education",
            "education_num", "marital_status", "occupation",
            "relationship", "race", "sex", "capital_gain",
            "capital_loss", "hours_per_week", "native_country", "income"
        ],
        "target_cols": {
            "numeric":     ["age", "hours_per_week"],
            "categorical": ["workclass", "occupation", "native_country"],
        },
        "domain": "Demographics",
    },
    "heart": {
        "path":        os.path.join(RAW_DIR, "processed.cleveland.data"),
        "sep":         ",",
        "header":      None,
        "na_values":   ["?", " ?", ""],
        "col_names":   [
            "age", "sex", "cp", "trestbps", "chol",
            "fbs", "restecg", "thalach", "exang",
            "oldpeak", "slope", "ca", "thal", "target"
        ],
        "target_cols": {
            "numeric":     ["age", "trestbps", "chol"],
            "categorical": ["ca", "thal"],
        },
        "domain": "Healthcare",
    },
    "churn": {
        "path":        os.path.join(RAW_DIR, "Churn.csv"),
        "sep":         ",",
        "header":      0,
        "na_values":   ["", " ", "NA"],
        "target_cols": {
            "numeric":     ["tenure", "MonthlyCharges", "TotalCharges"],
            "categorical": ["InternetService", "Contract"],
        },
        "domain": "Business",
    },
    "bank": {
        "path":        os.path.join(RAW_DIR, "bank-additional-full.csv"),
        "sep":         ";",
        "header":      0,
        "na_values":   ["", "unknown"],
        "target_cols": {
            "numeric":     ["age", "duration", "campaign"],
            "categorical": ["job", "marital", "education"],
        },
        "domain": "Finance",
    },
}

# ── Trust scoring weights ──────────────────────────────
TRUST_WEIGHTS = {
    "completeness": 0.30,
    "distribution": 0.35,
    "agreement":    0.20,
    "reliability":  0.15,
}

# ── Agent settings ─────────────────────────────────────
KNN_NEIGHBORS        = 5
MISSING_RATE         = 0.10
RANDOM_SEED          = 42
MIN_TRUST_THRESHOLD  = 0.70