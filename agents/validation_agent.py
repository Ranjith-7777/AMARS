# agents/validation_agent.py
import numpy as np
import pandas as pd
from scipy.stats import ks_2samp


class ValidationAgent:

    def validate_repair(
        self,
        original_df,
        repaired_df,
        column,
        mean_shift_tol=0.20,
        std_shift_tol=0.25,
        cohens_d_tol=0.20,
    ):
        checks = {}
        col_orig   = original_df[column].dropna()
        col_repair = repaired_df[column]

        checks["no_missing_values"] = bool(col_repair.isnull().sum() == 0)

        checks["numeric_type_preserved"] = bool(
            np.issubdtype(col_repair.dtype, np.number)
        )

        if not checks["numeric_type_preserved"]:
            checks["valid_range"]              = False
            checks["distribution_mean_stable"] = False
            checks["distribution_std_stable"]  = False
            checks["effect_size_acceptable"]   = False
            return False, checks

        if not np.issubdtype(col_orig.dtype, np.number):
            checks["valid_range"]              = True
            checks["distribution_mean_stable"] = True
            checks["distribution_std_stable"]  = True
            checks["effect_size_acceptable"]   = True
            return bool(checks["no_missing_values"]), checks

        obs_min = float(col_orig.min())
        obs_max = float(col_orig.max())
        checks["valid_range"] = bool(
            col_repair.min() >= obs_min
            and col_repair.max() <= obs_max
        )

        orig_mean  = col_orig.mean()
        mean_shift = abs(orig_mean - col_repair.mean()) / (abs(orig_mean) + 1e-9)
        checks["distribution_mean_stable"] = bool(mean_shift <= mean_shift_tol)

        orig_std  = col_orig.std()
        std_shift = abs(orig_std - col_repair.std()) / (orig_std + 1e-9)
        checks["distribution_std_stable"] = bool(std_shift <= std_shift_tol)

        pooled_std = np.sqrt(
            (col_orig.std() ** 2 + col_repair.std() ** 2) / 2
        )
        cohens_d = abs(col_orig.mean() - col_repair.mean()) / (pooled_std + 1e-9)
        checks["effect_size_acceptable"] = bool(cohens_d <= cohens_d_tol)

        return all(checks.values()), checks

    def validate_outlier_repair(
        self,
        original_df,
        repaired_df,
        column,
        std_shift_tol=0.70,
        median_shift_tol=0.10,
    ):
        checks = {}
        col_orig  = original_df[column].dropna()
        col_repair = repaired_df[column]

        # No new nulls introduced beyond what was already in dirty data
        orig_nulls   = int(original_df[column].isnull().sum())
        repair_nulls = int(col_repair.isnull().sum())
        checks["no_new_nulls_introduced"] = bool(repair_nulls <= orig_nulls)

        checks["numeric_type_preserved"] = bool(
            np.issubdtype(col_repair.dtype, np.number)
        )

        col_repair_clean = col_repair.dropna()

        # Outlier count reduced
        q1, q3 = col_orig.quantile(0.25), col_orig.quantile(0.75)
        iqr     = q3 - q1
        lower, upper    = q1 - 1.5 * iqr, q3 + 1.5 * iqr
        orig_outliers   = int(((col_orig < lower) | (col_orig > upper)).sum())
        repair_outliers = int(((col_repair_clean < lower) | (col_repair_clean > upper)).sum())
        checks["outliers_reduced"] = bool(repair_outliers <= orig_outliers)

        # Median stable
        orig_median  = col_orig.median()
        median_shift = abs(orig_median - col_repair_clean.median()) / (abs(orig_median) + 1e-9)
        checks["median_stable"] = bool(median_shift <= median_shift_tol)

        # Std acceptable — dynamic tolerance based on outlier percentage
        orig_std    = col_orig.std()
        std_shift   = abs(orig_std - col_repair_clean.std()) / (orig_std + 1e-9)
        orig_outlier_pct = orig_outliers / max(len(col_orig), 1)
        dynamic_std_tol  = min(0.95, std_shift_tol + orig_outlier_pct * 2.0)
        checks["std_acceptable"] = bool(std_shift <= dynamic_std_tol)

        return all(checks.values()), checks

    def validate_categorical(
        self,
        original_df,
        repaired_df,
        column,
        freq_shift_tol=0.15,
    ):
        checks = {}
        col_orig   = original_df[column].dropna()
        col_repair = repaired_df[column]

        checks["no_missing_values"] = bool(col_repair.isnull().sum() == 0)

        orig_cats   = set(col_orig.unique())
        repair_cats = set(col_repair.dropna().unique())
        checks["no_new_categories"] = bool(repair_cats.issubset(orig_cats))

        orig_freq   = col_orig.value_counts(normalize=True)
        repair_freq = col_repair.value_counts(normalize=True)
        max_shift   = max(
            abs(orig_freq.get(cat, 0) - repair_freq.get(cat, 0))
            for cat in orig_cats
        )
        checks["frequency_distribution_stable"] = bool(max_shift <= freq_shift_tol)

        return all(checks.values()), checks