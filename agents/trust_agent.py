# agents/trust_agent.py
"""
Principled Trust Scoring for AMARS.

Four components:
1. COMPLETENESS      (0.30) — no nulls introduced
2. DISTRIBUTION      (0.35) — Cohen's d / TVD
3. INTER-AGENT AGREEMENT (0.20) — ensemble convergence
4. RELIABILITY       (0.15) — learned prior per method

For outlier repair, distribution scoring uses a different metric:
outlier reduction rate (how many outliers were eliminated) instead
of Cohen's d, since outlier agents intentionally shift the distribution.
"""
import numpy as np
import pandas as pd
from config import TRUST_WEIGHTS


class TrustAgent:

    METHOD_RELIABILITY = {
        "mean":           0.65,
        "median":         0.70,
        "knn":            0.82,
        "regression":     0.85,
        "log_regression": 0.87,
        "mode":           0.68,
        "frequency":      0.78,
        "clip":           0.80,
        "median_replace": 0.75,
        "log_transform":  0.78,
        "coerce":         0.72,
        "extract":        0.70,
    }

    # ── Component 1: Completeness ──────────────────────────
    def completeness_score(self, repaired_df, column):
        return 1.0 if repaired_df[column].isnull().sum() == 0 else 0.0

    # ── Component 2a: Distribution (missing value repair) ──
    def distribution_score(self, original_df, repaired_df, column):
        orig   = original_df[column].dropna()
        repair = repaired_df[column].dropna()

        if len(orig) == 0 or len(repair) == 0:
            return 0.0

        # Coerce to numeric — handles cases where original column
        # has mixed types (e.g. '230' and 'A/5 21171')
        orig_numeric   = pd.to_numeric(orig, errors="coerce").dropna()
        repair_numeric = pd.to_numeric(repair, errors="coerce").dropna()

        # If neither is numeric, treat as categorical
        if len(orig_numeric) == 0 or len(repair_numeric) == 0:
            orig_freq   = orig.value_counts(normalize=True)
            repair_freq = repair.value_counts(normalize=True)
            all_cats    = set(orig_freq.index) | set(repair_freq.index)
            tvd = sum(
                abs(orig_freq.get(c, 0) - repair_freq.get(c, 0))
                for c in all_cats
            ) / 2.0
            return round(float(max(0.0, 1.0 - tvd)), 4)

        # Use numeric versions for Cohen's d
        orig   = orig_numeric
        repair = repair_numeric

        # Categorical check on dtype
        if not np.issubdtype(repair.dtype, np.number):
            orig_freq   = orig.value_counts(normalize=True)
            repair_freq = repair.value_counts(normalize=True)
            all_cats    = set(orig_freq.index) | set(repair_freq.index)
            tvd = sum(
                abs(orig_freq.get(c, 0) - repair_freq.get(c, 0))
                for c in all_cats
            ) / 2.0
            return round(float(max(0.0, 1.0 - tvd)), 4)

        # Numeric: Cohen's d
        pooled_std  = np.sqrt((orig.std() ** 2 + repair.std() ** 2) / 2.0 + 1e-9)
        cohens_d    = abs(orig.mean() - repair.mean()) / pooled_std
        std_ratio   = repair.std() / (orig.std() + 1e-9)
        std_penalty = max(0.0, abs(1.0 - std_ratio) - 0.10)

        if cohens_d < 0.20:
            d_score = 1.00
        elif cohens_d < 0.50:
            d_score = 1.00 - (cohens_d - 0.20) / 0.30 * 0.30
        elif cohens_d < 0.80:
            d_score = 0.70 - (cohens_d - 0.50) / 0.30 * 0.30
        else:
            d_score = max(0.0, 0.40 - (cohens_d - 0.80) * 0.50)

        return round(float(max(0.0, min(1.0, d_score - std_penalty))), 4)
    # ── Component 2b: Distribution (outlier repair) ────────
    def outlier_distribution_score(self, original_df, repaired_df, column):
        orig   = original_df[column].dropna()
        repair = repaired_df[column].dropna()

        if len(orig) == 0:
            return 0.0

        q1, q3 = orig.quantile(0.25), orig.quantile(0.75)
        iqr     = q3 - q1
        lower   = q1 - 1.5 * iqr
        upper   = q3 + 1.5 * iqr

        orig_outliers   = int(((orig < lower) | (orig > upper)).sum())
        repair_outliers = int(((repair < lower) | (repair > upper)).sum())

        if orig_outliers == 0:
            return 1.0

        # How many outliers were eliminated
        elimination_rate = max(0.0, min(1.0,
            (orig_outliers - repair_outliers) / orig_outliers
        ))

        # Penalty for distorting the bulk distribution
        median_shift = abs(orig.median() - repair.median()) / (abs(orig.median()) + 1e-9)
        bulk_penalty = min(0.30, median_shift)

        # Std preservation bonus — reward agents that keep variance intact
        orig_std   = orig.std()
        repair_std = repair.std()
        std_ratio  = min(orig_std, repair_std) / (max(orig_std, repair_std) + 1e-9)
        std_bonus  = 0.10 * std_ratio

        # Skewness alignment bonus
        # log_transform is better for right-skewed, clip for symmetric
        skewness = orig.skew()
        skew_bonus = 0.0
        method_name = getattr(repaired_df, '_amars_method', None)

        # Check repair name via std comparison heuristic:
        # log_transform reduces std more than clip on skewed data
        if abs(skewness) > 1.0:
            # Highly skewed — reward methods that bring repair closer to normal
            repair_skew = repair.skew()
            skew_reduction = abs(skewness) - abs(repair_skew)
            skew_bonus = min(0.10, max(0.0, skew_reduction * 0.05))

        score = elimination_rate - bulk_penalty + std_bonus + skew_bonus
        return round(float(max(0.0, min(1.0, score))), 4)
    # ── Component 3: Inter-Agent Agreement ────────────────
    def agreement_score(self, original_df, all_repaired, column):
        missing_mask = original_df[column].isna()
        n_missing    = missing_mask.sum()

        if n_missing == 0:
            predictions = []
            for rdf in all_repaired.values():
                col_vals = pd.to_numeric(rdf[column], errors="coerce")
                if col_vals.notna().sum() > 0:
                    predictions.append(col_vals.values)
        else:
            predictions = []
            for rdf in all_repaired.values():
                col_vals = pd.to_numeric(rdf.loc[missing_mask, column], errors="coerce")
                if col_vals.notna().sum() > 0:
                    predictions.append(col_vals.values)

        if len(predictions) < 2:
            return 0.75

        pred_matrix  = np.array(predictions, dtype=float)
        per_cell_std = np.nanstd(pred_matrix, axis=0)
        avg_std      = np.nanmean(per_cell_std)

        orig_numeric = pd.to_numeric(
            original_df[column].dropna(), errors="coerce"
        ).dropna()

        if len(orig_numeric) == 0:
            return 0.75

        col_range = float(orig_numeric.max() - orig_numeric.min()) + 1e-9
        score     = max(0.0, 1.0 - 2.0 * (avg_std / col_range))
        return round(float(score), 4)
    
    # ── Component 4: Reliability ───────────────────────────
    def reliability_score(self, method_name):
        return self.METHOD_RELIABILITY.get(method_name, 0.60)

    # ── Composite Score ────────────────────────────────────
    def calculate_trust_score(
        self,
        original_df,
        repaired_df,
        column,
        method_name,
        all_repaired=None,
        issue_type="missing_value",
    ):
        w = TRUST_WEIGHTS

        completeness = self.completeness_score(repaired_df, column)
        reliability  = self.reliability_score(method_name)

        if issue_type == "outlier":
            distribution = self.outlier_distribution_score(
                original_df, repaired_df, column
            )
        else:
            distribution = self.distribution_score(
                original_df, repaired_df, column
            )

        agreement = (
            self.agreement_score(original_df, all_repaired, column)
            if all_repaired is not None else 0.75
        )

        return round(float(
            w["completeness"] * completeness
            + w["distribution"] * distribution
            + w["agreement"]   * agreement
            + w["reliability"] * reliability
        ), 4)

    def score_breakdown(
        self,
        original_df,
        repaired_df,
        column,
        method_name,
        all_repaired=None,
        issue_type="missing_value",
    ):
        if issue_type == "outlier":
            dist = self.outlier_distribution_score(original_df, repaired_df, column)
        else:
            dist = self.distribution_score(original_df, repaired_df, column)

        agreement = (
            self.agreement_score(original_df, all_repaired, column)
            if all_repaired is not None else 0.75
        )

        return {
            "completeness": self.completeness_score(repaired_df, column),
            "distribution": dist,
            "agreement":    agreement,
            "reliability":  self.reliability_score(method_name),
            "trust_score":  self.calculate_trust_score(
                original_df, repaired_df, column, method_name,
                all_repaired, issue_type
            ),
        }