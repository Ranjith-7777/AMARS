import numpy as np


class TrustAgent:

    def __init__(self):
        self.method_reliability = {
            "mean": 0.70,
            "median": 0.75,
            "knn": 0.90
        }

    def completeness_score(self, repaired_df, column):
        missing_count = repaired_df[column].isnull().sum()

        if missing_count == 0:
            return 1.0

        return 0.0

    def distribution_score(self, original_df, repaired_df, column):
        original_mean = original_df[column].mean()
        repaired_mean = repaired_df[column].mean()

        if original_mean == 0:
            return 1.0

        mean_shift = abs(original_mean - repaired_mean) / abs(original_mean)

        score = 1 - mean_shift

        return max(0, min(1, score))

    def validation_score(self, repaired_df, column):
        if repaired_df[column].isnull().sum() > 0:
            return 0.0

        if not np.issubdtype(repaired_df[column].dtype, np.number):
            return 0.5

        return 1.0

    def calculate_trust_score(
        self,
        original_df,
        repaired_df,
        column,
        method_name
    ):
        completeness = self.completeness_score(repaired_df, column)
        distribution = self.distribution_score(original_df, repaired_df, column)
        validation = self.validation_score(repaired_df, column)
        reliability = self.method_reliability.get(method_name, 0.5)

        trust_score = (
            0.35 * completeness
            + 0.30 * distribution
            + 0.20 * validation
            + 0.15 * reliability
        )

        return round(trust_score, 4)