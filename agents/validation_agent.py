import numpy as np


class ValidationAgent:

    def validate_repair(self, original_df, repaired_df, column):
        checks = {}

        checks["no_missing_values"] = repaired_df[column].isnull().sum() == 0

        checks["numeric_type_preserved"] = np.issubdtype(
            repaired_df[column].dtype,
            np.number
        )

        checks["valid_range"] = (
            repaired_df[column].min() >= 0
        ) and (
            repaired_df[column].max() <= 120
        )

        original_mean = original_df[column].mean()
        repaired_mean = repaired_df[column].mean()

        mean_shift = abs(original_mean - repaired_mean) / abs(original_mean)

        checks["distribution_stable"] = mean_shift <= 0.20

        passed = all(checks.values())

        return passed, checks