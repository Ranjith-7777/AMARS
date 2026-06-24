import pandas as pd
from sklearn.impute import KNNImputer


class MeanRepairAgent:

    def repair(self, df, column):

        repaired_df = df.copy()

        mean_value = repaired_df[column].mean()

        repaired_df[column] = repaired_df[column].fillna(mean_value)

        return repaired_df


class MedianRepairAgent:

    def repair(self, df, column):

        repaired_df = df.copy()

        median_value = repaired_df[column].median()

        repaired_df[column] = repaired_df[column].fillna(median_value)

        return repaired_df


class KNNRepairAgent:

    def repair(self, df, column):

        repaired_df = df.copy()

        numeric_cols = repaired_df.select_dtypes(
            include=["number"]
        ).columns

        imputer = KNNImputer(n_neighbors=5)

        repaired_df[numeric_cols] = imputer.fit_transform(
            repaired_df[numeric_cols]
        )

        return repaired_df