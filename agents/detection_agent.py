# agents/detection_agent.py
import numpy as np
import pandas as pd


class DetectionAgent:
    """
    Detects three classes of data quality issues:
      1. Missing values
      2. Statistical outliers (IQR method)
      3. Type violations (non-numeric values in numeric columns)
    """

    def __init__(self, dataframe: pd.DataFrame):
        self.df = dataframe

    def detect_all(self) -> dict:
        return {
            "missing":     self.detect_missing(),
            "outliers":    self.detect_outliers(),
            "type_errors": self.detect_type_errors(),
        }

    def detect_missing(self) -> dict:
        report = {}
        for col in self.df.columns:
            n = int(self.df[col].isnull().sum())
            if n > 0:
                report[col] = {
                    "count":      n,
                    "percentage": round(n / len(self.df) * 100, 2),
                }
        return report

    def detect_outliers(self, iqr_factor: float = 1.5) -> dict:
        report = {}
        for col in self.df.select_dtypes(include="number").columns:
            series = self.df[col].dropna()
            if len(series) == 0:
                continue
            q1, q3 = series.quantile(0.25), series.quantile(0.75)
            iqr     = q3 - q1
            lower   = round(float(q1 - iqr_factor * iqr), 4)
            upper   = round(float(q3 + iqr_factor * iqr), 4)
            mask    = (self.df[col] < lower) | (self.df[col] > upper)
            n       = int(mask.sum())
            if n > 0:
                report[col] = {
                    "count":       n,
                    "percentage":  round(n / len(self.df) * 100, 2),
                    "lower_bound": lower,
                    "upper_bound": upper,
                }
        return report

    def detect_type_errors(self) -> dict:
        report = {}
        for col in self.df.select_dtypes(include="object").columns:
            coerced        = pd.to_numeric(self.df[col], errors="coerce")
            original_nulls = int(self.df[col].isnull().sum())
            new_nulls      = int(coerced.isnull().sum()) - original_nulls
            if new_nulls > 0:
                report[col] = {
                    "count":      new_nulls,
                    "percentage": round(new_nulls / len(self.df) * 100, 2),
                }
        return report

    def get_outlier_columns(self) -> list:
        return list(self.detect_outliers().keys())

    def get_type_error_columns(self) -> list:
        return list(self.detect_type_errors().keys())