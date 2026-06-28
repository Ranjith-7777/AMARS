# agents/outlier_repair_agents.py
import numpy as np
import pandas as pd


class BaseOutlierAgent:
    name: str = "base_outlier"

    def repair(self, df: pd.DataFrame, column: str) -> pd.DataFrame:
        raise NotImplementedError

    def _iqr_bounds(self, series: pd.Series, factor: float = 1.5):
        q1, q3 = series.quantile(0.25), series.quantile(0.75)
        iqr = q3 - q1
        return q1 - factor * iqr, q3 + factor * iqr


class ClipRepairAgent(BaseOutlierAgent):
    name = "clip"

    def repair(self, df: pd.DataFrame, column: str) -> pd.DataFrame:
        out    = df.copy()
        series = out[column].dropna()
        lower, upper = self._iqr_bounds(series)
        # Only clip non-null values — preserve existing nulls
        mask = out[column].notna()
        out.loc[mask, column] = out.loc[mask, column].clip(
            lower=lower, upper=upper
        )
        return out


class MedianReplaceOutlierAgent(BaseOutlierAgent):
    name = "median_replace"

    def repair(self, df: pd.DataFrame, column: str) -> pd.DataFrame:
        out    = df.copy()
        series = out[column].dropna()
        lower, upper = self._iqr_bounds(series)
        median = series.median()
        # Only touch non-null outlier rows
        outlier_mask = (
            out[column].notna()
            & ((out[column] < lower) | (out[column] > upper))
        )
        out.loc[outlier_mask, column] = median
        return out


class LogTransformAgent(BaseOutlierAgent):
    name = "log_transform"

    def repair(self, df: pd.DataFrame, column: str) -> pd.DataFrame:
        out    = df.copy()
        series = out[column].dropna()
        skewness = series.skew()

        if skewness < 0.5:
            # Not skewed — fall back to clip, preserve nulls
            lower, upper = self._iqr_bounds(series)
            mask = out[column].notna()
            out.loc[mask, column] = out.loc[mask, column].clip(
                lower=lower, upper=upper
            )
            return out

        # Shift to make all values positive
        shift = max(0, -series.min() + 1)

        # Only transform non-null values
        not_null = out[column].notna()
        shifted  = out.loc[not_null, column] + shift
        log_col  = np.log1p(shifted)

        mean_log = log_col.mean()
        std_log  = log_col.std()

        log_clipped = log_col.clip(
            lower=mean_log - 3 * std_log,
            upper=mean_log + 3 * std_log,
        )
        out.loc[not_null, column] = np.expm1(log_clipped) - shift
        return out


def get_outlier_agents() -> dict:
    return {
        "clip":           ClipRepairAgent(),
        "median_replace": MedianReplaceOutlierAgent(),
        "log_transform":  LogTransformAgent(),
    }