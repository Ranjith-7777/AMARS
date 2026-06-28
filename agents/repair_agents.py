# agents/repair_agents.py
import pandas as pd
import numpy as np
from sklearn.impute import KNNImputer
from sklearn.linear_model import LinearRegression
from config import KNN_NEIGHBORS


class BaseRepairAgent:
    name: str = "base"

    def repair(self, df: pd.DataFrame, column: str) -> pd.DataFrame:
        raise NotImplementedError


# ── Numeric agents ─────────────────────────────────────

class MeanRepairAgent(BaseRepairAgent):
    name = "mean"

    def repair(self, df: pd.DataFrame, column: str) -> pd.DataFrame:
        out = df.copy()
        out[column] = out[column].fillna(out[column].mean())
        return out


class MedianRepairAgent(BaseRepairAgent):
    name = "median"

    def repair(self, df: pd.DataFrame, column: str) -> pd.DataFrame:
        out = df.copy()
        out[column] = out[column].fillna(out[column].median())
        return out


class KNNRepairAgent(BaseRepairAgent):
    name = "knn"

    def __init__(self, n_neighbors: int = KNN_NEIGHBORS):
        self.n_neighbors = n_neighbors

    def repair(self, df: pd.DataFrame, column: str) -> pd.DataFrame:
        out = df.copy()
        numeric_cols = out.select_dtypes(include="number").columns
        imputer = KNNImputer(n_neighbors=self.n_neighbors)
        out[numeric_cols] = imputer.fit_transform(out[numeric_cols])
        return out


class RegressionRepairAgent(BaseRepairAgent):
    name = "regression"

    def repair(self, df: pd.DataFrame, column: str) -> pd.DataFrame:
        out = df.copy()
        numeric_cols = [
            c for c in out.select_dtypes(include="number").columns
            if c != column
        ]
        known   = out[out[column].notna()]
        unknown = out[out[column].isna()]

        if len(known) < 10 or len(unknown) == 0 or not numeric_cols:
            out[column] = out[column].fillna(out[column].median())
            return out

        X_train = known[numeric_cols].fillna(known[numeric_cols].median())
        y_train = known[column]
        X_pred  = unknown[numeric_cols].fillna(known[numeric_cols].median())

        model = LinearRegression()
        model.fit(X_train, y_train)
        predictions = model.predict(X_pred)

        # Clamp to observed range
        col_min = float(known[column].min())
        col_max = float(known[column].max())
        predictions = predictions.clip(min=col_min, max=col_max)

        out.loc[out[column].isna(), column] = predictions
        return out


# ── Categorical agents ─────────────────────────────────

class ModeRepairAgent(BaseRepairAgent):
    """Fills missing categorical values with the most frequent value."""
    name = "mode"

    def repair(self, df: pd.DataFrame, column: str) -> pd.DataFrame:
        out = df.copy()
        mode_value = out[column].mode()
        if len(mode_value) == 0:
            return out
        out[column] = out[column].fillna(mode_value[0])
        return out


class FrequencyRepairAgent(BaseRepairAgent):
    """
    Fills missing categorical values by sampling from the observed
    frequency distribution — preserves distribution better than mode.
    """
    name = "frequency"

    def repair(self, df: pd.DataFrame, column: str) -> pd.DataFrame:
        out = df.copy()
        freq = out[column].value_counts(normalize=True)
        if freq.empty:
            return out
        missing_mask = out[column].isna()
        n_missing = missing_mask.sum()
        if n_missing == 0:
            return out
        sampled = np.random.choice(
            freq.index, size=n_missing, p=freq.values
        )
        out.loc[missing_mask, column] = sampled
        return out


# ── Agent factory ──────────────────────────────────────



class LogRegressionRepairAgent(BaseRepairAgent):
    name = "log_regression"

    def repair(self, df, column):
        out = df.copy()
        numeric_cols = [
            c for c in out.select_dtypes(include="number").columns
            if c != column
        ]
        known   = out[out[column].notna()]
        unknown = out[out[column].isna()]

        if len(known) < 10 or len(unknown) == 0 or not numeric_cols:
            out[column] = out[column].fillna(out[column].median())
            return out

        skewness = known[column].skew()
        X_train  = known[numeric_cols].fillna(known[numeric_cols].median())
        y_train  = known[column]
        X_pred   = unknown[numeric_cols].fillna(known[numeric_cols].median())

        # Only apply log transform if skew is strong AND column has weak linear signal
        from sklearn.linear_model import LinearRegression as LR
        from sklearn.model_selection import cross_val_score
        import warnings
        warnings.filterwarnings("ignore")
        _X = X_train.values
        _y = y_train.values
        try:
            _r2 = cross_val_score(LR(), _X, _y, cv=3, scoring="r2").mean()
        except Exception:
            _r2 = 0.0
        # Use log regression only if skew is high AND linear fit is weak
        if abs(skewness) >= 0.75 and _r2 < 0.80:
            shift     = max(0, -y_train.min() + 1)
            y_log     = np.log1p(y_train + shift)
            model     = LinearRegression()
            model.fit(X_train, y_log)
            log_preds = model.predict(X_pred)
            log_preds = np.clip(log_preds, y_log.mean() - 3*y_log.std(), y_log.mean() + 3*y_log.std())
            predictions = np.expm1(log_preds) - shift
        else:
            model = LinearRegression()
            model.fit(X_train, y_train)
            predictions = model.predict(X_pred)

        col_min = float(known[column].min())
        col_max = float(known[column].max())
        predictions = np.clip(predictions, col_min, col_max)
        out.loc[out[column].isna(), column] = predictions
        return out

def get_numeric_agents() -> dict:
    return {
        "mean":           MeanRepairAgent(),
        "median":         MedianRepairAgent(),
        "knn":            KNNRepairAgent(),
        "regression":     RegressionRepairAgent(),
        "log_regression": LogRegressionRepairAgent(),
    }


def get_categorical_agents() -> dict:
    return {
        "mode":      ModeRepairAgent(),
        "frequency": FrequencyRepairAgent(),
    }