# experiments/metrics.py
import numpy as np
import pandas as pd
from sklearn.metrics import (
    mean_absolute_error, mean_squared_error, r2_score,
    accuracy_score, f1_score
)


class MetricsEngine:

    # ── Numeric metrics ────────────────────────────────────

    def calculate_mae(self, actual, predicted):
        return round(mean_absolute_error(actual, predicted), 4)

    def calculate_rmse(self, actual, predicted):
        return round(np.sqrt(mean_squared_error(actual, predicted)), 4)

    def calculate_r2(self, actual, predicted):
        return round(r2_score(actual, predicted), 4)

    def full_report(self, method_predictions, actual):
        rows = []
        for method, preds in method_predictions.items():
            rows.append({
                "Method": method.upper(),
                "MAE":    self.calculate_mae(actual, preds),
                "RMSE":   self.calculate_rmse(actual, preds),
                "R2":     self.calculate_r2(actual, preds),
            })
        return pd.DataFrame(rows).sort_values("MAE").reset_index(drop=True)

    # ── Categorical metrics ────────────────────────────────

    def calculate_accuracy(self, actual, predicted):
        actual    = [str(a) for a in actual]
        predicted = [str(p) for p in predicted]
        return round(accuracy_score(actual, predicted), 4)

    def calculate_f1(self, actual, predicted):
        actual    = [str(a) for a in actual]
        predicted = [str(p) for p in predicted]
        return round(
            f1_score(actual, predicted, average="weighted", zero_division=0),
            4
        )

    def categorical_report(self, method_predictions, actual):
        rows = []
        for method, preds in method_predictions.items():
            rows.append({
                "Method":   method.upper(),
                "Accuracy": self.calculate_accuracy(actual, preds),
                "F1":       self.calculate_f1(actual, preds),
            })
        return (
            pd.DataFrame(rows)
            .sort_values("F1", ascending=False)
            .reset_index(drop=True)
        )