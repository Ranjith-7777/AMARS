# tests/test_metrics.py
import pytest
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from experiments.metrics import MetricsEngine


@pytest.fixture
def engine():
    return MetricsEngine()


class TestNumericMetrics:

    def test_perfect_mae_is_zero(self, engine):
        actual = [1, 2, 3, 4, 5]
        assert engine.calculate_mae(actual, actual) == 0.0

    def test_perfect_rmse_is_zero(self, engine):
        actual = [1, 2, 3, 4, 5]
        assert engine.calculate_rmse(actual, actual) == 0.0

    def test_perfect_r2_is_one(self, engine):
        actual = [1, 2, 3, 4, 5]
        assert engine.calculate_r2(actual, actual) == 1.0

    def test_mae_positive(self, engine):
        actual    = [1, 2, 3]
        predicted = [2, 3, 4]
        assert engine.calculate_mae(actual, predicted) == 1.0

    def test_rmse_positive(self, engine):
        actual    = [0, 0]
        predicted = [3, 4]
        assert engine.calculate_rmse(actual, predicted) == pytest.approx(3.5355, rel=1e-3)

    def test_r2_negative_for_bad_predictions(self, engine):
        actual    = [1, 2, 3, 4, 5]
        predicted = [5, 4, 3, 2, 1]
        assert engine.calculate_r2(actual, predicted) < 0

    def test_full_report_returns_dataframe(self, engine):
        import pandas as pd
        preds  = {"mean": [1, 2, 3], "knn": [1.1, 2.1, 3.1]}
        actual = [1, 2, 3]
        df     = engine.full_report(preds, actual)
        assert isinstance(df, pd.DataFrame)
        assert "MAE" in df.columns
        assert "RMSE" in df.columns
        assert "R2" in df.columns
        assert len(df) == 2

    def test_full_report_sorted_by_mae(self, engine):
        preds  = {"bad": [10, 20, 30], "good": [1, 2, 3]}
        actual = [1, 2, 3]
        df     = engine.full_report(preds, actual)
        assert df.iloc[0]["Method"] == "GOOD"


class TestCategoricalMetrics:

    def test_perfect_accuracy(self, engine):
        actual = ["A", "B", "C"]
        assert engine.calculate_accuracy(actual, actual) == 1.0

    def test_zero_accuracy(self, engine):
        actual    = ["A", "A", "A"]
        predicted = ["B", "B", "B"]
        assert engine.calculate_accuracy(actual, predicted) == 0.0

    def test_perfect_f1(self, engine):
        actual = ["A", "B", "A", "B"]
        assert engine.calculate_f1(actual, actual) == 1.0

    def test_f1_between_zero_and_one(self, engine):
        actual    = ["A", "B", "A", "B"]
        predicted = ["A", "A", "B", "B"]
        score = engine.calculate_f1(actual, predicted)
        assert 0.0 <= score <= 1.0

    def test_handles_string_coercion(self, engine):
        actual    = [1, 2, 3]
        predicted = [1, 2, 3]
        assert engine.calculate_accuracy(actual, predicted) == 1.0

    def test_categorical_report_returns_dataframe(self, engine):
        import pandas as pd
        preds  = {"mode": ["A", "B"], "freq": ["A", "A"]}
        actual = ["A", "B"]
        df     = engine.categorical_report(preds, actual)
        assert isinstance(df, pd.DataFrame)
        assert "Accuracy" in df.columns
        assert "F1" in df.columns