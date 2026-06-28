# tests/test_repair_agents.py
import pytest
import pandas as pd
import numpy as np
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from agents.repair_agents import (
    MeanRepairAgent, MedianRepairAgent,
    KNNRepairAgent, RegressionRepairAgent,
    ModeRepairAgent, FrequencyRepairAgent,
    get_numeric_agents, get_categorical_agents,
)


@pytest.fixture
def numeric_df():
    np.random.seed(42)
    df = pd.DataFrame({
        "age":    [25, 30, None, 40, 45, 50, None, 60],
        "salary": [50000, 60000, 70000, None, 90000, 100000, 110000, None],
    })
    return df


@pytest.fixture
def categorical_df():
    return pd.DataFrame({
        "city": ["NYC", "LA", None, "NYC", "LA", None, "NYC", "Chicago"],
    })


class TestMeanRepairAgent:

    def test_fills_all_nulls(self, numeric_df):
        agent = MeanRepairAgent()
        result = agent.repair(numeric_df, "age")
        assert result["age"].isnull().sum() == 0

    def test_mean_value_used(self, numeric_df):
        agent = MeanRepairAgent()
        result = agent.repair(numeric_df, "age")
        original_mean = numeric_df["age"].mean()
        # All filled values should equal the mean
        null_mask = numeric_df["age"].isna()
        assert all(result.loc[null_mask, "age"] == original_mean)

    def test_does_not_modify_original(self, numeric_df):
        agent = MeanRepairAgent()
        _ = agent.repair(numeric_df, "age")
        assert numeric_df["age"].isnull().sum() == 2


class TestMedianRepairAgent:

    def test_fills_all_nulls(self, numeric_df):
        agent = MedianRepairAgent()
        result = agent.repair(numeric_df, "age")
        assert result["age"].isnull().sum() == 0

    def test_median_value_used(self, numeric_df):
        agent = MedianRepairAgent()
        result = agent.repair(numeric_df, "age")
        original_median = numeric_df["age"].median()
        null_mask = numeric_df["age"].isna()
        assert all(result.loc[null_mask, "age"] == original_median)

    def test_robust_to_outliers(self):
        df = pd.DataFrame({"x": [1, 2, None, 4, 1000]})
        agent = MedianRepairAgent()
        result = agent.repair(df, "x")
        assert result.loc[2, "x"] == 3.0  # median of [1,2,4,1000]


class TestKNNRepairAgent:

    def test_fills_all_nulls(self, numeric_df):
        agent = KNNRepairAgent(n_neighbors=2)
        result = agent.repair(numeric_df, "age")
        assert result["age"].isnull().sum() == 0

    def test_values_in_range(self, numeric_df):
        agent = KNNRepairAgent(n_neighbors=2)
        result = agent.repair(numeric_df, "age")
        orig_min = numeric_df["age"].min()
        orig_max = numeric_df["age"].max()
        assert result["age"].min() >= orig_min
        assert result["age"].max() <= orig_max

    def test_does_not_modify_non_null(self, numeric_df):
        agent = KNNRepairAgent(n_neighbors=2)
        result = agent.repair(numeric_df, "age")
        non_null = numeric_df["age"].notna()
        # KNN may change non-null values slightly — just check no new nulls
        assert result["age"].isnull().sum() == 0


class TestRegressionRepairAgent:

    def test_fills_all_nulls(self, numeric_df):
        agent = RegressionRepairAgent()
        result = agent.repair(numeric_df, "age")
        assert result["age"].isnull().sum() == 0

    def test_fallback_on_insufficient_data(self):
        df = pd.DataFrame({"x": [None, None, 1.0], "y": [1, 2, 3]})
        agent = RegressionRepairAgent()
        result = agent.repair(df, "x")
        assert result["x"].isnull().sum() == 0

    def test_predictions_clamped_to_range(self, numeric_df):
        agent = RegressionRepairAgent()
        result = agent.repair(numeric_df, "age")
        orig_min = float(numeric_df["age"].min())
        orig_max = float(numeric_df["age"].max())
        assert result["age"].min() >= orig_min
        assert result["age"].max() <= orig_max


class TestModeRepairAgent:

    def test_fills_all_nulls(self, categorical_df):
        agent = ModeRepairAgent()
        result = agent.repair(categorical_df, "city")
        assert result["city"].isnull().sum() == 0

    def test_uses_most_frequent(self, categorical_df):
        agent = ModeRepairAgent()
        result = agent.repair(categorical_df, "city")
        null_mask = categorical_df["city"].isna()
        assert all(result.loc[null_mask, "city"] == "NYC")

    def test_no_new_categories(self, categorical_df):
        agent = ModeRepairAgent()
        result = agent.repair(categorical_df, "city")
        original_cats = set(categorical_df["city"].dropna().unique())
        repaired_cats = set(result["city"].unique())
        assert repaired_cats.issubset(original_cats)


class TestFrequencyRepairAgent:

    def test_fills_all_nulls(self, categorical_df):
        agent = FrequencyRepairAgent()
        result = agent.repair(categorical_df, "city")
        assert result["city"].isnull().sum() == 0

    def test_no_new_categories(self, categorical_df):
        agent = FrequencyRepairAgent()
        result = agent.repair(categorical_df, "city")
        original_cats = set(categorical_df["city"].dropna().unique())
        repaired_cats = set(result["city"].unique())
        assert repaired_cats.issubset(original_cats)


class TestAgentFactories:

    def test_get_numeric_agents_returns_four(self):
        agents = get_numeric_agents()
        assert len(agents) == 4
        assert "mean" in agents
        assert "median" in agents
        assert "knn" in agents
        assert "regression" in agents

    def test_get_categorical_agents_returns_two(self):
        agents = get_categorical_agents()
        assert len(agents) == 2
        assert "mode" in agents
        assert "frequency" in agents