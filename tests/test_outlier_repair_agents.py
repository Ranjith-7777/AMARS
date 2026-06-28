# tests/test_outlier_repair_agents.py
import pytest
import pandas as pd
import numpy as np
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from agents.outlier_repair_agents import (
    ClipRepairAgent, MedianReplaceOutlierAgent,
    LogTransformAgent, get_outlier_agents
)


@pytest.fixture
def skewed_df():
    np.random.seed(42)
    normal_data = list(np.random.normal(50, 10, 100))
    outliers    = [500, 600, 700]
    return pd.DataFrame({"x": normal_data + outliers})


@pytest.fixture
def df_with_nulls():
    np.random.seed(42)
    data = list(np.random.normal(50, 10, 100)) + [500, 600]
    data[5]  = np.nan
    data[10] = np.nan
    return pd.DataFrame({"x": data})


class TestClipRepairAgent:

    def test_reduces_outliers(self, skewed_df):
        agent    = ClipRepairAgent()
        repaired = agent.repair(skewed_df, "x")
        q1, q3   = skewed_df["x"].quantile([0.25, 0.75])
        iqr      = q3 - q1
        upper    = q3 + 1.5 * iqr
        assert repaired["x"].max() <= upper + 1e-6

    def test_preserves_nulls(self, df_with_nulls):
        agent        = ClipRepairAgent()
        repaired     = agent.repair(df_with_nulls, "x")
        orig_nulls   = df_with_nulls["x"].isnull().sum()
        repair_nulls = repaired["x"].isnull().sum()
        assert repair_nulls == orig_nulls

    def test_does_not_modify_original(self, skewed_df):
        agent    = ClipRepairAgent()
        orig_max = skewed_df["x"].max()
        _        = agent.repair(skewed_df, "x")
        assert skewed_df["x"].max() == orig_max


class TestMedianReplaceOutlierAgent:

    def test_reduces_outliers(self, skewed_df):
        agent    = MedianReplaceOutlierAgent()
        repaired = agent.repair(skewed_df, "x")
        q1, q3   = skewed_df["x"].quantile([0.25, 0.75])
        iqr      = q3 - q1
        upper    = q3 + 1.5 * iqr
        assert repaired["x"].max() <= upper + 1e-6

    def test_replaces_with_median(self, skewed_df):
        agent    = MedianReplaceOutlierAgent()
        repaired = agent.repair(skewed_df, "x")
        assert 500 not in repaired["x"].values

    def test_preserves_nulls(self, df_with_nulls):
        agent        = MedianReplaceOutlierAgent()
        repaired     = agent.repair(df_with_nulls, "x")
        orig_nulls   = df_with_nulls["x"].isnull().sum()
        repair_nulls = repaired["x"].isnull().sum()
        assert repair_nulls == orig_nulls


class TestLogTransformAgent:

    def test_reduces_skewed_outliers(self, skewed_df):
        agent    = LogTransformAgent()
        repaired = agent.repair(skewed_df, "x")
        assert repaired["x"].max() < skewed_df["x"].max()

    def test_preserves_nulls(self, df_with_nulls):
        agent        = LogTransformAgent()
        repaired     = agent.repair(df_with_nulls, "x")
        orig_nulls   = df_with_nulls["x"].isnull().sum()
        repair_nulls = repaired["x"].isnull().sum()
        assert repair_nulls == orig_nulls

    def test_fallback_on_non_skewed(self):
        df    = pd.DataFrame({"x": list(range(100)) + [500]})
        agent = LogTransformAgent()
        repaired = agent.repair(df, "x")
        assert repaired["x"].isnull().sum() == 0


class TestGetOutlierAgents:

    def test_returns_three_agents(self):
        agents = get_outlier_agents()
        assert len(agents) == 3
        assert "clip" in agents
        assert "median_replace" in agents
        assert "log_transform" in agents
