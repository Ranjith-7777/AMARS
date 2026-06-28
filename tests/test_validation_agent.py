# tests/test_validation_agent.py
import pytest
import pandas as pd
import numpy as np
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from agents.validation_agent import ValidationAgent


@pytest.fixture
def numeric_original():
    np.random.seed(42)
    return pd.DataFrame({
        "age": np.random.normal(35, 10, 200).clip(18, 80)
    })


@pytest.fixture
def good_repair(numeric_original):
    df = numeric_original.copy()
    df.loc[:20, "age"] = np.nan
    repaired = numeric_original.copy()
    return df, repaired


@pytest.fixture
def bad_repair(numeric_original):
    df = numeric_original.copy()
    df.loc[:20, "age"] = np.nan
    repaired = df.copy()
    repaired["age"] = repaired["age"].fillna(500)  # out of range
    return df, repaired


class TestValidateRepair:

    def test_good_repair_passes(self, numeric_original, good_repair):
        agent = ValidationAgent()
        df, repaired = good_repair
        passed, checks = agent.validate_repair(numeric_original, repaired, "age")
        assert passed is True

    def test_remaining_nulls_fails(self, numeric_original):
        agent    = ValidationAgent()
        df_dirty = numeric_original.copy()
        df_dirty.loc[:5, "age"] = np.nan
        passed, checks = agent.validate_repair(numeric_original, df_dirty, "age")
        assert passed is False
        assert checks["no_missing_values"] is False

    def test_out_of_range_fails(self, numeric_original, bad_repair):
        agent = ValidationAgent()
        df, repaired = bad_repair
        passed, checks = agent.validate_repair(numeric_original, repaired, "age")
        assert passed is False
        assert checks["valid_range"] is False

    def test_all_checks_present(self, numeric_original, good_repair):
        agent = ValidationAgent()
        df, repaired = good_repair
        _, checks = agent.validate_repair(numeric_original, repaired, "age")
        expected = {
            "no_missing_values", "numeric_type_preserved",
            "valid_range", "distribution_mean_stable",
            "distribution_std_stable", "effect_size_acceptable"
        }
        assert expected.issubset(set(checks.keys()))


class TestValidateOutlierRepair:

    def test_good_outlier_repair_passes(self):
        agent = ValidationAgent()
        df = pd.DataFrame({"x": list(range(100)) + [1000, 2000]})
        repaired = df.copy()
        repaired["x"] = repaired["x"].clip(
            repaired["x"].quantile(0.25) - 1.5 * (repaired["x"].quantile(0.75) - repaired["x"].quantile(0.25)),
            repaired["x"].quantile(0.75) + 1.5 * (repaired["x"].quantile(0.75) - repaired["x"].quantile(0.25))
        )
        passed, checks = agent.validate_outlier_repair(df, repaired, "x")
        assert checks["outliers_reduced"] is True

    def test_no_new_nulls_check(self):
        agent    = ValidationAgent()
        df       = pd.DataFrame({"x": [1.0, None, 3.0, 4.0, 5.0]})
        repaired = df.copy()
        repaired.loc[2, "x"] = np.nan  # introduced new null
        passed, checks = agent.validate_outlier_repair(df, repaired, "x")
        assert checks["no_new_nulls_introduced"] is False


class TestValidateCategorical:

    def test_good_categorical_passes(self):
        agent    = ValidationAgent()
        original = pd.DataFrame({"city": ["NYC"] * 7 + ["LA"] * 3})
        df_dirty = original.copy()
        df_dirty.loc[0, "city"] = None
        repaired = original.copy()
        passed, checks = agent.validate_categorical(original, repaired, "city")
        assert passed is True

    def test_new_category_fails(self):
        agent    = ValidationAgent()
        original = pd.DataFrame({"city": ["NYC", "LA", "NYC", "LA"]})
        repaired = original.copy()
        repaired.loc[0, "city"] = "CHICAGO"  # new category
        passed, checks = agent.validate_categorical(original, repaired, "city")
        assert checks["no_new_categories"] is False

    def test_remaining_nulls_fails(self):
        agent    = ValidationAgent()
        original = pd.DataFrame({"city": ["NYC", "LA", "NYC"]})
        repaired = original.copy()
        repaired.loc[0, "city"] = None
        passed, checks = agent.validate_categorical(original, repaired, "city")
        assert checks["no_missing_values"] is False