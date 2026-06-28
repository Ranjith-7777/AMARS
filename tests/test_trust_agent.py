# tests/test_trust_agent.py
import pytest
import pandas as pd
import numpy as np
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from agents.trust_agent import TrustAgent


@pytest.fixture
def base_df():
    np.random.seed(42)
    return pd.DataFrame({
        "age": np.random.normal(35, 10, 100).clip(18, 80),
    })


@pytest.fixture
def perfect_repair(base_df):
    """Repair identical to original — best possible."""
    df = base_df.copy()
    df.loc[0, "age"] = np.nan
    repaired = base_df.copy()
    return df, repaired


@pytest.fixture
def bad_repair(base_df):
    """Repair that replaces all values with a constant — worst case."""
    df = base_df.copy()
    df.loc[:10, "age"] = np.nan
    repaired = df.copy()
    repaired["age"] = repaired["age"].fillna(999)
    return df, repaired


class TestCompletenessScore:

    def test_perfect_score_when_no_nulls(self, base_df):
        agent = TrustAgent()
        assert agent.completeness_score(base_df, "age") == 1.0

    def test_zero_when_nulls_remain(self):
        agent = TrustAgent()
        df = pd.DataFrame({"age": [1, None, 3]})
        assert agent.completeness_score(df, "age") == 0.0


class TestDistributionScore:

    def test_identical_distributions_score_high(self, base_df):
        agent  = TrustAgent()
        score  = agent.distribution_score(base_df, base_df, "age")
        assert score >= 0.95

    def test_shifted_distribution_scores_lower(self, base_df):
        agent    = TrustAgent()
        shifted  = base_df.copy()
        shifted["age"] = shifted["age"] + 50  # massive shift
        score = agent.distribution_score(base_df, shifted, "age")
        assert score < 0.5

    def test_categorical_tvd(self):
        agent = TrustAgent()
        orig = pd.DataFrame({"city": ["A"] * 70 + ["B"] * 30})
        same = orig.copy()
        score = agent.distribution_score(orig, same, "city")
        assert score >= 0.99

    def test_empty_column_returns_zero(self):
        agent = TrustAgent()
        df    = pd.DataFrame({"age": [np.nan, np.nan]})
        score = agent.distribution_score(df, df, "age")
        assert score == 0.0

    def test_score_between_zero_and_one(self, base_df, bad_repair):
        agent = TrustAgent()
        df, repaired = bad_repair
        score = agent.distribution_score(df, repaired, "age")
        assert 0.0 <= score <= 1.0


class TestAgreementScore:

    def test_high_agreement_when_agents_agree(self, base_df):
        agent = TrustAgent()
        df    = base_df.copy()
        df.loc[0, "age"] = np.nan
        # All agents predict same value
        r1 = base_df.copy()
        r2 = base_df.copy()
        r3 = base_df.copy()
        all_repaired = {"a": r1, "b": r2, "c": r3}
        score = agent.agreement_score(df, all_repaired, "age")
        assert score >= 0.95

    def test_low_agreement_when_agents_disagree(self, base_df):
        agent = TrustAgent()
        df    = base_df.copy()
        df.loc[:20, "age"] = np.nan
        r1 = base_df.copy()
        r2 = base_df.copy()
        r2.loc[:20, "age"] = 100.0  # wildly different
        all_repaired = {"a": r1, "b": r2}
        score = agent.agreement_score(df, all_repaired, "age")
        assert score < 0.5


class TestTrustScore:

    def test_trust_score_between_zero_and_one(self, base_df):
        agent = TrustAgent()
        score = agent.calculate_trust_score(
            base_df, base_df, "age", "regression"
        )
        assert 0.0 <= score <= 1.0

    def test_perfect_repair_scores_high(self, base_df):
        agent = TrustAgent()
        score = agent.calculate_trust_score(
            base_df, base_df, "age", "regression"
        )
        assert score >= 0.85

    def test_bad_repair_scores_lower_than_good(self, base_df, bad_repair):
        agent = TrustAgent()
        df, repaired_bad = bad_repair
        good_score = agent.calculate_trust_score(df, base_df, "age", "regression")
        bad_score  = agent.calculate_trust_score(df, repaired_bad, "age", "mean")
        assert good_score > bad_score

    def test_score_breakdown_has_all_keys(self, base_df):
        agent     = TrustAgent()
        breakdown = agent.score_breakdown(base_df, base_df, "age", "knn")
        assert "completeness"  in breakdown
        assert "distribution"  in breakdown
        assert "agreement"     in breakdown
        assert "reliability"   in breakdown
        assert "trust_score"   in breakdown

    def test_unknown_method_uses_default_reliability(self, base_df):
        agent = TrustAgent()
        score = agent.calculate_trust_score(
            base_df, base_df, "age", "unknown_method"
        )
        assert score >= 0.0