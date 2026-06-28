# tests/test_detection_agent.py
import pytest
import pandas as pd
import numpy as np
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from agents.detection_agent import DetectionAgent


@pytest.fixture
def clean_df():
    return pd.DataFrame({
        "age":    [25, 30, 35, 40, 45],
        "salary": [50000, 60000, 70000, 80000, 90000],
        "name":   ["Alice", "Bob", "Carol", "Dave", "Eve"],
    })


@pytest.fixture
def dirty_df():
    return pd.DataFrame({
        "age":    [25, None, 35, None, 45],
        "salary": [50000, 60000, 70000, 80000, 9000000],  # outlier
        "name":   ["Alice", "123", "Carol", "456", "Eve"],
        "code":   ["A1", "B2", "C3", None, "E5"],
    })


class TestDetectMissing:

    def test_detects_missing_in_numeric(self, dirty_df):
        agent = DetectionAgent(dirty_df)
        report = agent.detect_missing()
        assert "age" in report
        assert report["age"]["count"] == 2
        assert report["age"]["percentage"] == 40.0

    def test_no_missing_when_clean(self, clean_df):
        agent = DetectionAgent(clean_df)
        report = agent.detect_missing()
        assert len(report) == 0

    def test_missing_percentage_correct(self, dirty_df):
        agent = DetectionAgent(dirty_df)
        report = agent.detect_missing()
        assert report["code"]["percentage"] == 20.0

    def test_all_missing_column(self):
        df = pd.DataFrame({"a": [None, None, None], "b": [1, 2, 3]})
        agent = DetectionAgent(df)
        report = agent.detect_missing()
        assert report["a"]["count"] == 3
        assert report["a"]["percentage"] == 100.0


class TestDetectOutliers:

    def test_detects_extreme_outlier(self, dirty_df):
        agent = DetectionAgent(dirty_df)
        report = agent.detect_outliers()
        assert "salary" in report

    def test_no_outliers_in_clean(self, clean_df):
        agent = DetectionAgent(clean_df)
        report = agent.detect_outliers()
        assert len(report) == 0

    def test_outlier_bounds_present(self, dirty_df):
        agent = DetectionAgent(dirty_df)
        report = agent.detect_outliers()
        assert "lower_bound" in report["salary"]
        assert "upper_bound" in report["salary"]

    def test_skips_non_numeric(self, dirty_df):
        agent = DetectionAgent(dirty_df)
        report = agent.detect_outliers()
        assert "name" not in report

    def test_single_value_column(self):
        df = pd.DataFrame({"x": [5, 5, 5, 5, 5]})
        agent = DetectionAgent(df)
        # Should not crash
        report = agent.detect_outliers()
        assert isinstance(report, dict)


class TestDetectTypeErrors:

    def test_detects_mixed_type_column(self):
        df = pd.DataFrame({"x": ["1", "2", "abc", "4"]})
        agent = DetectionAgent(df)
        report = agent.detect_type_errors()
        assert "x" in report
        assert report["x"]["count"] == 1

    def test_no_type_errors_in_clean_numeric(self, clean_df):
        agent = DetectionAgent(clean_df)
        report = agent.detect_type_errors()
        assert "age" not in report
        assert "salary" not in report

    def test_detect_all_returns_three_keys(self, dirty_df):
        agent = DetectionAgent(dirty_df)
        report = agent.detect_all()
        assert set(report.keys()) == {"missing", "outliers", "type_errors"}