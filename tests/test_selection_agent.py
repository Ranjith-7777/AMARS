# tests/test_selection_agent.py
import pytest
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from agents.selection_agent import SelectionAgent


class TestSelectionAgent:

    def test_selects_highest_score(self):
        agent  = SelectionAgent(min_trust_threshold=0.70)
        scores = {"mean": 0.75, "knn": 0.90, "regression": 0.85}
        method, score = agent.select_best_repair(scores)
        assert method == "knn"
        assert score == 0.90

    def test_raises_when_nothing_meets_threshold(self):
        agent  = SelectionAgent(min_trust_threshold=0.95)
        scores = {"mean": 0.70, "knn": 0.80, "regression": 0.85}
        with pytest.raises(ValueError):
            agent.select_best_repair(scores)

    def test_rank_repairs_sorted_descending(self):
        agent  = SelectionAgent()
        scores = {"mean": 0.70, "knn": 0.90, "median": 0.80}
        ranked = agent.rank_repairs(scores)
        assert ranked[0][0] == "knn"
        assert ranked[-1][0] == "mean"

    def test_tie_returns_one_method(self):
        agent  = SelectionAgent(min_trust_threshold=0.70)
        scores = {"mean": 0.85, "median": 0.85}
        method, score = agent.select_best_repair(scores)
        assert score == 0.85
        assert method in ["mean", "median"]

    def test_single_method_above_threshold(self):
        agent  = SelectionAgent(min_trust_threshold=0.80)
        scores = {"mean": 0.75, "regression": 0.90}
        method, score = agent.select_best_repair(scores)
        assert method == "regression"

    def test_empty_scores_raises(self):
        agent = SelectionAgent()
        with pytest.raises((ValueError, Exception)):
            agent.select_best_repair({})