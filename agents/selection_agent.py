# agents/selection_agent.py


class SelectionAgent:
    """
    Selects the best repair candidate by trust score.
    Enforces a minimum trust threshold before accepting any repair.
    """

    def __init__(self, min_trust_threshold: float = 0.80):
        self.min_trust_threshold = min_trust_threshold

    def select_best_repair(self, scores: dict) -> tuple[str, float]:
        """
        Returns (method_name, score).
        Raises ValueError if no candidate meets the minimum threshold.
        """
        eligible = {
            method: score
            for method, score in scores.items()
            if score >= self.min_trust_threshold
        }

        if not eligible:
            raise ValueError(
                f"No repair candidate met the minimum trust threshold "
                f"of {self.min_trust_threshold}. "
                f"Scores: {scores}"
            )

        best_method = max(eligible, key=eligible.get)
        return best_method, eligible[best_method]

    def rank_repairs(self, scores: dict) -> list[tuple[str, float]]:
        """Returns all methods sorted best → worst."""
        return sorted(scores.items(), key=lambda x: x[1], reverse=True)