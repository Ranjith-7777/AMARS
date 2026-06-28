# agents/feedback_agent.py
"""
FeedbackAgent — closes the AMARS autonomy loop.

After each repair cycle it:
  1. Records method performance (MAE, RMSE, trust score).
  2. Updates a running reliability prior for each method.
  3. Persists a feedback log for longitudinal analysis.

The updated reliability values feed back into TrustAgent on the next run.
"""
import json
import os
from datetime import datetime, timezone
from config import FEEDBACK_JSON


class FeedbackAgent:

    def __init__(self):
        self.log: list[dict] = self._load()

    # ------------------------------------------------------------------ #

    def record(
        self,
        column: str,
        method: str,
        trust_score: float,
        mae: float,
        rmse: float,
        validation_passed: bool,
    ) -> None:
        entry = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "column": column,
            "method": method,
            "trust_score": trust_score,
            "mae": mae,
            "rmse": rmse,
            "validation_passed": validation_passed,
        }
        self.log.append(entry)
        self._save()

    def updated_reliability(self) -> dict[str, float]:
        """
        Returns a reliability prior per method derived from historical
        validation pass-rate, weighted by recency (last 20 entries).
        Falls back to hard-coded defaults for unseen methods.
        """
        defaults = {"mean": 0.70, "median": 0.75, "knn": 0.90, "regression": 0.88}
        recent = self.log[-20:]

        from collections import defaultdict
        passes = defaultdict(list)
        for e in recent:
            passes[e["method"]].append(float(e["validation_passed"]))

        updated = dict(defaults)
        for method, results in passes.items():
            # Blend: 50% historical pass-rate + 50% prior default
            prior = defaults.get(method, 0.70)
            updated[method] = round(
                0.50 * (sum(results) / len(results)) + 0.50 * prior, 4
            )
        return updated

    # ------------------------------------------------------------------ #

    def _load(self) -> list:
        if os.path.exists(FEEDBACK_JSON):
            with open(FEEDBACK_JSON) as f:
                return json.load(f)
        return []

    def _save(self) -> None:
        os.makedirs(os.path.dirname(FEEDBACK_JSON), exist_ok=True)
        with open(FEEDBACK_JSON, "w") as f:
            json.dump(self.log, f, indent=4)