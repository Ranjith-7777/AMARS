# agents/trace_agent.py
import json
import os
from datetime import datetime, timezone
from config import TRACE_JSON

AMARS_VERSION = "1.0.0"


class TraceAgent:
    """
    Generates and persists structured repair traces for explainability
    and audit. Each trace captures the full decision path.
    """

    def generate_trace(
        self,
        column: str,
        issue_type: str,
        scores: dict,
        selected_method: str,
        validation_result: bool,
        validation_checks: dict | None = None,
        score_breakdowns: dict | None = None,
    ) -> dict:
        return {
            "amars_version": AMARS_VERSION,
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "column": column,
            "issue_type": issue_type,
            "candidate_trust_scores": scores,
            "score_breakdowns": score_breakdowns or {},
            "selected_method": selected_method,
            "validation_passed": validation_result,
            "validation_checks": validation_checks or {},
            "ranked_candidates": sorted(
                scores.items(), key=lambda x: x[1], reverse=True
            ),
        }

    def save_trace(self, trace: dict, path: str = TRACE_JSON) -> None:
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "w") as f:
            json.dump(trace, f, indent=4)
        print(f"Trace saved → {path}")