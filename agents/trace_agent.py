import json


class TraceAgent:

    def generate_trace(
        self,
        column,
        issue_type,
        scores,
        selected_method,
        validation_result
    ):

        trace = {
            "column": column,
            "issue_type": issue_type,
            "candidate_scores": scores,
            "selected_method": selected_method,
            "validation_result": validation_result
        }

        return trace

    def save_trace(
        self,
        trace,
        path="results/repair_trace.json"
    ):

        with open(path, "w") as f:
            json.dump(
                trace,
                f,
                indent=4
            )