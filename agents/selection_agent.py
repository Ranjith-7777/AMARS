class SelectionAgent:

    def select_best_repair(self, scores):

        best_method = max(
            scores,
            key=scores.get
        )

        best_score = scores[best_method]

        return best_method, best_score