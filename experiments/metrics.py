from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error
)
import numpy as np


class MetricsEngine:

    def calculate_mae(
        self,
        actual,
        predicted
    ):
        return round(
            mean_absolute_error(
                actual,
                predicted
            ),
            4
        )

    def calculate_rmse(
        self,
        actual,
        predicted
    ):
        mse = mean_squared_error(
            actual,
            predicted
        )

        return round(
            np.sqrt(mse),
            4
        )