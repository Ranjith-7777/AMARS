import pandas as pd

from agents.detection_agent import DetectionAgent
from agents.repair_agents import (
    MeanRepairAgent,
    MedianRepairAgent,
    KNNRepairAgent
)
from agents.trust_agent import TrustAgent
from agents.selection_agent import SelectionAgent
from agents.validation_agent import ValidationAgent
from experiments.metrics import MetricsEngine
from agents.trace_agent import TraceAgent

df = pd.read_csv("data/dirty/titanic_missing10.csv")

detector = DetectionAgent(df)
report = detector.detect_missing()

print("Missing Value Report:")
for column, details in report.items():
    print(
        f"{column} -> "
        f"{details['count']} missing "
        f"({details['percentage']}%)"
    )

print("\nRepair Agent Test:")

mean_agent = MeanRepairAgent()
median_agent = MedianRepairAgent()
knn_agent = KNNRepairAgent()

mean_df = mean_agent.repair(df, "Age")
median_df = median_agent.repair(df, "Age")
knn_df = knn_agent.repair(df, "Age")

print("Remaining Age nulls after Mean Repair:", mean_df["Age"].isnull().sum())
print("Remaining Age nulls after Median Repair:", median_df["Age"].isnull().sum())
print("Remaining Age nulls after KNN Repair:", knn_df["Age"].isnull().sum())

trust_agent = TrustAgent()

mean_score = trust_agent.calculate_trust_score(df, mean_df, "Age", "mean")
median_score = trust_agent.calculate_trust_score(df, median_df, "Age", "median")
knn_score = trust_agent.calculate_trust_score(df, knn_df, "Age", "knn")

print("\nTrust Scores:")
print("Mean Repair Trust Score:", mean_score)
print("Median Repair Trust Score:", median_score)
print("KNN Repair Trust Score:", knn_score)
scores = {
    "mean": mean_score,
    "median": median_score,
    "knn": knn_score
}

selector = SelectionAgent()

best_method, best_score = (
    selector.select_best_repair(scores)
)

print("\nSelected Repair:")
print(
    f"{best_method.upper()} "
    f"(Trust Score = {best_score})"
)
repair_versions = {
    "mean": mean_df,
    "median": median_df,
    "knn": knn_df
}

selected_df = repair_versions[best_method]

validator = ValidationAgent()

passed, checks = validator.validate_repair(
    df,
    selected_df,
    "Age"
)

print("\nValidation Result:")
print("Passed:", passed)
print("Checks:", checks)

ground_truth = pd.read_csv(
    "data/dirty/ground_truth_age.csv"
)

ground_truth.columns = [
    "Index",
    "ActualAge"
]

actual_values = []
mean_predictions = []
median_predictions = []
knn_predictions = []

for _, row in ground_truth.iterrows():

    idx = int(row["Index"])

    actual_values.append(
        row["ActualAge"]
    )

    mean_predictions.append(
        mean_df.loc[idx, "Age"]
    )

    median_predictions.append(
        median_df.loc[idx, "Age"]
    )

    knn_predictions.append(
        knn_df.loc[idx, "Age"]
    )

metrics = MetricsEngine()

mean_mae = metrics.calculate_mae(
    actual_values,
    mean_predictions
)

median_mae = metrics.calculate_mae(
    actual_values,
    median_predictions
)

knn_mae = metrics.calculate_mae(
    actual_values,
    knn_predictions
)

mean_rmse = metrics.calculate_rmse(
    actual_values,
    mean_predictions
)

median_rmse = metrics.calculate_rmse(
    actual_values,
    median_predictions
)

knn_rmse = metrics.calculate_rmse(
    actual_values,
    knn_predictions
)

print("\nEvaluation Results")

print(
    f"Mean Repair  -> MAE: {mean_mae} "
    f"RMSE: {mean_rmse}"
)

print(
    f"Median Repair -> MAE: {median_mae} "
    f"RMSE: {median_rmse}"
)

print(
    f"KNN Repair -> MAE: {knn_mae} "
    f"RMSE: {knn_rmse}"
)

import pandas as pd
import os

os.makedirs("results", exist_ok=True)

results_df = pd.DataFrame({
    "Method": ["Mean", "Median", "KNN"],
    "TrustScore": [
        mean_score,
        median_score,
        knn_score
    ],
    "MAE": [
        mean_mae,
        median_mae,
        knn_mae
    ],
    "RMSE": [
        mean_rmse,
        median_rmse,
        knn_rmse
    ]
})

results_df.to_csv(
    "results/experiment_results.csv",
    index=False
)

print("\nResults exported.")

trace_agent = TraceAgent()

trace = trace_agent.generate_trace(
    column="Age",
    issue_type="missing_value",
    scores=scores,
    selected_method=best_method,
    validation_result=passed
)

trace_agent.save_trace(trace)

print("\nRepair trace saved.")