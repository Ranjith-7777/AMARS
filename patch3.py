with open('experiments/baseline_comparison.py') as f:
    content = f.read()

content = content.replace(
    'AMARS_AGENTS = {\n    "mean":       MeanRepairAgent(),\n    "median":     MedianRepairAgent(),\n    "knn":        KNNRepairAgent(),\n    "regression": RegressionRepairAgent(),\n}',
    'from agents.repair_agents import get_numeric_agents\nAMARS_AGENTS = get_numeric_agents()'
)

with open('experiments/baseline_comparison.py', 'w') as f:
    f.write(content)
print('Done')
