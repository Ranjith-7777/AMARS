with open('experiments/baseline_comparison.py') as f:
    content = f.read()

content = content.replace(
    '        rows.append({\n            "Dataset":  dataset_name,\n            "Column":   col,\n            "Method":   f"AMARS ({best_method})",',
    '        rows.append({\n            "Dataset":  dataset_name,\n            "Column":   col,\n            "Method":   f"AMARS ({best_method.upper()})",'
)

with open('experiments/baseline_comparison.py', 'w') as f:
    f.write(content)
print('Done')
