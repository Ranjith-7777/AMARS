with open('experiments/baseline_comparison.py') as f:
    content = f.read()

content = content.replace(
    'print(f"  AMARS → {best_method} (trust={round(best_score,4)}) MAE={amars_mae}")',
    'print(f"  AMARS → {best_method.upper()} (trust={round(best_score,4)}) MAE={amars_mae}")'
)

with open('experiments/baseline_comparison.py', 'w') as f:
    f.write(content)
print('Done')
