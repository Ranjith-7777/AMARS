with open('agents/repair_agents.py') as f:
    content = f.read()

content = content.replace(
    'if abs(skewness) >= 0.75:',
    '''# Only apply log transform if skew is strong AND column has weak linear signal
        from sklearn.linear_model import LinearRegression as LR
        from sklearn.model_selection import cross_val_score
        import warnings
        warnings.filterwarnings("ignore")
        _X = X_train.values
        _y = y_train.values
        try:
            _r2 = cross_val_score(LR(), _X, _y, cv=3, scoring="r2").mean()
        except Exception:
            _r2 = 0.0
        # Use log regression only if skew is high AND linear fit is weak
        if abs(skewness) >= 0.75 and _r2 < 0.80:'''
)

with open('agents/repair_agents.py', 'w') as f:
    f.write(content)
print('Done')
