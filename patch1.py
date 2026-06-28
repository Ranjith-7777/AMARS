with open('agents/repair_agents.py') as f:
    content = f.read()

new_agent = """

class LogRegressionRepairAgent(BaseRepairAgent):
    name = "log_regression"

    def repair(self, df, column):
        out = df.copy()
        numeric_cols = [
            c for c in out.select_dtypes(include="number").columns
            if c != column
        ]
        known   = out[out[column].notna()]
        unknown = out[out[column].isna()]

        if len(known) < 10 or len(unknown) == 0 or not numeric_cols:
            out[column] = out[column].fillna(out[column].median())
            return out

        skewness = known[column].skew()
        X_train  = known[numeric_cols].fillna(known[numeric_cols].median())
        y_train  = known[column]
        X_pred   = unknown[numeric_cols].fillna(known[numeric_cols].median())

        if abs(skewness) >= 0.75:
            shift     = max(0, -y_train.min() + 1)
            y_log     = np.log1p(y_train + shift)
            model     = LinearRegression()
            model.fit(X_train, y_log)
            log_preds = model.predict(X_pred)
            log_preds = np.clip(log_preds, y_log.mean() - 3*y_log.std(), y_log.mean() + 3*y_log.std())
            predictions = np.expm1(log_preds) - shift
        else:
            model = LinearRegression()
            model.fit(X_train, y_train)
            predictions = model.predict(X_pred)

        col_min = float(known[column].min())
        col_max = float(known[column].max())
        predictions = np.clip(predictions, col_min, col_max)
        out.loc[out[column].isna(), column] = predictions
        return out

"""

old_factory = """def get_numeric_agents() -> dict:
    return {
        "mean":       MeanRepairAgent(),
        "median":     MedianRepairAgent(),
        "knn":        KNNRepairAgent(),
        "regression": RegressionRepairAgent(),
    }"""

new_factory = """def get_numeric_agents() -> dict:
    return {
        "mean":           MeanRepairAgent(),
        "median":         MedianRepairAgent(),
        "knn":            KNNRepairAgent(),
        "regression":     RegressionRepairAgent(),
        "log_regression": LogRegressionRepairAgent(),
    }"""

content = content.replace(old_factory, new_agent + new_factory)

with open('agents/repair_agents.py', 'w') as f:
    f.write(content)
print('Done')
