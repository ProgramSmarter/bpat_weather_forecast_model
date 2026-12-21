import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import mean_absolute_error, root_mean_squared_error

df = pd.read_parquet("data/processed/features.parquet")

train = df.loc[:"2025-06-30"]
  
test = df.loc["2025-07-01":]

X_train = train.drop(columns=["target"])
y_train = train["target"]

X_test = test.drop(columns=["target"])
y_test = test["target"]

ridge = make_pipeline(StandardScaler(), Ridge(alpha=1.0))
hgb = HistGradientBoostingRegressor(max_iter=300, learning_rate=0.05, max_depth=6, random_state=42)


ridge.fit(X_train, y_train)
ridge_preds = ridge.predict(X_test)

hgb.fit(X_train, y_train)
hgb_preds = hgb.predict(X_test)


print(mean_absolute_error(y_test, X_test["ci_lag_24"]))
print(root_mean_squared_error(y_test, X_test["ci_lag_24"]))

print(mean_absolute_error(y_test, hgb_preds))
print(root_mean_squared_error(y_test, hgb_preds))

print(mean_absolute_error(y_test, ridge_preds))
print(root_mean_squared_error(y_test, ridge_preds))