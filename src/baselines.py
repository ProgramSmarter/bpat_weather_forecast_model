import pandas as pd
df = pd.read_parquet("data/processed/bpat_hourly.parquet")
df["pred_24h"] = df["carbon_intensity"].shift(24)
df["pred_168h"] = df["carbon_intensity"].shift(168)

test = df.loc["2025-07-01":]

def mae(actual, pred):
    return (actual-pred).abs().mean()

def rmse(actual, pred):
    return ((actual-pred)**2).mean()**0.5

print(rmse(test["carbon_intensity"], test["pred_24h"]))
print(rmse(test["carbon_intensity"], test["pred_168h"]))

print(mae(test["carbon_intensity"], test["pred_24h"]))
print(mae(test["carbon_intensity"], test["pred_168h"]))