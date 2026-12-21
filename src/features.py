import pandas as pd, numpy as np, pyarrow

grid = pd.read_parquet("data/processed/bpat_hourly.parquet")

  
weather = pd.read_parquet("data/raw/bpat_weather.parquet")

  
df = grid.join(weather)

feat = weather.copy()

feat['target'] = df['carbon_intensity']

feat["ci_lag_24"] = df["carbon_intensity"].shift(24)

  
feat["ci_lag_48"] = df["carbon_intensity"].shift(48)

  
feat["ci_lag_168"] = df["carbon_intensity"].shift(168)


feat["ci_roll_mean_24"] = df["carbon_intensity"].shift(24).rolling(24).mean()

feat["ng_lag_24"] = df["NG"].shift(24)
feat["wat_lag_24"] = df["WAT"].shift(24)
feat["wnd_lag_24"] = df["WND"].shift(24)

feat["gorge_wind_cubed"] = feat["gorge_wind_speed_100m"] ** 3

feat["hour"] = feat.index.hour

  
feat["dayofweek"] = feat.index.dayofweek

  
feat["dayofyear"] = feat.index.dayofyear

feat["hour_sin"] = np.sin(2 * np.pi * feat["hour"] / 24)
  
feat["hour_cos"] = np.cos(2 * np.pi * feat["hour"] / 24)

feat['dayofyear_sin'] = np.sin(2* np.pi * feat["dayofyear"] /365.25)
feat['dayofyear_cos'] = np.cos(2* np.pi * feat["dayofyear"] /365.25)

feat["pressure_diff"] = feat["seattle_surface_pressure"] - feat["gorge_surface_pressure"]
feat["gorge_wind_change_24h"] = feat["gorge_wind_speed_100m"] - feat["gorge_wind_speed_100m"].shift(24)
feat["seattle_temp_change_24h"] = feat["seattle_temperature_2m"] - feat["seattle_temperature_2m"].shift(24)

feat = feat.dropna()

feat.to_parquet("data/processed/features.parquet", engine="pyarrow")

print(feat.shape)
print(feat.columns.tolist())