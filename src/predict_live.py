"""Deployable >=48h-lag BPAT model + REAL live 24-hour-ahead forecast.

Why >=48h lags?
    check_eia_lag.py proved EIA-930 lags ~20h behind real time, so lag_24 does
    NOT exist yet for most of the next 24 hours. Using >=48h lags guarantees
    every single input exists at live inference time!

Run from the project root:
    python src/predict_live.py
"""

import os
from datetime import datetime, timedelta, timezone
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import requests
from dotenv import load_dotenv
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, root_mean_squared_error
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

GRID_HIST_PATH = Path("data/processed/bpat_hourly.parquet")
WEATHER_HIST_PATH = Path("data/raw/bpat_weather.parquet")
REPORTS_DIR = Path("reports")

EIA_URL = "https://api.eia.gov/v2/electricity/rto/fuel-type-data/data/"
OPEN_METEO_URL = "https://api.open-meteo.com/v1/forecast"

FUELS = ["NG", "NUC", "OTH", "SNB", "SUN", "WAT", "WND"]
EMISSION_FACTORS = {
    "NG": 490,
    "OTH": 300,
    "SNB": 50,
    "SUN": 45,
    "WAT": 24,
    "NUC": 12,
    "WND": 11,
}
LOCATIONS = {
    "gorge": (45.70, -120.75),
    "seattle": (47.61, -122.33),
}
HOURLY_VARS = [
    "temperature_2m",
    "wind_speed_100m",
    "wind_direction_100m",
    "surface_pressure",
    "precipitation",
    "shortwave_radiation",
]


def build_features_48h(grid: pd.DataFrame, weather: pd.DataFrame) -> pd.DataFrame:
    """Build deployable features using ONLY >=48h grid lags + weather + calendar."""
    all_idx = grid.index.union(weather.index).sort_values()
    g = grid.reindex(all_idx)
    w = weather.reindex(all_idx)

    feat = w.copy()
    feat["target"] = g["carbon_intensity"]

    # Grid lags strictly >= 48 hours (guaranteed published despite ~20h EIA lag!)
    feat["ci_lag_48"] = g["carbon_intensity"].shift(48)
    feat["ci_lag_72"] = g["carbon_intensity"].shift(72)
    feat["ci_lag_168"] = g["carbon_intensity"].shift(168)
    feat["ci_roll_mean_24_at48"] = g["carbon_intensity"].shift(48).rolling(24).mean()
    feat["ng_lag_48"] = g["NG"].shift(48)
    feat["wat_lag_48"] = g["WAT"].shift(48)
    feat["wnd_lag_48"] = g["WND"].shift(48)

    # Physics & weather delta features
    feat["gorge_wind_cubed"] = feat["gorge_wind_speed_100m"] ** 3
    feat["pressure_diff"] = feat["seattle_surface_pressure"] - feat["gorge_surface_pressure"]
    feat["gorge_wind_change_24h"] = (
        feat["gorge_wind_speed_100m"] - feat["gorge_wind_speed_100m"].shift(24)
    )
    feat["seattle_temp_change_24h"] = (
        feat["seattle_temperature_2m"] - feat["seattle_temperature_2m"].shift(24)
    )

    # Calendar + cyclical features
    feat["hour"] = feat.index.hour
    feat["dayofweek"] = feat.index.day_of_week
    feat["dayofyear"] = feat.index.day_of_year
    feat["hour_sin"] = np.sin(2 * np.pi * feat["hour"] / 24)
    feat["hour_cos"] = np.cos(2 * np.pi * feat["hour"] / 24)
    feat["dayofyear_sin"] = np.sin(2 * np.pi * feat["dayofyear"] / 365.25)
    feat["dayofyear_cos"] = np.cos(2 * np.pi * feat["dayofyear"] / 365.25)

    return feat


def fetch_recent_bpat(api_key: str, start_utc: datetime, end_utc: datetime) -> pd.DataFrame:
    """Pull recent EIA BPAT hours and compute carbon_intensity with the exact same pipeline."""
    params = {
        "api_key": api_key,
        "frequency": "hourly",
        "data[0]": "value",
        "facets[respondent][]": "BPAT",
        "start": start_utc.strftime("%Y-%m-%dT%H"),
        "end": end_utc.strftime("%Y-%m-%dT%H"),
        "sort[0][column]": "period",
        "sort[0][direction]": "asc",
        "length": 5000,
    }
    resp = requests.get(EIA_URL, params=params, timeout=30)
    resp.raise_for_status()
    rows = resp.json()["response"]["data"]
    if not rows:
        raise RuntimeError("EIA returned no recent BPAT rows.")

    raw = pd.DataFrame(rows)
    raw["period"] = pd.to_datetime(raw["period"], utc=True)
    raw["value"] = pd.to_numeric(raw["value"], errors="coerce")

    wide = raw.pivot(index="period", columns="fueltype", values="value")
    wide = wide.reindex(columns=FUELS).fillna(0).clip(lower=0)

    total_gen = wide.sum(axis=1)
    total_emissions = sum(wide[f] * ef for f, ef in EMISSION_FACTORS.items())
    wide["total_mwh"] = total_gen
    wide["carbon_intensity"] = total_emissions / total_gen
    return wide


def fetch_live_weather() -> pd.DataFrame:
    """Fetch recent past (for 24h deltas) + upcoming hourly forecasts from Open-Meteo."""
    frames = []
    for name, (lat, lon) in LOCATIONS.items():
        params = {
            "latitude": lat,
            "longitude": lon,
            "hourly": ",".join(HOURLY_VARS),
            "past_days": 3,
            "forecast_days": 3,
            "timezone": "UTC",
        }
        resp = requests.get(OPEN_METEO_URL, params=params, timeout=30)
        resp.raise_for_status()
        df = pd.DataFrame(resp.json()["hourly"])
        df["period"] = pd.to_datetime(df.pop("time"), utc=True)
        frames.append(df.set_index("period").add_prefix(f"{name}_"))
    return pd.concat(frames, axis=1)


def main() -> None:
    load_dotenv()
    api_key = os.getenv("EIA_API_KEY")
    if not api_key:
        raise ValueError("Missing EIA_API_KEY in .env")

    # --- 1. Evaluate the truly deployable >=48h-lag model on historical test set ---
    hist_grid = pd.read_parquet(GRID_HIST_PATH)
    hist_weather = pd.read_parquet(WEATHER_HIST_PATH)
    hist_feat = build_features_48h(hist_grid, hist_weather).dropna()

    train = hist_feat.loc[:"2025-06-30"]
    test = hist_feat.loc["2025-07-01":]

    X_train = train.drop(columns=["target"])
    y_train = train["target"]
    X_test = test.drop(columns=["target"])
    y_test = test["target"]

    y_train_delta = y_train - X_train["ci_lag_48"]

    ridge = make_pipeline(StandardScaler(), Ridge(alpha=1.0)).fit(X_train, y_train)
    hgb_params = dict(
        max_iter=300,
        learning_rate=0.03,
        max_depth=3,
        min_samples_leaf=80,
        l2_regularization=10.0,
        random_state=42,
    )
    hgb_rmse = HistGradientBoostingRegressor(**hgb_params).fit(X_train, y_train_delta)
    q_models = {
        q: HistGradientBoostingRegressor(loss="quantile", quantile=q, **hgb_params).fit(
            X_train, y_train_delta
        )
        for q in (0.1, 0.5, 0.9)
    }

    base_pred = X_test["ci_lag_48"]
    ridge_pred = ridge.predict(X_test)
    hgb_pred = X_test["ci_lag_48"] + hgb_rmse.predict(X_test)
    p50_pred = X_test["ci_lag_48"] + q_models[0.5].predict(X_test)
    p10_pred = np.minimum(X_test["ci_lag_48"] + q_models[0.1].predict(X_test), p50_pred)
    p90_pred = np.maximum(X_test["ci_lag_48"] + q_models[0.9].predict(X_test), p50_pred)
    blend_pred = 0.5 * ridge_pred + 0.5 * hgb_pred
    coverage = float(((y_test >= p10_pred) & (y_test <= p90_pred)).mean())

    print("=== Deployable >=48h-Lag Test Scoreboard (vs ~20h EIA latency) ===")
    for name, preds in [
        ("Baseline (ci_lag_48)", base_pred),
        ("Ridge (alpha=1)", ridge_pred),
        ("HGB Delta (RMSE)", hgb_pred),
        ("HGB Delta (p50 median)", p50_pred),
        ("Ensemble (Ridge+HGB Δ)", blend_pred),
    ]:
        print(
            f"  {name:24s} | MAE: {mean_absolute_error(y_test, preds):5.2f} | "
            f"RMSE: {root_mean_squared_error(y_test, preds):5.2f}"
        )
    print(f"  80% interval [p10, p90] empirical coverage: {coverage * 100:.1f}%")

    # Refit final production models on ALL 2024-2025 history for live inference
    X_all = hist_feat.drop(columns=["target"])
    y_all = hist_feat["target"]
    y_all_delta = y_all - X_all["ci_lag_48"]
    q_prod = {
        q: HistGradientBoostingRegressor(loss="quantile", quantile=q, **hgb_params).fit(
            X_all, y_all_delta
        )
        for q in (0.1, 0.5, 0.9)
    }

    # --- 2. Fetch REAL live EIA + Open-Meteo data & forecast the next 24 hours ---
    now_utc = datetime.now(timezone.utc).replace(minute=0, second=0, microsecond=0)
    next_24h = pd.date_range(start=now_utc + timedelta(hours=1), periods=24, freq="h", tz="UTC")

    print("\nFetching recent live BPAT data from EIA & live forecast from Open-Meteo...")
    live_grid = fetch_recent_bpat(api_key, now_utc - timedelta(days=10), now_utc)
    live_weather = fetch_live_weather()

    live_feat = build_features_48h(live_grid, live_weather)
    X_live = live_feat.reindex(next_24h).drop(columns=["target"])

    missing = X_live.isna().sum()
    if missing.any():
        print("\nWARNING - Missing live inputs detected:")
        print(missing[missing > 0].to_string())
        X_live = X_live.ffill().bfill()

    p50 = X_live["ci_lag_48"] + q_prod[0.5].predict(X_live)
    p10 = np.minimum(X_live["ci_lag_48"] + q_prod[0.1].predict(X_live), p50)
    p90 = np.maximum(X_live["ci_lag_48"] + q_prod[0.9].predict(X_live), p50)

    out = pd.DataFrame(
        {
            "gorge_wind_kmh": X_live["gorge_wind_speed_100m"].values,
            "p10": p10.values,
            "p50": p50.values,
            "p90": p90.values,
        },
        index=next_24h.tz_convert("America/Los_Angeles"),
    )

    print(f"\n=== LIVE BPAT Forecast: Next 24 Hours (Latest EIA: {live_grid.index.max().tz_convert('America/Los_Angeles'):%Y-%m-%d %H:%M %Z}) ===")
    print(f"  {'Local Time (PT)':18s} | {'Wind':>7s} | {'p50':>6s} | {'80% Range [p10–p90]':>19s}")
    print("  " + "-" * 60)
    for ts, row in out.iterrows():
        print(
            f"  {ts:%a %b %d %H:%M}  | {row['gorge_wind_kmh']:5.1f}km | "
            f"{row['p50']:6.1f} | [{row['p10']:5.1f} – {row['p90']:5.1f}]"
        )

    roll3 = out["p50"].rolling(3).mean()
    best_end = roll3.idxmin()
    best_start = best_end - timedelta(hours=2)
    print(
        f"\n  -> Cleanest 3-hour window: {best_start:%a %H:%M} – {best_end + timedelta(hours=1):%H:%M %Z} "
        f"(avg ~{roll3.loc[best_end]:.1f} vs 24h avg ~{out['p50'].mean():.1f} gCO2/kWh)"
    )

    # Save live forecast chart
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(11, 4.5))
    ax.fill_between(
        out.index, out["p10"], out["p90"], alpha=0.25, color="tab:green", label="80% range [p10, p90]"
    )
    ax.plot(out.index, out["p50"], linewidth=2.2, color="tab:green", marker="o", markersize=4, label="Forecast (p50)")
    ax.axvspan(best_start, best_end + timedelta(hours=1), alpha=0.15, color="gold", label="Cleanest 3h window")
    ax.set_title(f"LIVE BPAT 24-Hour Carbon Intensity Forecast (generated {now_utc.astimezone(out.index.tz):%Y-%m-%d %H:%M %Z})")
    ax.set_ylabel("gCO₂eq / kWh")
    ax.legend()
    ax.grid(alpha=0.3)
    fig.autofmt_xdate()
    fig.tight_layout()
    fig.savefig(REPORTS_DIR / "06_live_24h_forecast.png", dpi=150)
    plt.close(fig)
    print(f"  -> Saved chart to {REPORTS_DIR / '06_live_24h_forecast.png'}")


if __name__ == "__main__":
    main()
