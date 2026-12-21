"""Live Streamlit web app for the BPAT 24-hour Grid Carbon Intensity Forecast.

Run locally:
    streamlit run app.py

Deploy free on Streamlit Community Cloud:
    1. Push repo (including models/bpat_48h_forecaster.joblib) to GitHub
    2. Go to https://share.streamlit.io -> New app -> select app.py
    3. Add EIA_API_KEY = "your_key" under Advanced settings -> Secrets
"""

import os
from datetime import datetime, timedelta, timezone
from pathlib import Path

import joblib
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
from dotenv import load_dotenv

from src.predict_live import build_features_48h, fetch_live_weather, fetch_recent_bpat

MODEL_PATH = Path("models/bpat_48h_forecaster.joblib")
PACIFIC = "America/Los_Angeles"

st.set_page_config(
    page_title="PNW Grid Carbon Forecast (BPAT)",
    page_icon="⚡",
    layout="wide",
)


def get_api_key() -> str | None:
    """Read EIA_API_KEY from Streamlit Secrets (cloud) or .env (local)."""
    try:
        key = st.secrets.get("EIA_API_KEY")
        if key:
            return key
    except Exception:
        pass
    load_dotenv()
    return os.getenv("EIA_API_KEY")


@st.cache_resource
def load_model() -> dict:
    """Load the saved >=48h-lag model artifact once per server process."""
    return joblib.load(MODEL_PATH)


@st.cache_data(ttl=3600, show_spinner="Fetching live EIA grid data & Open-Meteo weather...")
def get_live_inputs(_api_key: str, run_hour_iso: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Cache live API calls for 1 hour so visitors don't hammer EIA/Open-Meteo."""
    now_utc = pd.Timestamp(run_hour_iso)
    live_grid = fetch_recent_bpat(_api_key, now_utc - timedelta(days=10), now_utc)
    live_weather = fetch_live_weather()
    return live_grid, live_weather


def main() -> None:
    st.title("⚡ PNW Grid Carbon Forecast (`BPAT`)")
    st.caption(
        "Live **24-hour-ahead** carbon intensity forecast (gCO₂eq/kWh) for the "
        "Bonneville Power Administration using EIA-930 telemetry, Open-Meteo weather "
        "forecasts, and residual-target quantile gradient boosting (`>=48h` lags to "
        "account for EIA's ~20h real-time publication lag)."
    )

    api_key = get_api_key()
    if not api_key or api_key == "your_key_here":
        st.error(
            "Missing `EIA_API_KEY`. Locally, add it to `.env`. "
            "On Streamlit Cloud, add `EIA_API_KEY = \"...\"` in **App Settings → Secrets**."
        )
        st.stop()

    if not MODEL_PATH.exists():
        st.error(
            f"`{MODEL_PATH}` not found. Run `python -m src.save_deploy_model` first "
            "and commit the saved model file."
        )
        st.stop()

    artifact = load_model()
    q_models = artifact["quantile_models"]
    feature_cols = artifact["feature_cols"]

    # Sidebar controls
    with st.sidebar:
        st.header("Workload Scheduler")
        window_hours = st.slider(
            "Cleanest window length (hours)",
            min_value=1,
            max_value=6,
            value=3,
            help="Pick how long your EV charging, laundry, or batch compute job runs.",
        )
        if st.button("Refresh live data"):
            st.cache_data.clear()
        st.markdown("---")
        st.markdown(
            f"**Model trained through:** `{artifact['trained_through'][:10]}`\n\n"
            "**Source code:** EIA API v2 (`BPAT`) + Open-Meteo Forecast API"
        )

    now_utc = datetime.now(timezone.utc).replace(minute=0, second=0, microsecond=0)
    next_24h = pd.date_range(start=now_utc + timedelta(hours=1), periods=24, freq="h", tz="UTC")

    live_grid, live_weather = get_live_inputs(api_key, now_utc.isoformat())
    live_feat = build_features_48h(live_grid, live_weather)
    X_live = live_feat.reindex(next_24h)[feature_cols]

    missing_count = int(X_live.isna().sum().sum())
    if missing_count > 0:
        st.warning(
            f"Filled {missing_count} missing live input cell(s) (possible EIA gap) via forward/back fill."
        )
        X_live = X_live.ffill().bfill()

    p50 = X_live["ci_lag_48"] + q_models[0.5].predict(X_live)
    p10 = np.minimum(X_live["ci_lag_48"] + q_models[0.1].predict(X_live), p50)
    p90 = np.maximum(X_live["ci_lag_48"] + q_models[0.9].predict(X_live), p50)

    out = pd.DataFrame(
        {
            "Gorge Wind (km/h)": X_live["gorge_wind_speed_100m"].values,
            "p10": p10.values,
            "p50": p50.values,
            "p90": p90.values,
        },
        index=next_24h.tz_convert(PACIFIC),
    )

    roll = out["p50"].rolling(window_hours).mean()
    best_last_hr = roll.idxmin()
    best_start = best_last_hr - timedelta(hours=window_hours - 1)
    best_end = best_last_hr + timedelta(hours=1)
    best_avg = float(roll.loc[best_last_hr])
    overall_avg = float(out["p50"].mean())
    pct_cleaner = (overall_avg - best_avg) / overall_avg * 100

    latest_eia_pt = live_grid.index.max().tz_convert(PACIFIC)
    lag_hours = (datetime.now(timezone.utc) - live_grid.index.max().to_pydatetime()).total_seconds() / 3600

    # Top KPI row
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("24h Avg Forecast", f"{overall_avg:.1f} gCO₂/kWh")
    c2.metric(
        f"Best {window_hours}h Window",
        f"{best_start:%a %H:%M} – {best_end:%H:%M}",
        f"{pct_cleaner:.1f}% cleaner vs avg",
    )
    c3.metric("Window Avg CI", f"{best_avg:.1f} gCO₂/kWh")
    c4.metric(
        "Latest EIA Data",
        f"{latest_eia_pt:%b %d %H:%M}",
        f"{lag_hours:.1f}h ago",
        delta_color="off",
    )

    # Forecast + Wind stacked charts
    fig, (ax1, ax2) = plt.subplots(
        2, 1, figsize=(11, 6.2), sharex=True, gridspec_kw={"height_ratios": [2.2, 1]}
    )

    ax1.fill_between(
        out.index,
        out["p10"],
        out["p90"],
        alpha=0.22,
        color="tab:green",
        label="80% uncertainty band [p10, p90]",
    )
    ax1.plot(
        out.index,
        out["p50"],
        linewidth=2.4,
        color="tab:green",
        marker="o",
        markersize=4,
        label="Forecast (p50 median)",
    )
    ax1.axvspan(
        best_start,
        best_end,
        alpha=0.18,
        color="gold",
        label=f"Cleanest {window_hours}h window",
    )
    ax1.axhline(overall_avg, color="gray", linestyle="--", linewidth=1, alpha=0.7, label="24h avg")
    ax1.set_ylabel("Carbon Intensity\n(gCO₂eq / kWh)")
    ax1.set_title("Next 24 Hours — BPAT Carbon Intensity & Columbia Gorge Wind (Pacific Time)")
    ax1.legend(loc="upper left", ncol=2, frameon=True)
    ax1.grid(alpha=0.3)

    ax2.fill_between(out.index, 0, out["Gorge Wind (km/h)"], alpha=0.25, color="tab:blue")
    ax2.plot(out.index, out["Gorge Wind (km/h)"], linewidth=1.8, color="tab:blue")
    ax2.set_ylabel("100m Wind\n(km/h)")
    ax2.set_xlabel("Local Time (Pacific)")
    ax2.grid(alpha=0.3)
    ax2.xaxis.set_major_formatter(mdates.DateFormatter("%a %H:%M", tz=out.index.tz))
    fig.autofmt_xdate()
    fig.tight_layout()
    st.pyplot(fig)
    plt.close(fig)

    # Hourly table + Technical Details
    tab_table, tab_details = st.tabs(["Hourly Forecast Table", "Model & Evaluation Details"])
    with tab_table:
        display_df = out.copy()
        display_df.index = display_df.index.strftime("%a %b %d, %H:%M %Z")
        display_df = display_df.rename(
            columns={"p10": "p10 (Low)", "p50": "p50 (Forecast)", "p90": "p90 (High)"}
        ).round(1)
        st.dataframe(display_df, use_container_width=True)

    with tab_details:
        col_a, col_b = st.columns(2)
        with col_a:
            st.markdown("#### Deployable `>=48h`-Lag Test Set (`2025-07` → `2025-12`)")
            st.table(
                pd.DataFrame(
                    [
                        {"Model": "Baseline (ci_lag_48)", "MAE": 9.32, "RMSE": 13.19},
                        {"Model": "Ridge (alpha=1)", "MAE": 7.69, "RMSE": 10.45},
                        {"Model": "HGB Δ (RMSE)", "MAE": 7.64, "RMSE": 10.51},
                        {"Model": "HGB Δ (p50 median)", "MAE": 7.46, "RMSE": 10.87},
                        {"Model": "Ensemble (Ridge+HGB Δ)", "MAE": 7.52, "RMSE": 10.31},
                    ]
                ).set_index("Model")
            )
        with col_b:
            st.markdown("#### Why `>=48h` Lags Instead of `>=24h`?")
            st.markdown(
                "- An initial **24h-lag** model hit **MAE 5.39** vs. **6.53** baseline (**-17.5%**), "
                "with **77.2%** coverage on its 80% interval.\n"
                "- Auditing live **EIA-930** latency revealed a **~20-hour reporting lag**, meaning "
                "`ci_lag_24` is not yet published for most of the next 24 hours.\n"
                "- Re-architecting around **`>=48h` lags** guarantees zero missing live inputs "
                "while cutting error by **-20.0% MAE / -21.8% RMSE** vs. baseline."
            )
            st.caption(
                "Emission factors: IPCC AR5 median lifecycle approximations (gCO₂eq/kWh). "
                "Models average (not marginal) carbon intensity."
            )


if __name__ == "__main__":
    main()
