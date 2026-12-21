"""Streamlit dashboard for the BPAT electricity carbon-intensity forecast.

Run with ``streamlit run app.py`` and set EIA_API_KEY in .env or Streamlit secrets.
"""

import os
from datetime import datetime, timedelta, timezone
from pathlib import Path

import altair as alt
import joblib
import numpy as np
import pandas as pd
import streamlit as st
from dotenv import load_dotenv

from src.predict_live import build_features_48h, fetch_live_weather, fetch_recent_bpat

MODEL_PATH = Path(__file__).parent / "models/bpat_48h_forecaster.joblib"
PACIFIC = "America/Los_Angeles"

st.set_page_config(page_title="BPAT Carbon Forecast", page_icon="⚡", layout="centered")
st.markdown(
    """
    <style>
    .block-container { max-width: 850px; padding-top: 3rem; padding-bottom: 4rem; }
    h1 { letter-spacing: -0.035em; }
    .recommendation {
        background: rgba(35, 130, 99, 0.09);
        border: 1px solid rgba(35, 130, 99, 0.25);
        border-radius: 12px;
        padding: 1.35rem 1.5rem;
        margin: 0.5rem 0 1.3rem;
    }
    .recommendation-label { font-size: 0.85rem; font-weight: 600; opacity: 0.8; }
    .recommendation-time { font-size: 1.6rem; font-weight: 700; line-height: 1.3; margin: 0.35rem 0; }
    .recommendation-detail { font-size: 0.95rem; opacity: 0.85; }
    [data-testid="stMetricValue"] { font-size: 1.6rem; }
    </style>
    """,
    unsafe_allow_html=True,
)


def fmt_time(ts: pd.Timestamp) -> str:
    return ts.strftime("%I:%M %p").lstrip("0")


def fmt_day_time(ts: pd.Timestamp) -> str:
    return f"{ts:%a, %b} {ts.day}, {fmt_time(ts)}"


def get_api_key() -> str | None:
    try:
        key = st.secrets.get("EIA_API_KEY")
        if key:
            return key
    except (FileNotFoundError, KeyError):
        pass
    load_dotenv()
    return os.getenv("EIA_API_KEY")


@st.cache_resource
def load_model() -> dict:
    return joblib.load(MODEL_PATH)


@st.cache_data(ttl=3600, show_spinner=False)
def get_live_inputs(_api_key: str, run_hour_iso: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    now = pd.Timestamp(run_hour_iso)
    return fetch_recent_bpat(_api_key, now - timedelta(days=10), now), fetch_live_weather()


def main() -> None:
    st.title("When is electricity cleaner?")
    st.write(
        "A 24-hour carbon intensity forecast for the Bonneville Power Administration "
        "(BPAT) grid in the Pacific Northwest. Lower values mean less carbon per unit of electricity."
    )

    api_key = get_api_key()
    if not api_key or api_key == "your_key_here":
        st.error("Add `EIA_API_KEY` to your local `.env` file or Streamlit app secrets to load the forecast.")
        st.stop()
    if not MODEL_PATH.exists():
        st.error("The forecast model is missing. Run `python -m src.save_deploy_model` to create it.")
        st.stop()

    with st.spinner("Loading the latest grid and weather data…"):
        try:
            artifact = load_model()
            now = datetime.now(timezone.utc).replace(minute=0, second=0, microsecond=0)
            hours = pd.date_range(start=now + timedelta(hours=1), periods=24, freq="h", tz="UTC")
            grid, weather = get_live_inputs(api_key, now.isoformat())
            features = build_features_48h(grid, weather).reindex(hours)[artifact["feature_cols"]]
            missing = int(features.isna().sum().sum())
            if missing:
                features = features.ffill().bfill()
            if features.isna().any().any() or grid.empty:
                raise ValueError("Some required grid or weather inputs are unavailable.")
            models = artifact["quantile_models"]
            median = features["ci_lag_48"] + models[0.5].predict(features)
            low = np.minimum(features["ci_lag_48"] + models[0.1].predict(features), median)
            high = np.maximum(features["ci_lag_48"] + models[0.9].predict(features), median)
            if not np.isfinite(np.asarray([median, low, high])).all():
                raise ValueError("The model returned an incomplete forecast.")
        except Exception as exc:
            st.error("The forecast is temporarily unavailable. Please try again later.")
            with st.expander("Technical details"):
                st.code(f"{type(exc).__name__}: {exc}")
            if st.button("Try again"):
                st.cache_data.clear()
                st.rerun()
            st.stop()

    if missing:
        st.warning("Some recent inputs were missing, so nearby values were used. Treat this forecast with extra caution.")

    duration = st.slider("How long do you need?", 1, 6, 3, format="%d hours", help="Choose a consecutive window for a flexible task, such as charging or laundry.")
    pt = hours.tz_convert(PACIFIC)
    forecast = pd.DataFrame({"time": hours, "forecast": np.asarray(median), "low": np.asarray(low), "high": np.asarray(high)})
    forecast["label"] = [f"{fmt_day_time(t)} {t:%Z}" for t in pt]
    rolling = forecast["forecast"].rolling(duration).mean()
    end_index = int(rolling.idxmin())
    start_index = end_index - duration + 1
    start = pt[start_index]
    end = (hours[end_index] + pd.Timedelta(hours=1)).tz_convert(PACIFIC)
    average = float(forecast["forecast"].mean())
    best = float(rolling.iloc[end_index])
    end_text = fmt_time(end) if start.date() == end.date() else fmt_day_time(end)
    if start.tzname() != end.tzname():
        window = f"{fmt_day_time(start)} {start:%Z} – {end_text} {end:%Z}"
    else:
        window = f"{fmt_day_time(start)} – {end_text} {end:%Z}"

    st.markdown(
        f'<div class="recommendation"><div class="recommendation-label">'
        f'BEST {duration}-HOUR WINDOW</div><div class="recommendation-time">{window}</div>'
        f'<div class="recommendation-detail">Forecast average: <strong>{best:.0f} gCO₂e/kWh</strong>'
        f' · Next 24-hour average: {average:.0f} gCO₂e/kWh</div></div>',
        unsafe_allow_html=True,
    )
    st.caption("The recommended window has the lowest average forecast intensity among consecutive hours in the next 24 hours.")

    st.subheader("The next 24 hours")
    st.caption("Lower is cleaner. The shaded range shows model uncertainty; actual values can fall outside it. Times are Pacific.")
    # Display Pacific wall times and include the timezone in each tooltip.
    chart_data = forecast.copy()
    chart_data["plot_time"] = pt.tz_localize(None)
    band = alt.Chart(chart_data).mark_area(color="#33866c", opacity=0.16).encode(
        x=alt.X("plot_time:T", title=None, axis=alt.Axis(format="%a %I %p", labelAngle=-30, tickCount=8)),
        y=alt.Y("low:Q", title="gCO₂e / kWh", scale=alt.Scale(zero=False)), y2="high:Q",
    )
    line = alt.Chart(chart_data).mark_line(color="#278264", strokeWidth=3, point=True).encode(
        x="plot_time:T", y="forecast:Q",
        tooltip=[alt.Tooltip("label:N", title="Pacific time"), alt.Tooltip("forecast:Q", title="Forecast (gCO₂e/kWh)", format=".1f"),
                 alt.Tooltip("low:Q", title="Lower estimate", format=".1f"), alt.Tooltip("high:Q", title="Upper estimate", format=".1f")],
    )
    st.altair_chart((band + line).properties(height=300), use_container_width=True)

    with st.expander("See hourly forecast"):
        table = forecast[["label", "forecast", "low", "high"]].copy()
        table.columns = ["Pacific time", "Forecast (gCO₂e/kWh)", "Lower estimate", "Upper estimate"]
        st.dataframe(table.round(1), hide_index=True, use_container_width=True)

    latest = grid.index.max().tz_convert(PACIFIC)
    age = (datetime.now(timezone.utc) - grid.index.max().to_pydatetime()).total_seconds() / 3600
    st.caption(f"Latest grid data: {fmt_day_time(latest)} {latest:%Z} ({max(age, 0):.0f} hours ago) · Weather: Open-Meteo · Grid data: EIA")
    if st.button("Refresh forecast"):
        st.cache_data.clear()
        st.rerun()

    with st.expander("About this forecast"):
        st.markdown(
            "This forecast estimates **average generation carbon intensity** for the BPAT balancing authority, "
            "using historical grid data and weather forecasts. It does not measure the emissions caused by "
            "a specific appliance or represent every electricity provider in the region.\n\n"
            "The line is the model’s median estimate. The shaded range runs from its 10th to 90th percentile "
            "estimates; it is not a guarantee. In the July–December 2025 test, the range contained about 72% "
            "of observations, and the median forecast had an average absolute error of 7.46 gCO₂e/kWh.\n\n"
            "Grid readings can arrive with a delay, so the model uses data at least 48 hours old. "
            "Carbon intensity uses lifecycle emissions factors."
        )
        st.caption(f"Model trained through {str(artifact.get('trained_through', 'unknown'))[:10]}.")


if __name__ == "__main__":
    main()
