"""Fetch 2 years of hourly weather data for BPAT wind & demand regions (Open-Meteo).

No API key required! Saves UTC hourly weather to data/raw/bpat_weather.parquet.

Run from the project root:
    python src/fetch_weather.py
"""

from pathlib import Path

import pandas as pd
import requests

API_URL = "https://historical-forecast-api.open-meteo.com/v1/forecast"
START_DATE = "2024-01-01"
END_DATE = "2025-12-31"
OUTPUT_PATH = Path("data/raw/bpat_weather.parquet")

# Key BPAT locations:
# - gorge:   Columbia River Gorge (heart of PNW wind farms)
# - seattle: Puget Sound (major electricity demand / temperature center)
LOCATIONS = {
    "gorge": (45.70, -120.75),
    "seattle": (47.61, -122.33),
}

HOURLY_VARS = [
    "temperature_2m",
    "wind_speed_100m",      # ~turbine hub height! (power scales with v^3)
    "wind_direction_100m",
    "surface_pressure",     # pressure drops -> weather fronts & wind storms
    "precipitation",        # rain/snow -> future river/hydro inflow signal
    "shortwave_radiation",  # solar irradiance
]


def fetch_location(name: str, lat: float, lon: float) -> pd.DataFrame:
    """Download hourly weather for one lat/lon point and prefix column names."""
    params = {
        "latitude": lat,
        "longitude": lon,
        "start_date": START_DATE,
        "end_date": END_DATE,
        "hourly": ",".join(HOURLY_VARS),
        "timezone": "UTC",  # MUST match our UTC grid timestamps!
    }
    response = requests.get(API_URL, params=params, timeout=60)
    response.raise_for_status()

    hourly = response.json()["hourly"]
    df = pd.DataFrame(hourly)
    df["period"] = pd.to_datetime(df.pop("time"), utc=True)
    df = df.set_index("period")

    # Rename columns like "wind_speed_100m" -> "gorge_wind_speed_100m"
    df = df.add_prefix(f"{name}_")
    return df


def main() -> None:
    frames = []
    for name, (lat, lon) in LOCATIONS.items():
        print(f"Fetching weather for {name} ({lat}, {lon})...")
        frames.append(fetch_location(name, lat, lon))

    # Combine both locations side-by-side lined up by UTC timestamp
    weather = pd.concat(frames, axis=1)

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    weather.to_parquet(OUTPUT_PATH)

    print(f"\nSaved {weather.shape[0]:,} rows x {weather.shape[1]} cols to {OUTPUT_PATH}")
    print(f"Date range: {weather.index.min()} -> {weather.index.max()}")
    print("\nMissing values per column:")
    print(weather.isna().sum().to_string())


if __name__ == "__main__":
    main()
