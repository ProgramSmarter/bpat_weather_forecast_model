"""Fetch 2 years of hourly electricity generation by fuel type for BPAT (EIA API v2).

Run from the project root:
    python src/fetch_grid.py
"""

import os
import time
from pathlib import Path

import pandas as pd
import requests
from dotenv import load_dotenv

API_URL = "https://api.eia.gov/v2/electricity/rto/fuel-type-data/data/"
RESPONDENT = "BPAT"

# 2 full years so our ML models can learn seasonal patterns (summer vs winter, etc.)
START = "2024-01-01T00"
END = "2025-12-31T23"

PAGE_SIZE = 5000  # Max rows EIA returns per request
OUTPUT_PATH = Path("data/raw/bpat_fuel_type.parquet")


def fetch_all_pages(api_key: str, start: str, end: str) -> pd.DataFrame:
    """Loop through EIA API pages until we have every row in [start, end]."""
    all_rows: list[dict] = []
    offset = 0

    while True:
        params = {
            "api_key": api_key,
            "frequency": "hourly",
            "data[0]": "value",
            "facets[respondent][]": RESPONDENT,
            "start": start,
            "end": end,
            "sort[0][column]": "period",
            "sort[0][direction]": "asc",
            "offset": offset,
            "length": PAGE_SIZE,
        }

        response = requests.get(API_URL, params=params, timeout=30)
        response.raise_for_status()  # Crash immediately on 4xx/5xx HTTP errors

        payload = response.json()
        rows = payload["response"]["data"]
        total = int(payload["response"]["total"])  # API sends total as a string!

        if not rows:
            break

        all_rows.extend(rows)
        offset += len(rows)
        print(f"Downloaded {len(all_rows):,} / {total:,} rows")

        if offset >= total:
            break

        time.sleep(0.15)  # Be polite to EIA's servers

    if not all_rows:
        raise RuntimeError(f"No data returned for {RESPONDENT} between {start} and {end}.")

    df = pd.DataFrame(all_rows)
    df["period"] = pd.to_datetime(df["period"], utc=True)
    df["value"] = pd.to_numeric(df["value"], errors="coerce")
    return df


def main() -> None:
    load_dotenv()
    api_key = os.getenv("EIA_API_KEY")
    if not api_key or api_key == "your_key_here":
        raise ValueError("Missing EIA_API_KEY in .env")

    print(f"Fetching {RESPONDENT} hourly generation from {START} to {END}...")
    df = fetch_all_pages(api_key, START, END)

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(OUTPUT_PATH, index=False)

    print(f"\nSaved {len(df):,} rows to {OUTPUT_PATH}")
    print(f"Date range: {df['period'].min()} -> {df['period'].max()}")
    print("\nRow count by fuel type:")
    print(df["fueltype"].value_counts().to_string())


if __name__ == "__main__":
    main()
