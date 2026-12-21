"""Check how many hours behind real time EIA's latest BPAT data actually is.

Run from the project root:
    python src/check_eia_lag.py
"""

import os
from datetime import datetime, timezone
from zoneinfo import ZoneInfo

import requests
from dotenv import load_dotenv

API_URL = "https://api.eia.gov/v2/electricity/rto/fuel-type-data/data/"


def main() -> None:
    load_dotenv()
    api_key = os.getenv("EIA_API_KEY")
    if not api_key:
        raise ValueError("Missing EIA_API_KEY in .env")

    # Sort newest-first ("desc") and grab just the top 1 row
    params = {
        "api_key": api_key,
        "frequency": "hourly",
        "data[0]": "value",
        "facets[respondent][]": "BPAT",
        "sort[0][column]": "period",
        "sort[0][direction]": "desc",
        "length": 1,
    }
    resp = requests.get(API_URL, params=params, timeout=30)
    resp.raise_for_status()

    latest_str = resp.json()["response"]["data"][0]["period"]
    latest_utc = datetime.strptime(latest_str, "%Y-%m-%dT%H").replace(tzinfo=timezone.utc)
    now_utc = datetime.now(timezone.utc)
    lag_hours = (now_utc - latest_utc).total_seconds() / 3600

    pt = ZoneInfo("America/Los_Angeles")
    print(f"Current time : {now_utc.astimezone(pt):%Y-%m-%d %H:%M %Z} ({now_utc:%H:%M UTC})")
    print(f"Latest EIA   : {latest_utc.astimezone(pt):%Y-%m-%d %H:%M %Z} ({latest_utc:%H:%M UTC})")
    print(f"Reporting lag: {lag_hours:.1f} hours behind real time")

    if lag_hours <= 2:
        print("-> Great news: ci_lag_24 works cleanly for live 24h-ahead forecasts!")
    else:
        print("-> Good catch: for guaranteed live 24h-ahead forecasts, use >=48h lags (or BPA's live feed)!")


if __name__ == "__main__":
    main()
