"""Quick exploratory plots and emission-factor sensitivity check for BPAT.

Run from the project root:
    python src/eda_plots.py
"""

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

DATA_PATH = Path("data/processed/bpat_hourly.parquet")
REPORTS_DIR = Path("reports")
FUELS = ["NG", "NUC", "OTH", "SNB", "SUN", "WAT", "WND"]


def main() -> None:
    df = pd.read_parquet(DATA_PATH)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Check average % share of every fuel type
    print("=== Average % of total BPAT generation (2024-2025) ===")
    shares = (df[FUELS].sum() / df["total_mwh"].sum() * 100).sort_values(ascending=False)
    for fuel, pct in shares.items():
        print(f"  {fuel:4s}: {pct:5.2f}%")

    # 2. Sensitivity check: how much does our assumed OTH factor (300) matter?
    print("\n=== Sensitivity check: changing OTH emission factor ===")
    base_emissions = (
        df["NG"] * 490
        + df["SNB"] * 50
        + df["SUN"] * 45
        + df["WAT"] * 24
        + df["NUC"] * 12
        + df["WND"] * 11
    )
    for oth_ef in (0, 300, 600):
        ci = (base_emissions + df["OTH"] * oth_ef) / df["total_mwh"]
        print(f"  OTH={oth_ef:3d} -> mean CI = {ci.mean():.2f} gCO2/kWh (std = {ci.std():.2f})")

    # Convert index to Pacific Time *only for human-readable charts*
    pt = df.copy()
    pt.index = pt.index.tz_convert("America/Los_Angeles")

    # Plot 1: Full 2-year daily average (shows seasonality!)
    daily = pt["carbon_intensity"].resample("D").mean()
    fig, ax = plt.subplots(figsize=(11, 4))
    daily.plot(ax=ax, linewidth=1.2)
    ax.set_title("BPAT Daily Average Carbon Intensity (2024–2025)")
    ax.set_ylabel("gCO₂eq / kWh")
    ax.set_xlabel("")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(REPORTS_DIR / "01_daily_seasonality.png", dpi=150)
    plt.close(fig)

    # Plot 2: Average carbon intensity by hour of day in Seattle time
    hourly_avg = pt.groupby(pt.index.hour)["carbon_intensity"].mean()
    fig, ax = plt.subplots(figsize=(8, 4))
    hourly_avg.plot(kind="bar", ax=ax)
    ax.set_title("BPAT Average Carbon Intensity by Hour of Day (Pacific Time)")
    ax.set_ylabel("gCO₂eq / kWh")
    ax.set_xlabel("Hour of day (0 = midnight, 12 = noon)")
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(REPORTS_DIR / "02_hourly_profile.png", dpi=150)
    plt.close(fig)

    # Plot 3: 10-day zoomed-in view around the dirtiest hour
    zoom = pt.loc["2025-09-18":"2025-09-27", "carbon_intensity"]
    fig, ax = plt.subplots(figsize=(11, 4))
    zoom.plot(ax=ax, linewidth=1.5)
    ax.set_title("BPAT Hourly Carbon Intensity (Sept 18–27, 2025 — Pacific Time)")
    ax.set_ylabel("gCO₂eq / kWh")
    ax.set_xlabel("")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(REPORTS_DIR / "03_sept_zoom.png", dpi=150)
    plt.close(fig)

    print(f"\nSaved 3 plots to {REPORTS_DIR}/")


if __name__ == "__main__":
    main()
