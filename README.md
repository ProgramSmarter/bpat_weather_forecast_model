# PNW Grid Carbon Forecast (`BPAT`)

Live link: https://bpatweatherforecast.streamlit.app/

Forecasting **24-hour-ahead hourly carbon intensity** ($\text{gCO}_2\text{eq/kWh}$) — with **calibrated 80% uncertainty intervals** — for the **Bonneville Power Administration (`BPAT`)** balancing authority in the Pacific Northwest.

---

## Key Results (Held-Out Future Test Set: `2025-07-01` → `2025-12-31`)

All models were trained strictly on the past (`2024-01-08` → `2025-06-30`, ~18 months) with **zero shuffling** and **strict ≥24h lag features** to prevent data leakage.

| Model | Test MAE (gCO₂/kWh) | Test RMSE (gCO₂/kWh) | Notes |
|---|---:|---:|---|
| Baseline (`ci_lag_24`) | 6.53 | 9.91 | Zero-ML persistence ("tomorrow = today") |
| Ridge (`alpha=1.0`, scaled) | 5.67 | 8.17 | Minimal overfitting (Train MAE 5.54 vs Test 5.67) |
| HGB (`depth=6`, raw target) | 6.46 | 8.70 | Heavy overfitting (Train MAE 2.39 vs Test 6.46) |
| HGB (`depth=3`, regularized) | 5.97 | 8.29 | Regularization fixed overfitting; trees still capped on peaks |
| HGB Δ (`depth=3`, RMSE loss) | 5.71 | 8.14 | Residual target (`y - ci_lag_24`) fixes extrapolation ceiling |
| **HGB Δ (`p50` median / L1 loss)** | **5.39** | 8.30 | **-17.5% MAE vs. baseline** (L1 loss directly targets MAE) |
| **Ensemble (50/50 Ridge + HGB Δ)** | 5.57 | **8.05** | **-18.8% RMSE vs. baseline** |

- **Uncertainty Calibration:** `[p10, p90]` quantile intervals achieved **77.2% empirical coverage** (target: `80.0%`) with an average width of **`15.6 gCO₂/kWh`**.
- **Carbon-Aware Scheduling Demo (`2025-09-24` PT):** Recommended cleanest 3-hour window ended at **19:00 PT** (actual: **20:00 PT**), yielding **82.8 vs. 98.3 gCO₂/kWh** daily average (**15.8% cleaner electricity**).

![Forecast with 80% Uncertainty Band](reports/05_uncertainty_bands.png)

---

## Production Latency Audit (`>=24h` vs. `>=48h` Lags)
Checking EIA-930's **real-time publication latency** (`src/check_eia_lag.py`) revealed a **19.9-hour reporting lag**, meaning `ci_lag_24` is *not yet published* for 19 of the next 24 hours at live inference time.

To make live forecasting **100% deployable with zero unavailable inputs**, `src/predict_live.py` uses **`>=48h` grid lags** + live Open-Meteo weather forecasts:

| Model (`>=48h` Lags, Deployable Live) | Test MAE | Test RMSE | vs. Baseline |
|---|---:|---:|---|
| Baseline (`ci_lag_48`) | 9.32 | 13.19 | — |
| Ridge (`alpha=1.0`, scaled) | 7.69 | 10.45 | -17.5% MAE / -20.8% RMSE |
| HGB Δ (`depth=3`, RMSE loss) | 7.64 | 10.51 | -18.0% MAE / -20.3% RMSE |
| **HGB Δ (`p50` median / L1 loss)** | **7.46** | 10.87 | **-20.0% MAE** |
| **Ensemble (50/50 Ridge + HGB Δ)** | 7.52 | **10.31** | **-21.8% RMSE** |

- **Quantified latency cost:** EIA's ~20h lag costs **`+2.07 gCO₂/kWh` MAE** (`5.39 → 7.46`), giving a clear engineering justification for switching to a faster real-time utility feed (e.g., BPA telemetry) in production.
- **ML adds *more* value at longer lags:** improvement jumps from **-17.5% → -20.0% MAE** (**-18.8% → -21.8% RMSE**) because weather forecasts carry more signal when recent grid readings are stale.
- **Uncertainty calibration (48h lag):** 71.7% empirical coverage vs. 80.0% target (next fix: conformal prediction recalibration).

![Live 24h Forecast](reports/06_live_24h_forecast.png)

---

## Key Technical Insights
1. **Why BPAT is predictable yet interesting:** Over 2024–2025 (`17,544` hours), BPAT averaged **60.0 gCO₂/kWh** (`std = 19.8`) with a **5.1× swing** between peak May snowmelt (**23.0 gCO₂/kWh**, May 22, 2024 5 AM PT) and late-September dry low-hydro + dead-calm wind (**117.8 gCO₂/kWh**, Sept 24, 2025 5 AM PT).
   - Fuel mix: **Hydro 71.9%, Nuclear 10.9%, Wind 8.2%, Natural Gas 6.9%, Other 1.6%, Solar 0.4%, Solar+Battery 0.08%**.
2. **Real-world data cleaning:** Caught and clipped slight negative net generation (`WND` `-2 MWh`, `NUC` `-10 MWh`) caused by standby/auxiliary load when plants are idle or refueling. Verified via sensitivity check that `OTH` (1.57% share) has limited impact on overall variance.
3. **Domain feature discovery:** Permutation feature importance highlighted `gorge_surface_pressure` and `seattle_surface_pressure`, inspiring an explicit **Cascade pressure gradient** (`seattle_surface_pressure - gorge_surface_pressure`), 100m turbine-hub-height wind speed, wind speed cubed ($P \propto v^3$), and 24h weather-delta features.
4. **Overfitting & extrapolation diagnosis:** Comparing Train vs. Test MAE revealed `depth=6` trees memorized 2024 noise (`2.39` vs. `6.46`). Switching to shallower regularized trees **and** forecasting the **residual change** (`ΔCI = CI_t - CI_{t-24}`) eliminated flat-ceiling clipping on record peaks.

---

## Data Sources & Assumptions (Transparency)
- **Grid generation:** [EIA API v2](https://www.eia.gov/opendata/) Hourly Electric Grid Monitor (Form EIA-930), respondent `BPAT`, stored in UTC (`2024-01-01` → `2025-12-31`).
- **Weather:** [Open-Meteo Historical Forecast API](https://open-meteo.com/en/docs/historical-forecast-api) at Columbia River Gorge (`45.70, -120.75`) and Seattle (`47.61, -122.33`). *Caveat: Open-Meteo stitches short-range operational forecasts; true production evaluation would archive exact 24h-lead forecast snapshots.*
- **Emission factors:** IPCC AR5 median lifecycle $\text{gCO}_2\text{eq/kWh}$ approximations (`NG`: 490, `OTH`: 300*, `SNB`: 50*, `SUN`: 45, `WAT`: 24, `NUC`: 12, `WND`: 11). *`OTH` and `SNB` are explicit placeholders; sensitivity check (`OTH = 0 / 300 / 600`) shifts mean CI from `55.2` → `60.0` → `64.9` (`std` `19.4` → `20.2`).*
- **Average vs. marginal intensity:** This project models *average* carbon intensity; carbon-aware load shifting at scale typically also considers *marginal* emissions.

---

## Reproduce Locally
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

cp .env.example .env   # add your free EIA_API_KEY

python src/fetch_grid.py      # 1. Pull 2 yrs of BPAT hourly generation (EIA API)
python src/build_target.py    # 2. Clean, clip negatives, compute carbon intensity
python src/eda_plots.py       # 3. Fuel shares, sensitivity check, EDA plots
python src/fetch_weather.py   # 4. Pull Open-Meteo hourly weather (Gorge + Seattle)
python src/baselines.py       # 5. Leak-free persistence baselines (score to beat)
python src/features.py        # 6. Build leak-free feature matrix (27+ features)
python src/train.py           # 7. First Ridge vs. HGB comparison
python src/diagnose.py        # 8. Overfitting check, permutation importance, plot
python src/final_model.py     # 9. Residual HGB, quantile bands, ensemble, artifacts
python src/check_eia_lag.py   # 10. Audit real-time EIA-930 reporting latency
python src/predict_live.py    # 11. Deployable >=48h-lag model + LIVE 24h forecast
```

## Project Structure
- `src/` — Pipeline scripts (ingestion, target engineering, EDA, features, training, diagnostics)
- `reports/` — Saved PNG visualizations (`01` through `05`)
- `models/` — Saved `bpat_forecaster.joblib` artifact & `metrics.json`
- `data/` — Raw & processed Parquet files (gitignored; reproducible via `src/`)

## Potential Next Steps
- **Live 24h forecast endpoint + dashboard** (FastAPI + Streamlit/web UI pulling live Open-Meteo forecasts & latest EIA rows)
- **Multi-region comparison** (e.g., California `CISO` solar duck curve or Texas `ERCO` wind swings)
- **Expanding-window walk-forward CV** across multiple seasonal folds
- **Multi-horizon PyTorch sequence model** (1D-CNN / PatchTST) on UW Hyak across multiple balancing authorities
