"""Final modeling: residual-target forecasting, p10/p50/p90 uncertainty bands, and artifacts.

Run from the project root:
    python src/final_model.py
"""

import json
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, root_mean_squared_error
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

DATA_PATH = Path("data/processed/features.parquet")
MODELS_DIR = Path("models")
REPORTS_DIR = Path("reports")


def main() -> None:
    df = pd.read_parquet(DATA_PATH)
    train = df.loc[:"2025-06-30"]
    test = df.loc["2025-07-01":]

    X_train = train.drop(columns=["target"])
    y_train = train["target"]
    X_test = test.drop(columns=["target"])
    y_test = test["target"]

    # Residual target: predict HOW MUCH carbon intensity changes vs 24h ago!
    # Lets trees handle record highs/lows without hitting a flat ceiling.
    y_train_delta = y_train - X_train["ci_lag_24"]

    # 1. Baseline
    base_pred = X_test["ci_lag_24"]

    # 2. Ridge (level)
    ridge = make_pipeline(StandardScaler(), Ridge(alpha=1.0))
    ridge.fit(X_train, y_train)
    ridge_pred = ridge.predict(X_test)

    # 3. HGB on residual target (mean / RMSE-optimal)
    hgb_delta = HistGradientBoostingRegressor(
        max_iter=300,
        learning_rate=0.03,
        max_depth=3,
        min_samples_leaf=80,
        l2_regularization=10.0,
        random_state=42,
    )
    hgb_delta.fit(X_train, y_train_delta)
    hgb_delta_pred = X_test["ci_lag_24"] + hgb_delta.predict(X_test)

    # 4. Quantile HGB on residual target -> 80% prediction interval [p10, p90] + median p50
    quantile_models = {}
    q_preds = {}
    for q in (0.1, 0.5, 0.9):
        qm = HistGradientBoostingRegressor(
            loss="quantile",
            quantile=q,
            max_iter=300,
            learning_rate=0.03,
            max_depth=3,
            min_samples_leaf=80,
            l2_regularization=10.0,
            random_state=42,
        )
        qm.fit(X_train, y_train_delta)
        quantile_models[f"p{int(q * 100)}"] = qm
        q_preds[f"p{int(q * 100)}"] = X_test["ci_lag_24"] + qm.predict(X_test)

    # Enforce monotonicity (occasionally independent quantile models can cross)
    lower = np.minimum(q_preds["p10"], q_preds["p50"])
    upper = np.maximum(q_preds["p90"], q_preds["p50"])

    # Calibration check: for an 80% interval, ~80% of real values should fall inside!
    coverage = float(((y_test >= lower) & (y_test <= upper)).mean())
    avg_width = float((upper - lower).mean())

    # 5. Simple ensemble: 50/50 blend of Ridge + residual HGB
    blend_pred = 0.5 * ridge_pred + 0.5 * hgb_delta_pred

    # Print final scoreboard
    results = []
    print("=== Final Test Set Scoreboard (2025-07-01 -> 2025-12-31) ===")
    for name, preds in [
        ("Baseline (ci_lag_24)", base_pred),
        ("Ridge (alpha=1)", ridge_pred),
        ("HGB Delta (RMSE loss)", hgb_delta_pred),
        ("HGB Delta (p50 median)", q_preds["p50"]),
        ("Ensemble (50/50 Ridge+HGB)", blend_pred),
    ]:
        m = mean_absolute_error(y_test, preds)
        r = root_mean_squared_error(y_test, preds)
        print(f"  {name:28s} | MAE: {m:5.2f} | RMSE: {r:5.2f}")
        results.append({"model": name, "mae": round(float(m), 3), "rmse": round(float(r), 3)})

    print(
        f"\n80% Interval [p10, p90] -> Empirical coverage: {coverage * 100:.1f}% "
        f"(target: 80.0%) | Avg width: {avg_width:.1f} gCO2/kWh"
    )

    # 6. Carbon-aware scheduling demo on a sample day (Sept 24, 2025 PT)
    sample = pd.DataFrame(
        {"actual": y_test, "forecast": blend_pred, "p10": lower, "p90": upper},
        index=y_test.index,
    )
    sample.index = sample.index.tz_convert("America/Los_Angeles")
    day = sample.loc["2025-09-24"]
    best_fc_start = day["forecast"].rolling(3).mean().idxmin()
    best_act_start = day["actual"].rolling(3).mean().idxmin()
    print("\n=== Carbon-Aware Scheduling Demo (Sept 24, 2025 PT) ===")
    print(f"  Recommended cleanest 3h window (ending): {best_fc_start.strftime('%H:%M PT')}")
    print(f"  Actual cleanest 3h window      (ending): {best_act_start.strftime('%H:%M PT')}")
    print(
        f"  Avg CI in recommended window: {day['actual'].rolling(3).mean().loc[best_fc_start]:.1f} "
        f"vs daily avg {day['actual'].mean():.1f} gCO2/kWh"
    )

    # 7. Save model artifacts + metrics
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(
        {
            "ridge": ridge,
            "hgb_delta": hgb_delta,
            "quantile_models": quantile_models,
            "feature_cols": X_train.columns.tolist(),
        },
        MODELS_DIR / "bpat_forecaster.joblib",
    )
    (MODELS_DIR / "metrics.json").write_text(
        json.dumps(
            {
                "test_start": "2025-07-01",
                "results": results,
                "interval_coverage_80": round(coverage, 4),
                "interval_avg_width": round(avg_width, 2),
            },
            indent=2,
        )
    )

    # 8. Plot uncertainty bands on Sept 18-27, 2025 PT
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    zoom = sample.loc["2025-09-18":"2025-09-27"]
    fig, ax = plt.subplots(figsize=(11, 4.5))
    ax.fill_between(
        zoom.index,
        zoom["p10"],
        zoom["p90"],
        alpha=0.25,
        color="tab:blue",
        label="80% prediction interval [p10, p90]",
    )
    ax.plot(zoom.index, zoom["actual"], linewidth=2.0, color="black", label="Actual")
    ax.plot(
        zoom.index,
        zoom["forecast"],
        linewidth=1.6,
        color="tab:blue",
        label="Forecast (Ridge + HGB Δ blend)",
    )
    ax.set_title("BPAT 24h-Ahead Forecast with 80% Uncertainty Band (Sept 18–27, 2025 PT)")
    ax.set_ylabel("gCO₂eq / kWh")
    ax.set_xlabel("")
    ax.legend()
    ax.grid(alpha=0.3)
    fig.autofmt_xdate()
    fig.tight_layout()
    fig.savefig(REPORTS_DIR / "05_uncertainty_bands.png", dpi=150)
    plt.close(fig)

    print(f"\nSaved model artifact to {MODELS_DIR / 'bpat_forecaster.joblib'}")
    print(f"Saved metrics to {MODELS_DIR / 'metrics.json'}")
    print(f"Saved plot to {REPORTS_DIR / '05_uncertainty_bands.png'}")


if __name__ == "__main__":
    main()
