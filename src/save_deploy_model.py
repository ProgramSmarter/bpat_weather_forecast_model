"""Train the deployable >=48h-lag model once on all 2024-2025 history and save it.

Why save it instead of retraining in app.py?
    Loading a ~1 MB joblib file takes milliseconds, so the live website stays
    fast instead of making every visitor wait to retrain models!

Run from the project root:
    python -m src.save_deploy_model
"""

from pathlib import Path

import joblib
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor

from src.predict_live import GRID_HIST_PATH, WEATHER_HIST_PATH, build_features_48h

OUTPUT_PATH = Path("models/bpat_48h_forecaster.joblib")


def main() -> None:
    hist_grid = pd.read_parquet(GRID_HIST_PATH)
    hist_weather = pd.read_parquet(WEATHER_HIST_PATH)
    hist_feat = build_features_48h(hist_grid, hist_weather).dropna()

    X_all = hist_feat.drop(columns=["target"])
    y_all = hist_feat["target"]
    y_all_delta = y_all - X_all["ci_lag_48"]

    hgb_params = dict(
        max_iter=300,
        learning_rate=0.03,
        max_depth=3,
        min_samples_leaf=80,
        l2_regularization=10.0,
        random_state=42,
    )

    quantile_models = {
        q: HistGradientBoostingRegressor(loss="quantile", quantile=q, **hgb_params).fit(
            X_all, y_all_delta
        )
        for q in (0.1, 0.5, 0.9)
    }

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(
        {
            "quantile_models": quantile_models,
            "feature_cols": X_all.columns.tolist(),
            "trained_through": str(hist_feat.index.max()),
        },
        OUTPUT_PATH,
    )
    print(f"Saved deployable >=48h-lag model to {OUTPUT_PATH} ({len(X_all):,} training rows)")


if __name__ == "__main__":
    main()
