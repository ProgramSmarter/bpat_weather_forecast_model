"""Diagnose overfitting, feature importance, and plot predictions vs actuals.

Run from the project root:
    python src/diagnose.py
"""

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.inspection import permutation_importance
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, root_mean_squared_error
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

DATA_PATH = Path("data/processed/features.parquet")
REPORTS_DIR = Path("reports")


def evaluate(name: str, model, X_train, y_train, X_test, y_test):
    """Fit model and print BOTH train and test error to check for overfitting."""
    model.fit(X_train, y_train)
    tr_pred = model.predict(X_train)
    te_pred = model.predict(X_test)
    print(
        f"{name:28s} | "
        f"Train MAE: {mean_absolute_error(y_train, tr_pred):5.2f} | "
        f"Test MAE: {mean_absolute_error(y_test, te_pred):5.2f} | "
        f"Test RMSE: {root_mean_squared_error(y_test, te_pred):5.2f}"
    )
    return te_pred


def main() -> None:
    df = pd.read_parquet(DATA_PATH)
    train = df.loc[:"2025-06-30"]
    test = df.loc["2025-07-01":]

    X_train = train.drop(columns=["target"])
    y_train = train["target"]
    X_test = test.drop(columns=["target"])
    y_test = test["target"]

    print("=== 1. Overfitting check: Train MAE vs Test MAE ===")
    base_mae = mean_absolute_error(y_test, X_test["ci_lag_24"])
    base_rmse = root_mean_squared_error(y_test, X_test["ci_lag_24"])
    print(
        f"{'Baseline (ci_lag_24)':28s} | Train MAE:   n/a | "
        f"Test MAE: {base_mae:5.2f} | Test RMSE: {base_rmse:5.2f}"
    )

    ridge = make_pipeline(StandardScaler(), Ridge(alpha=1.0))
    ridge_pred = evaluate("Ridge (alpha=1)", ridge, X_train, y_train, X_test, y_test)

    hgb_orig = HistGradientBoostingRegressor(
        max_iter=300, learning_rate=0.05, max_depth=6, random_state=42
    )
    evaluate("HGB original (depth=6)", hgb_orig, X_train, y_train, X_test, y_test)

    # More regularized, shallower trees -> less memorizing training noise!
    hgb_reg = HistGradientBoostingRegressor(
        max_iter=300,
        learning_rate=0.03,
        max_depth=3,
        min_samples_leaf=80,
        l2_regularization=10.0,
        random_state=42,
    )
    hgb_reg_pred = evaluate(
        "HGB regularized (depth=3)", hgb_reg, X_train, y_train, X_test, y_test
    )

    # Drop raw integer calendar columns (keep smooth sin/cos!)
    drop_cols = ["hour", "dayofweek", "dayofyear"]
    X_tr_noc = X_train.drop(columns=drop_cols)
    X_te_noc = X_test.drop(columns=drop_cols)
    hgb_noc = HistGradientBoostingRegressor(
        max_iter=300,
        learning_rate=0.03,
        max_depth=3,
        min_samples_leaf=80,
        l2_regularization=10.0,
        random_state=42,
    )
    evaluate(
        "HGB reg + no raw dates", hgb_noc, X_tr_noc, y_train, X_te_noc, y_test
    )

    # 2. Permutation importance on the best Ridge model (test set!)
    # Measures: "how much worse does Test MAE get if we shuffle this one column?"
    print("\n=== 2. Top 10 most important features (Ridge, Test MAE drop) ===")
    perm = permutation_importance(
        ridge,
        X_test,
        y_test,
        scoring="neg_mean_absolute_error",
        n_repeats=5,
        random_state=42,
    )
    imp = pd.Series(perm.importances_mean, index=X_test.columns).sort_values(
        ascending=False
    )
    for feat_name, score in imp.head(10).items():
        print(f"  {feat_name:28s}: +{score:5.2f} MAE when shuffled")

    # 3. Also show top 10 features for HGB regularized
    print("\n=== 3. Top 10 most important features (HGB reg, Test MAE drop) ===")
    perm_h = permutation_importance(
        hgb_reg,
        X_test,
        y_test,
        scoring="neg_mean_absolute_error",
        n_repeats=5,
        random_state=42,
    )
    imp_h = pd.Series(perm_h.importances_mean, index=X_test.columns).sort_values(
        ascending=False
    )
    for feat_name, score in imp_h.head(10).items():
        print(f"  {feat_name:28s}: +{score:5.2f} MAE when shuffled")

    # 4. Plot 10-day zoom: actual vs baseline vs Ridge vs HGB reg
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    plot_df = pd.DataFrame(
        {
            "Actual": y_test,
            "Baseline (24h lag)": X_test["ci_lag_24"],
            "Ridge": ridge_pred,
            "HGB (regularized)": hgb_reg_pred,
        },
        index=y_test.index,
    )
    plot_df.index = plot_df.index.tz_convert("America/Los_Angeles")
    zoom = plot_df.loc["2025-09-18":"2025-09-27"]

    fig, ax = plt.subplots(figsize=(11, 4.5))
    zoom["Actual"].plot(ax=ax, linewidth=2.2, color="black")
    zoom["Baseline (24h lag)"].plot(ax=ax, linewidth=1.2, linestyle="--", alpha=0.7)
    zoom["Ridge"].plot(ax=ax, linewidth=1.6, alpha=0.9)
    zoom["HGB (regularized)"].plot(ax=ax, linewidth=1.6, alpha=0.9)
    ax.set_title("BPAT 24h-Ahead Forecast vs Actual (Sept 18–27, 2025 — Pacific Time)")
    ax.set_ylabel("gCO₂eq / kWh")
    ax.set_xlabel("")
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(REPORTS_DIR / "04_model_vs_actual.png", dpi=150)
    plt.close(fig)

    print(f"\nSaved forecast plot to {REPORTS_DIR / '04_model_vs_actual.png'}")


if __name__ == "__main__":
    main()
