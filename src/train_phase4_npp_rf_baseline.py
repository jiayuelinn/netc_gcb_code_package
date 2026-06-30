from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


ROOT = Path(__file__).resolve().parents[1]
ASCII_ROOT = Path(os.environ.get("NETC_ASCII_ROOT", ROOT))
READ_ROOT = ASCII_ROOT if ASCII_ROOT.exists() else ROOT
OUT_DIR = ROOT / "outputs" / "phase4_npp_model"
CHECK_DIR = ROOT / "outputs" / "checks"

import os
RANDOM_SEED = 20260428
TARGET = "npp_kgC_m2_yr"
DROP_COLUMNS = {
    "sample_id",
    "year",
    "row",
    "col",
    "x_epsg6933_m",
    "y_epsg6933_m",
    "lon",
    "lat",
    TARGET,
    "spatial_block_x_100km",
    "spatial_block_y_100km",
    "spatial_block_id_100km",
    "spatial_cv_fold_100km",
    "spatial_holdout_role",
    "random_baseline_split",
}


def feature_columns(df: pd.DataFrame) -> list[str]:
    numeric = df.select_dtypes(include=[np.number]).columns
    return [col for col in numeric if col not in DROP_COLUMNS]


def rmse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(np.sqrt(mean_squared_error(y_true, y_pred)))


def metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    return {
        "n": int(len(y_true)),
        "r2": float(r2_score(y_true, y_pred)),
        "rmse": rmse(y_true, y_pred),
        "mae": float(mean_absolute_error(y_true, y_pred)),
        "bias": float(np.mean(y_pred - y_true)),
    }


def make_model() -> RandomForestRegressor:
    return RandomForestRegressor(
        n_estimators=160,
        max_features=0.7,
        min_samples_leaf=8,
        random_state=RANDOM_SEED,
        n_jobs=-1,
        oob_score=True,
        bootstrap=True,
    )


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    CHECK_DIR.mkdir(parents=True, exist_ok=True)
    src = READ_ROOT / "data_processed" / "model_inputs" / "phase4_npp_model_sample_2001_2024_with_spatial_cv.csv"
    df = pd.read_csv(src)
    features = feature_columns(df)
    x = df[features]
    y = df[TARGET]

    rows = []
    predictions = []
    importances = []
    for fold in sorted(df["spatial_cv_fold_100km"].unique()):
        train_mask = df["spatial_cv_fold_100km"] != fold
        test_mask = df["spatial_cv_fold_100km"] == fold
        model = make_model()
        model.fit(x.loc[train_mask], y.loc[train_mask])
        pred = model.predict(x.loc[test_mask])
        row = metrics(y.loc[test_mask].to_numpy(), pred)
        row.update({"validation": "spatial_cv_100km", "fold": int(fold), "oob_r2_train": float(model.oob_score_)})
        rows.append(row)
        predictions.append(
            pd.DataFrame(
                {
                    "sample_id": df.loc[test_mask, "sample_id"].to_numpy(),
                    "year": df.loc[test_mask, "year"].to_numpy(),
                    "spatial_cv_fold_100km": int(fold),
                    "observed_npp_kgC_m2_yr": y.loc[test_mask].to_numpy(),
                    "predicted_npp_kgC_m2_yr": pred,
                    "residual_pred_minus_obs": pred - y.loc[test_mask].to_numpy(),
                }
            )
        )
        importances.append(
            pd.DataFrame(
                {
                    "feature": features,
                    "importance": model.feature_importances_,
                    "fold": int(fold),
                }
            )
        )

    holdout_train = df["spatial_holdout_role"] == "train"
    holdout_test = df["spatial_holdout_role"] == "test"
    holdout_model = make_model()
    holdout_model.fit(x.loc[holdout_train], y.loc[holdout_train])
    holdout_pred = holdout_model.predict(x.loc[holdout_test])
    holdout_row = metrics(y.loc[holdout_test].to_numpy(), holdout_pred)
    holdout_row.update({"validation": "default_spatial_holdout_fold0", "fold": 0, "oob_r2_train": float(holdout_model.oob_score_)})
    rows.append(holdout_row)

    random_train = df["random_baseline_split"] == "train"
    random_test = df["random_baseline_split"] == "test"
    random_model = make_model()
    random_model.fit(x.loc[random_train], y.loc[random_train])
    random_pred = random_model.predict(x.loc[random_test])
    random_row = metrics(y.loc[random_test].to_numpy(), random_pred)
    random_row.update({"validation": "random_baseline_not_main", "fold": -1, "oob_r2_train": float(random_model.oob_score_)})
    rows.append(random_row)

    metric_df = pd.DataFrame(rows)
    pred_df = pd.concat(predictions, ignore_index=True)
    imp_df = pd.concat(importances, ignore_index=True)
    imp_summary = imp_df.groupby("feature", as_index=False).agg(
        importance_mean=("importance", "mean"),
        importance_sd=("importance", "std"),
    ).sort_values("importance_mean", ascending=False)

    metric_df.to_csv(OUT_DIR / "phase4_npp_rf_baseline_metrics.csv", index=False, encoding="utf-8-sig")
    pred_df.to_csv(OUT_DIR / "phase4_npp_rf_spatial_cv_predictions.csv", index=False, encoding="utf-8-sig")
    imp_summary.to_csv(OUT_DIR / "phase4_npp_rf_feature_importance.csv", index=False, encoding="utf-8-sig")
    imp_df.to_csv(OUT_DIR / "phase4_npp_rf_feature_importance_by_fold.csv", index=False, encoding="utf-8-sig")

    config = {
        "model": "RandomForestRegressor",
        "target": TARGET,
        "features": features,
        "random_seed": RANDOM_SEED,
        "n_estimators": 160,
        "max_features": 0.7,
        "min_samples_leaf": 8,
        "main_validation": "100 km spatial block 5-fold CV",
        "guardrail": "This validates the NPP carbon-gain model only, not NetC.",
    }
    (OUT_DIR / "phase4_npp_rf_baseline_config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")

    cv = metric_df[metric_df["validation"] == "spatial_cv_100km"]
    lines = [
        "# Phase 4 NPP RF baseline",
        "",
        "This trains the first Random Forest productivity model on the Phase 4 NPP sample table. The main validation uses 100 km spatial-block cross-validation; the random split is reported only to show how optimistic non-spatial validation can be.",
        "",
        "## Main Spatial CV Metrics",
        "",
        f"- Mean R2: {cv['r2'].mean():.3f}",
        f"- Mean RMSE: {cv['rmse'].mean():.4f} kgC m-2 yr-1",
        f"- Mean MAE: {cv['mae'].mean():.4f} kgC m-2 yr-1",
        f"- Mean train OOB R2: {cv['oob_r2_train'].mean():.3f}",
        "",
        "## Top Features",
        "",
        "| feature | mean importance |",
        "|---|---:|",
    ]
    for _, row in imp_summary.head(12).iterrows():
        lines.append(f"| {row['feature']} | {row['importance_mean']:.4f} |")
    lines.extend(
        [
            "",
            "## Guardrail",
            "",
            "A good NPP model strengthens H1 but still cannot prove net climate benefit. The next carbon-balance steps must convert NPP to carbon gain, then compare it against grazing soil carbon losses and livestock emissions.",
        ]
    )
    (OUT_DIR / "phase4_npp_rf_baseline_summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(OUT_DIR / "phase4_npp_rf_baseline_metrics.csv")
    print(OUT_DIR / "phase4_npp_rf_baseline_summary.md")


if __name__ == "__main__":
    main()
