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
OUT_DIR = ROOT / "outputs" / "phase8_future_npp_model"
CHECK_DIR = ROOT / "outputs" / "checks"

RANDOM_SEED = 20260428
TARGET = "npp_kgC_m2_yr"

import os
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

REMOTE_SENSING_PREFIXES = ("ndvi_", "evi_")
FUTURE_COMPATIBLE_PREFIXES = (
    "precip_",
    "t2m_",
    "ssrd_",
    "monthly_",
    "soc_",
    "bdod_",
    "phh2o_",
    "sand_",
    "silt_",
    "clay_",
    "ocs_",
    "scs_",
)
FUTURE_COMPATIBLE_EXACT = {"grass_fraction"}


def feature_columns(df: pd.DataFrame) -> list[str]:
    numeric = df.select_dtypes(include=[np.number]).columns
    features = []
    for col in numeric:
        if col in DROP_COLUMNS:
            continue
        if col.startswith(REMOTE_SENSING_PREFIXES):
            continue
        if col in FUTURE_COMPATIBLE_EXACT or col.startswith(FUTURE_COMPATIBLE_PREFIXES):
            features.append(col)
    return features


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
        n_estimators=120,
        max_features=0.7,
        min_samples_leaf=10,
        random_state=RANDOM_SEED,
        n_jobs=-1,
        oob_score=True,
        bootstrap=True,
    )


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    src = READ_ROOT / "data_processed" / "model_inputs" / "phase4_npp_model_sample_2001_2024_with_spatial_cv.csv"
    df = pd.read_csv(src)
    features = feature_columns(df)
    x = df[features]
    y = df[TARGET]

    rows = []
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
        importances.append(pd.DataFrame({"feature": features, "importance": model.feature_importances_, "fold": int(fold)}))

    full_model = make_model()
    full_model.fit(x, y)

    metric_df = pd.DataFrame(rows)
    imp_df = pd.concat(importances, ignore_index=True)
    imp_summary = (
        imp_df.groupby("feature", as_index=False)
        .agg(importance_mean=("importance", "mean"), importance_sd=("importance", "std"))
        .sort_values("importance_mean", ascending=False)
    )

    metrics_path = OUT_DIR / "phase8_future_compatible_npp_rf_metrics.csv"
    imp_path = OUT_DIR / "phase8_future_compatible_npp_rf_feature_importance.csv"
    metrics_path.write_text(metric_df.to_csv(index=False), encoding="utf-8")
    imp_path.write_text(imp_summary.to_csv(index=False), encoding="utf-8")

    config = {
        "model": "RandomForestRegressor",
        "target": TARGET,
        "features": features,
        "excluded_features": [
            "ndvi_* and evi_* are excluded because future NDVI/EVI projections are not available.",
            "swvl1_* is excluded because the current CMIP6 future core set does not include soil moisture.",
        ],
        "random_seed": RANDOM_SEED,
        "n_estimators": 120,
        "max_features": 0.7,
        "min_samples_leaf": 10,
        "main_validation": "100 km spatial block 5-fold CV",
        "guardrail": "This is a future-compatible H1 productivity emulator, not a NetC result.",
    }
    config_path = OUT_DIR / "phase8_future_compatible_npp_rf_config.json"
    config_path.write_text(json.dumps(config, indent=2), encoding="utf-8")

    cv = metric_df[metric_df["validation"] == "spatial_cv_100km"]
    lines = [
        "# Phase 8.2 future-compatible NPP RF",
        "",
        "## Status",
        "",
        "This model deliberately excludes historical NDVI/EVI because future NDVI/EVI projections are not yet available. It also excludes ERA5-Land soil moisture because the current CMIP6 future core set does not include a matching future soil-moisture variable. It uses only covariates that can be carried into SSP space now: CMIP6 climate metrics, grass fraction, and static soil properties.",
        "",
        "## Spatial CV metrics",
        "",
        f"- Mean R2: {cv['r2'].mean():.3f}",
        f"- Mean RMSE: {cv['rmse'].mean():.4f} kgC m-2 yr-1",
        f"- Mean MAE: {cv['mae'].mean():.4f} kgC m-2 yr-1",
        f"- Mean train OOB R2: {cv['oob_r2_train'].mean():.3f}",
        "",
        "## Top features",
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
            "This opens the future NPP path, but it is weaker than the Phase 4 historical RF because it removes observed vegetation indices. Future NPP/Delta Cgrass still needs gridded future covariates and uncertainty propagation before it can replace the Phase 8.5 screening proxy.",
        ]
    )
    report_path = CHECK_DIR / "phase8_future_compatible_npp_rf_report.md"
    report_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    print(metrics_path)
    print(imp_path)
    print(report_path)


if __name__ == "__main__":
    main()
