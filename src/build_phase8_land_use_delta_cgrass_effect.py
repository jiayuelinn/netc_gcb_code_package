from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
import rasterio
from sklearn.ensemble import RandomForestRegressor


ROOT = Path(__file__).resolve().parents[1]
ASCII_ROOT = Path(os.environ.get("NETC_ASCII_ROOT", ROOT))
READ_ROOT = ASCII_ROOT if ASCII_ROOT.exists() else ROOT

CHECK_DIR = ROOT / "outputs" / "checks"
OUT_DIR = ROOT / "data_processed" / "future_grass_carbon" / "land_use_counterfactual"

import os
SAMPLE = READ_ROOT / "data_processed" / "model_inputs" / "phase4_npp_model_sample_2001_2024_with_spatial_cv.csv"
MODEL_CONFIG = ROOT / "outputs" / "phase8_future_npp_model" / "phase8_future_compatible_npp_rf_config.json"
CLIMATE = CHECK_DIR / "phase8_cmip6_future_climate_snapshot_ensemble_summary.csv"
ACTUAL_SUMMARY = CHECK_DIR / "phase8_future_npp_fbnpp_delta_cgrass_proxy_summary.csv"
LULC_SUMMARY = CHECK_DIR / "phase8_future_lulc_grass_urban_area_summary.csv"

BASELINE_STOCK = (
    ROOT
    / "data_processed"
    / "grass_carbon"
    / "full_raster_delta_cgrass_proxy"
    / "delta_cgrass_dynamic_fbnpp_proxy_baseline_2001_2003_kgC_m2.tif"
)

FUTURE_GRASS = (
    ROOT
    / "data_interim"
    / "future_lulc"
    / "global_1km_lulc_ssp_rcp_2020_2100_epsg6933"
    / "future_lulc_grassland_binary_{ssp}_{year}_epsg6933_1km.tif"
)
FIXED_2020_GRASS = (
    ROOT
    / "data_interim"
    / "future_lulc"
    / "global_1km_lulc_ssp_rcp_2020_2100_epsg6933"
    / "future_lulc_grassland_binary_history2020_2020_epsg6933_1km.tif"
)

SOIL_BASE = ROOT / "data_processed" / "soil" / "soilgrids_depth_aggregates_1km_epsg6933"
SOIL_PATHS = {
    "soc_0_30cm_mean": SOIL_BASE / "soc" / "soc_0_30cm_mean_epsg6933_1km.tif",
    "bdod_0_30cm_mean": SOIL_BASE / "bdod" / "bdod_0_30cm_mean_epsg6933_1km.tif",
    "phh2o_0_30cm_mean": SOIL_BASE / "phh2o" / "phh2o_0_30cm_mean_epsg6933_1km.tif",
    "sand_0_30cm_mean": SOIL_BASE / "sand" / "sand_0_30cm_mean_epsg6933_1km.tif",
    "silt_0_30cm_mean": SOIL_BASE / "silt" / "silt_0_30cm_mean_epsg6933_1km.tif",
    "clay_0_30cm_mean": SOIL_BASE / "clay" / "clay_0_30cm_mean_epsg6933_1km.tif",
    "ocs_direct_0_30cm_mean": SOIL_BASE / "ocs_direct" / "ocs_direct_0_30cm_mean_epsg6933_1km.tif",
    "scs_derived_0_30cm_mean": SOIL_BASE
    / "scs_derived"
    / "scs_soc_bdod_derived_0_30cm_mean_epsg6933_1km.tif",
    "scs_derived_0_100cm_mean": SOIL_BASE
    / "scs_derived"
    / "scs_soc_bdod_derived_0_100cm_mean_epsg6933_1km.tif",
}

RANDOM_SEED = 20260428
TARGET = "npp_kgC_m2_yr"
NODATA = -9999.0
KGC_M2_TO_MTC_PER_1KM2 = 0.001


def extract_number(text: str, key: str, start: int = 0) -> float:
    match = re.search(rf"^\s*{re.escape(key)}:\s*([-+]?\d*\.?\d+)", text[start:], flags=re.MULTILINE)
    if not match:
        raise KeyError(f"Cannot parse numeric key {key!r}")
    return float(match.group(1))


def extract_nested_number(text: str, section: str, key: str) -> float:
    start = text.index(section)
    return extract_number(text, key, start=start)


def load_fbnpp_config() -> dict[str, float]:
    text = (ROOT / "config_fbnpp.yml").read_text(encoding="utf-8")
    return {
        "precip_min": extract_nested_number(text, "precipitation_range_mm_growing_season", "min"),
        "precip_max": extract_nested_number(text, "precipitation_range_mm_growing_season", "max"),
        "intercept": extract_nested_number(text, "working_prior_not_final", "intercept"),
        "slope_per_mm": extract_nested_number(text, "working_prior_not_final", "slope_per_mm"),
        "lower_bound": extract_nested_number(text, "uncertainty", "lower_bound"),
        "upper_bound": extract_nested_number(text, "uncertainty", "upper_bound"),
    }


def load_turnover_modes() -> dict[str, float]:
    text = (ROOT / "config_grass_carbon.yml").read_text(encoding="utf-8")
    return {
        "aboveground_residence_time_year": extract_nested_number(
            text, "aboveground_residence_time_year", "mode"
        ),
        "belowground_residence_time_year": extract_nested_number(
            text, "belowground_residence_time_year", "mode"
        ),
    }


def read_float(path: Path) -> tuple[np.ndarray, dict]:
    with rasterio.open(path) as src:
        arr = src.read(1).astype("float32")
        profile = src.profile.copy()
        nodata = src.nodata
    if nodata is not None:
        arr[arr == nodata] = np.nan
    arr[~np.isfinite(arr)] = np.nan
    return arr, profile


def write_float(path: Path, arr: np.ndarray, profile: dict) -> None:
    out_profile = profile.copy()
    out_profile.update(dtype="float32", nodata=NODATA, compress="lzw", predictor=2, count=1)
    path.parent.mkdir(parents=True, exist_ok=True)
    with rasterio.open(path, "w", **out_profile) as dst:
        dst.write(np.where(np.isfinite(arr), arr, NODATA).astype("float32"), 1)


def dynamic_fbnpp_scalar(precip_mm_gs: float, cfg: dict[str, float]) -> float:
    clipped = min(max(float(precip_mm_gs), cfg["precip_min"]), cfg["precip_max"])
    raw = cfg["intercept"] + cfg["slope_per_mm"] * clipped
    return min(max(raw, cfg["lower_bound"]), cfg["upper_bound"])


def stock_proxy(npp: np.ndarray, fbnpp: float, turnover_modes: dict[str, float]) -> np.ndarray:
    above_rt = turnover_modes["aboveground_residence_time_year"]
    below_rt = turnover_modes["belowground_residence_time_year"]
    return (npp * (1.0 - fbnpp) * above_rt + npp * fbnpp * below_rt).astype("float32")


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


def train_model(features: list[str]) -> RandomForestRegressor:
    df = pd.read_csv(SAMPLE)
    model = make_model()
    model.fit(df[features], df[TARGET])
    return model


def climate_row_values(row: pd.Series, features: list[str]) -> dict[str, float]:
    values: dict[str, float] = {}
    for feature in features:
        col = f"{feature}_mean"
        if col in row:
            values[feature] = float(row[col])
    return values


def predict_delta_for_mask(
    model: RandomForestRegressor,
    features: list[str],
    climate_values: dict[str, float],
    grass_mask: np.ndarray,
    soil: dict[str, np.ndarray],
    baseline_stock: np.ndarray,
    fbnpp: float,
    turnover_modes: dict[str, float],
) -> np.ndarray:
    valid = np.isfinite(grass_mask) & (grass_mask > 0)
    for arr in soil.values():
        valid &= np.isfinite(arr)
    valid &= np.isfinite(baseline_stock)

    missing = [
        feature
        for feature in features
        if feature not in climate_values and feature not in soil and feature != "grass_fraction"
    ]
    if missing:
        raise KeyError(f"Missing future covariates: {missing}")

    npp = np.full(grass_mask.shape, np.nan, dtype="float32")
    for r0 in range(0, grass_mask.shape[0], 256):
        r1 = min(r0 + 256, grass_mask.shape[0])
        block_valid = valid[r0:r1, :]
        if not block_valid.any():
            continue
        block: dict[str, np.ndarray] = {}
        for feature in features:
            if feature == "grass_fraction":
                block[feature] = grass_mask[r0:r1, :][block_valid]
            elif feature in soil:
                block[feature] = soil[feature][r0:r1, :][block_valid]
            else:
                block[feature] = np.full(int(block_valid.sum()), climate_values[feature], dtype="float32")
        pred = model.predict(pd.DataFrame(block, columns=features)).astype("float32")
        pred = np.clip(pred, 0.0, None)
        npp_block = npp[r0:r1, :]
        npp_block[block_valid] = pred
        npp[r0:r1, :] = npp_block

    stock = stock_proxy(npp, fbnpp, turnover_modes)
    delta = stock - baseline_stock
    delta[~valid] = np.nan
    return delta.astype("float32")


def summarize_delta(delta: np.ndarray) -> dict[str, float]:
    valid = np.isfinite(delta)
    positive = valid & (delta > 0)
    return {
        "grass_valid_area_km2": float(valid.sum()),
        "delta_cgrass_total_MtC": float(np.nansum(delta) * KGC_M2_TO_MTC_PER_1KM2),
        "positive_delta_cgrass_total_MtC": float(np.nansum(delta[positive]) * KGC_M2_TO_MTC_PER_1KM2),
        "positive_delta_area_km2": float(positive.sum()),
    }


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    config = json.loads(MODEL_CONFIG.read_text(encoding="utf-8"))
    features = list(config["features"])
    model = train_model(features)

    fbnpp_cfg = load_fbnpp_config()
    turnover_modes = load_turnover_modes()
    climate = pd.read_csv(CLIMATE)
    actual = pd.read_csv(ACTUAL_SUMMARY)
    lulc = pd.read_csv(LULC_SUMMARY)

    soil = {name: read_float(path)[0] for name, path in SOIL_PATHS.items()}
    baseline_stock, _ = read_float(BASELINE_STOCK)
    fixed_2020_grass, profile = read_float(FIXED_2020_GRASS)

    rows = []
    for _, clim in climate.iterrows():
        ssp = str(clim["target_ssp"])
        year = int(clim["year"])
        future_grass, _ = read_float(Path(str(FUTURE_GRASS).format(ssp=ssp, year=year)))
        climate_values = climate_row_values(clim, features)
        fbnpp = dynamic_fbnpp_scalar(float(clim["precip_mm_growing_season_mean"]), fbnpp_cfg)

        fixed_delta = predict_delta_for_mask(
            model=model,
            features=features,
            climate_values=climate_values,
            grass_mask=fixed_2020_grass,
            soil=soil,
            baseline_stock=baseline_stock,
            fbnpp=fbnpp,
            turnover_modes=turnover_modes,
        )
        fixed_delta_path = OUT_DIR / f"future_delta_cgrass_fixed2020_grass_mask_{ssp}_{year}_kgC_m2.tif"
        write_float(fixed_delta_path, fixed_delta, profile)
        fixed = summarize_delta(fixed_delta)

        actual_row = actual[(actual["target_ssp"] == ssp) & (actual["year"] == year)].iloc[0]
        lulc_row = lulc[(lulc["target_ssp"] == ssp) & (lulc["year"] == year)].iloc[0]
        actual_delta, _ = read_float(ROOT / str(actual_row["delta_cgrass_raster"]))
        actual_check = summarize_delta(actual_delta)

        future_binary = np.isfinite(future_grass) & (future_grass > 0)
        fixed_binary = np.isfinite(fixed_2020_grass) & (fixed_2020_grass > 0)
        gained = future_binary & ~fixed_binary
        lost = fixed_binary & ~future_binary
        stable = future_binary & fixed_binary

        actual_total = actual_check["delta_cgrass_total_MtC"]
        actual_positive = actual_check["positive_delta_cgrass_total_MtC"]
        fixed_total = fixed["delta_cgrass_total_MtC"]
        fixed_positive = fixed["positive_delta_cgrass_total_MtC"]
        rows.append(
            {
                "target_ssp": ssp,
                "year": year,
                "future_lulc_grass_area_km2": float(future_binary.sum()),
                "fixed_2020_lulc_grass_area_km2": float(fixed_binary.sum()),
                "future_minus_fixed_lulc_grass_area_km2": float(future_binary.sum() - fixed_binary.sum()),
                "actual_future_valid_delta_area_km2": actual_check["grass_valid_area_km2"],
                "fixed_2020_valid_delta_area_km2": fixed["grass_valid_area_km2"],
                "grass_gain_from_2020_km2": float(gained.sum()),
                "grass_loss_from_2020_km2": float(lost.sum()),
                "stable_grass_from_2020_km2": float(stable.sum()),
                "actual_future_mask_delta_total_MtC": actual_total,
                "fixed_2020_mask_delta_total_MtC": fixed_total,
                "land_use_mask_effect_delta_total_MtC": actual_total - fixed_total,
                "actual_future_mask_positive_delta_MtC": actual_positive,
                "fixed_2020_mask_positive_delta_MtC": fixed_positive,
                "land_use_mask_effect_positive_delta_MtC": actual_positive - fixed_positive,
                "land_use_effect_positive_delta_pct_of_fixed": (
                    (actual_positive - fixed_positive) / fixed_positive * 100.0 if fixed_positive else np.nan
                ),
                "fixed_2020_positive_delta_area_km2": fixed["positive_delta_area_km2"],
                "actual_future_positive_delta_area_km2": actual_check["positive_delta_area_km2"],
                "dynamic_fbnpp_working_prior": fbnpp,
                "fixed_delta_raster": str(fixed_delta_path.relative_to(ROOT)),
                "interpretation_scope": "mask_counterfactual_with_cmip_compatible_npp_proxy_not_bias_corrected",
            }
        )

    summary = pd.DataFrame(rows).sort_values(["target_ssp", "year"])
    summary_path = CHECK_DIR / "phase8_land_use_delta_cgrass_effect_summary.csv"
    summary.to_csv(summary_path, index=False, encoding="utf-8-sig")

    strongest_loss = summary.sort_values("land_use_mask_effect_positive_delta_MtC").iloc[0]
    least_negative = summary.sort_values("land_use_mask_effect_positive_delta_MtC", ascending=False).iloc[0]
    report_lines = [
        "# Phase 8.3 land-use effect on future Delta Cgrass",
        "",
        "## What this script compares",
        "",
        "The actual Phase 8.2 future H1 proxy uses the SSP-specific future grassland mask. This counterfactual reruns the same CMIP-compatible NPP emulator and dynamic fBNPP conversion under a fixed 2020 LULC grassland mask.",
        "",
        "The difference is interpreted as a first-order land-use mask effect on future Delta Cgrass. It does not yet include full CMIP6 historical bias correction or Monte Carlo uncertainty propagation.",
        "",
        "## Outputs",
        "",
        f"- Summary: `{summary_path.relative_to(ROOT)}`",
        f"- Fixed-2020 mask Delta Cgrass rasters: `{OUT_DIR.relative_to(ROOT)}`",
        "",
        "## Quick read",
        "",
        (
            f"- Largest negative positive-sink effect: {strongest_loss.target_ssp} {int(strongest_loss.year)}, "
            f"{strongest_loss.land_use_mask_effect_positive_delta_MtC:.2f} MtC "
            f"({strongest_loss.land_use_effect_positive_delta_pct_of_fixed:.2f}% of fixed-mask positive Delta Cgrass)."
        ),
        (
            f"- Least negative positive-sink effect: {least_negative.target_ssp} {int(least_negative.year)}, "
            f"{least_negative.land_use_mask_effect_positive_delta_MtC:.2f} MtC "
            f"({least_negative.land_use_effect_positive_delta_pct_of_fixed:.2f}% of fixed-mask positive Delta Cgrass)."
        ),
    ]
    report_path = CHECK_DIR / "phase8_land_use_delta_cgrass_effect_report.md"
    report_path.write_text("\n".join(report_lines) + "\n", encoding="utf-8")

    print(summary_path)
    print(report_path)


if __name__ == "__main__":
    main()
