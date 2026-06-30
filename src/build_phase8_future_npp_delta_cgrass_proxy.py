from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import rasterio
import yaml
from sklearn.ensemble import RandomForestRegressor


ROOT = Path(__file__).resolve().parents[1]
ASCII_ROOT = Path(os.environ.get("NETC_ASCII_ROOT", ROOT))
READ_ROOT = ASCII_ROOT if ASCII_ROOT.exists() else ROOT
OUT_DIR = ROOT / "data_processed" / "future_grass_carbon"
CHECK_DIR = ROOT / "outputs" / "checks"

import os
SAMPLE = READ_ROOT / "data_processed" / "model_inputs" / "phase4_npp_model_sample_2001_2024_with_spatial_cv.csv"
MODEL_CONFIG = ROOT / "outputs" / "phase8_future_npp_model" / "phase8_future_compatible_npp_rf_config.json"
CLIMATE_RAW = CHECK_DIR / "phase8_cmip6_future_climate_snapshot_ensemble_summary.csv"
CLIMATE_DELTA_CORRECTED = CHECK_DIR / "phase8_cmip6_future_climate_snapshot_ensemble_summary_delta_corrected.csv"
CLIMATE_ANNUAL_RAW = ROOT / "data_interim" / "cmip6" / "phase8_cmip6_future_climate_annual_ensemble_summary.csv"
CLIMATE_ANNUAL_DELTA_CORRECTED = (
    ROOT / "data_interim" / "cmip6" / "phase8_cmip6_future_climate_annual_ensemble_summary_delta_corrected.csv"
)
COVARIATE_BRIDGE = CHECK_DIR / "phase8_future_livestock_activity_covariate_bridge_with_population.csv"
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
CELL_KGC_M2_TO_MTC = 0.001


def choose_climate_input() -> tuple[Path, str]:
    candidates = [
        (CLIMATE_ANNUAL_DELTA_CORRECTED, "annual_cmip6_historical_delta_corrected"),
        (CLIMATE_ANNUAL_RAW, "annual_cmip6_ensemble_mean_proxy_not_bias_corrected"),
        (CLIMATE_DELTA_CORRECTED, "snapshot_cmip6_historical_delta_corrected"),
        (CLIMATE_RAW, "snapshot_cmip_ensemble_mean_proxy_not_bias_corrected"),
    ]
    for path, status in candidates:
        if path.exists():
            return path, status
    raise FileNotFoundError("No Phase 8 future CMIP6 climate summary was found.")


def available_grass_years(ssp: str) -> list[int]:
    base_dir = FUTURE_GRASS.parent
    years: list[int] = []
    for path in base_dir.glob(f"future_lulc_grassland_binary_{ssp}_*_epsg6933_1km.tif"):
        parts = path.name.split("_")
        for part in parts:
            if part.isdigit() and len(part) == 4:
                years.append(int(part))
                break
    return sorted(set(years))


def grass_path_for(ssp: str, year: int) -> tuple[Path, int, str]:
    exact = Path(str(FUTURE_GRASS).format(ssp=ssp, year=year))
    if exact.exists():
        return exact, year, "exact_lulc_year"
    years = available_grass_years(ssp)
    if not years:
        raise FileNotFoundError(f"No future grassland rasters available for {ssp}")
    nearest = min(years, key=lambda y: (abs(y - year), y))
    return (
        Path(str(FUTURE_GRASS).format(ssp=ssp, year=nearest)),
        nearest,
        "nearest_available_lulc_year",
    )


def interpolated_bridge_row(bridge: pd.DataFrame, ssp: str, year: int) -> dict[str, float]:
    subset = bridge[bridge["target_ssp"].eq(ssp)].copy()
    if subset.empty:
        return {}
    subset["year"] = pd.to_numeric(subset["year"], errors="coerce")
    subset = subset.dropna(subset=["year"]).sort_values("year")
    exact = subset[subset["year"].eq(year)]
    if not exact.empty:
        return exact.iloc[0].to_dict()
    out: dict[str, float] = {"target_ssp": ssp, "year": year}
    for col in subset.columns:
        if col in {"target_ssp", "year"}:
            continue
        vals = pd.to_numeric(subset[col], errors="coerce")
        if vals.notna().sum() >= 2:
            out[col] = float(np.interp(year, subset["year"].to_numpy(dtype=float), vals.to_numpy(dtype=float)))
        elif vals.notna().sum() == 1:
            out[col] = float(vals.dropna().iloc[0])
    return out


def load_yaml(name: str) -> dict:
    with (ROOT / name).open("r", encoding="utf-8") as f:
        return yaml.safe_load(f)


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
    with rasterio.open(path, "w", **out_profile) as dst:
        dst.write(np.where(np.isfinite(arr), arr, NODATA).astype("float32"), 1)


def dynamic_fbnpp_scalar(precip_mm_gs: float, cfg: dict) -> float:
    bounds = cfg["source"]["precipitation_range_mm_growing_season"]
    params = cfg["dynamic_fbnpp"].get("locked_values") or cfg["dynamic_fbnpp"].get("working_prior_not_final")
    if params is None:
        raise KeyError("config_fbnpp.yml dynamic_fbnpp must define locked_values or working_prior_not_final")
    unc = cfg["dynamic_fbnpp"]["uncertainty"]
    clipped = min(max(float(precip_mm_gs), float(bounds["min"])), float(bounds["max"]))
    raw = float(params["intercept"]) + float(params["slope_per_mm"]) * clipped
    return min(max(raw, float(unc["lower_bound"])), float(unc["upper_bound"]))


def stock_proxy(npp: np.ndarray, fbnpp: float, grass_cfg: dict) -> np.ndarray:
    rt = grass_cfg["vegetation_stock_turnover"]
    above_rt = float(rt["aboveground_residence_time_year"]["mode"])
    below_rt = float(rt["belowground_residence_time_year"]["mode"])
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
    values = {}
    for feature in features:
        col = f"{feature}_mean"
        if col in row:
            values[feature] = float(row[col])
    return values


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    config = json.loads(MODEL_CONFIG.read_text(encoding="utf-8"))
    features = list(config["features"])
    model = train_model(features)

    fbnpp_cfg = load_yaml("config_fbnpp.yml")
    grass_cfg = load_yaml("config_grass_carbon.yml")
    climate_path, climate_status = choose_climate_input()
    climate = pd.read_csv(climate_path)
    bridge = pd.read_csv(COVARIATE_BRIDGE)

    soil = {name: read_float(path)[0] for name, path in SOIL_PATHS.items()}
    baseline_stock, _ = read_float(BASELINE_STOCK)

    rows = []
    for _, clim in climate.iterrows():
        ssp = str(clim["target_ssp"])
        year = int(clim["year"])
        grass_path, grass_source_year, grass_source_status = grass_path_for(ssp, year)
        grass, profile = read_float(grass_path)
        valid = np.isfinite(grass) & (grass > 0)
        for name, arr in soil.items():
            valid &= np.isfinite(arr)
        climate_values = climate_row_values(clim, features)
        if any(feature not in climate_values and feature not in soil and feature != "grass_fraction" for feature in features):
            missing = [feature for feature in features if feature not in climate_values and feature not in soil and feature != "grass_fraction"]
            raise KeyError(f"Missing future covariates for {ssp} {year}: {missing}")

        npp = np.full(grass.shape, np.nan, dtype="float32")
        valid_rows = np.where(valid)[0]
        for r0 in range(0, grass.shape[0], 256):
            r1 = min(r0 + 256, grass.shape[0])
            block_valid = valid[r0:r1, :]
            if not block_valid.any():
                continue
            block = {}
            for feature in features:
                if feature == "grass_fraction":
                    block[feature] = grass[r0:r1, :][block_valid]
                elif feature in soil:
                    block[feature] = soil[feature][r0:r1, :][block_valid]
                else:
                    block[feature] = np.full(int(block_valid.sum()), climate_values[feature], dtype="float32")
            x = pd.DataFrame(block, columns=features)
            pred = model.predict(x).astype("float32")
            pred = np.clip(pred, 0.0, None)
            npp_block = npp[r0:r1, :]
            npp_block[block_valid] = pred
            npp[r0:r1, :] = npp_block

        fbnpp = dynamic_fbnpp_scalar(float(clim["precip_mm_growing_season_mean"]), fbnpp_cfg)
        stock = stock_proxy(npp, fbnpp, grass_cfg)
        delta = stock - baseline_stock
        delta[~valid] = np.nan
        npp[~valid] = np.nan

        npp_path = OUT_DIR / f"future_npp_rf_cmip_compatible_{ssp}_{year}_kgC_m2_yr.tif"
        fbnpp_path = OUT_DIR / f"future_fbnpp_dynamic_working_prior_{ssp}_{year}.tif"
        delta_path = OUT_DIR / f"future_delta_cgrass_dynamic_proxy_{ssp}_{year}_kgC_m2.tif"
        write_float(npp_path, npp, profile)
        write_float(fbnpp_path, np.where(valid, fbnpp, np.nan).astype("float32"), profile)
        write_float(delta_path, delta, profile)

        positive = np.isfinite(delta) & (delta > 0)
        bridge_row = interpolated_bridge_row(bridge, ssp, year)
        rows.append(
            {
                "target_ssp": ssp,
                "year": year,
                "gcm_count": int(clim["gcm_count"]),
                "future_grass_pixels": int(valid.sum()),
                "future_grass_area_km2": float(valid.sum()),
                "npp_mean_kgC_m2_yr": float(np.nanmean(npp)),
                "npp_total_MtC_yr": float(np.nansum(npp) * CELL_KGC_M2_TO_MTC),
                "dynamic_fbnpp_working_prior": fbnpp,
                "delta_cgrass_total_MtC": float(np.nansum(delta) * CELL_KGC_M2_TO_MTC),
                "positive_delta_cgrass_total_MtC": float(np.nansum(delta[positive]) * CELL_KGC_M2_TO_MTC),
                "positive_delta_area_km2": float(positive.sum()),
                "gdp_proxy_sum": float(bridge_row.get("gdp_proxy_sum", np.nan)),
                "population_proxy_sum": float(bridge_row.get("population_proxy_sum", np.nan)),
                "urban_replacement_area_km2": float(bridge_row.get("urban_replacement_area_km2", np.nan)),
                "npp_raster": str(npp_path.relative_to(ROOT)),
                "fbnpp_raster": str(fbnpp_path.relative_to(ROOT)),
                "delta_cgrass_raster": str(delta_path.relative_to(ROOT)),
                "future_lulc_source_year": grass_source_year,
                "future_lulc_source_status": grass_source_status,
                "gpp_status": "not_modeled_MOD17A3_route_has_NPP_only",
                "projection_status": climate_status,
                "climate_source": str(climate_path.relative_to(ROOT)),
            }
        )

    summary = pd.DataFrame(rows).sort_values(["target_ssp", "year"])
    summary_path = CHECK_DIR / "phase8_future_npp_fbnpp_delta_cgrass_proxy_summary.csv"
    summary.to_csv(summary_path, index=False, encoding="utf-8-sig")

    lines = [
        "# Phase 8.2 future NPP and Delta Cgrass proxy",
        "",
        "## Status",
        "",
        "This is the first SSP future grass-carbon projection entry point. It uses the CMIP-compatible NPP RF, CMIP6 ensemble climate, future LULC grass masks, and static SoilGrids covariates.",
        "",
        f"Climate input: `{climate_path.relative_to(ROOT)}` (`{climate_status}`).",
        "",
        "GDP, population, and urban replacement layers are joined to the output summary as scenario pressure covariates. They are not used as direct plant-physiology predictors because no historical training relationship with matching gridded GDP/population exists.",
        "",
        "## Guardrails",
        "",
        "- GPP is not modeled in this route because the downloaded MOD17A3 annual product provides NPP only.",
        "- Annual 2030-2100 CMIP6 summaries are preferred when present; the four-year snapshot files are only a fallback.",
        "- Future LULC is available at snapshot years in the current source. Non-snapshot annual runs use the nearest available LULC mask and record `future_lulc_source_year`.",
        "- These H1-side outputs must still be compared with future grazing SOC loss and livestock CH4/N2O emissions before any net climate-benefit statement.",
        "",
        "## Outputs",
        "",
        f"- Summary: `{summary_path.relative_to(ROOT)}`",
        f"- Rasters: `{OUT_DIR.relative_to(ROOT)}`",
    ]
    report_path = CHECK_DIR / "phase8_future_npp_fbnpp_delta_cgrass_proxy_report.md"
    report_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    print(summary_path)
    print(report_path)


if __name__ == "__main__":
    main()
