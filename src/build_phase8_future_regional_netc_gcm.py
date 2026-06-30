from __future__ import annotations

import json
import os
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
import rasterio
import rasterio.features
import yaml
from rasterio.crs import CRS
from sklearn.ensemble import RandomForestRegressor


ROOT = Path(__file__).resolve().parents[1]
ASCII_ROOT = Path(os.environ.get("NETC_ASCII_ROOT", ROOT))
READ_ROOT = ASCII_ROOT if ASCII_ROOT.exists() else ROOT

PROJ_DATA = ROOT / ".python_packages" / "rasterio" / "proj_data"
if PROJ_DATA.exists():
    os.environ.setdefault("PROJ_LIB", str(PROJ_DATA))
    os.environ.setdefault("PROJ_DATA", str(PROJ_DATA))

CHECK_DIR = ROOT / "outputs" / "checks"
OUT_MEMBER = CHECK_DIR / "phase8_future_regional_netc_gcm_members.csv"
OUT_SUMMARY = CHECK_DIR / "phase8_future_regional_netc_gcm_summary.csv"
OUT_REPORT = CHECK_DIR / "phase8_future_regional_netc_gcm_report.md"

SAMPLE = READ_ROOT / "data_processed" / "model_inputs" / "phase4_npp_model_sample_2001_2024_with_spatial_cv.csv"
MODEL_CONFIG = ROOT / "outputs" / "phase8_future_npp_model" / "phase8_future_compatible_npp_rf_config.json"
CLIMATE_GCM = ROOT / "data_interim" / "cmip6" / "phase8_cmip6_future_climate_annual_model_metrics_delta_corrected_2030_2100.csv"
ACTIVITY = CHECK_DIR / "phase8_future_livestock_activity_envelope_2030_2100_snapshots.csv"
EMISSIONS = CHECK_DIR / "phase8_future_livestock_emissions_envelope_total_2030_2100_snapshots.csv"
H2_HISTORICAL = CHECK_DIR / "phase5_historical_grazing_intensity_and_loss_summary_2001_2024.csv"
HIST_PROVINCE_COMPONENTS = CHECK_DIR / "phase7_dominant_factor_province_summary_2001_2024.csv"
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

PROVINCES = {
    150000: "Nei Mongol",
    620000: "Gansu",
    630000: "Qinghai",
    650000: "Xinjiang Uygur",
}
PROVINCE_LABELS = {
    150000: "Inner Mongolia west",
    620000: "Gansu",
    630000: "Qinghai",
    650000: "Xinjiang",
}
DEPTHS = ["topsoil_0_30cm", "one_meter_0_100cm"]
SSPS = ["ssp126", "ssp245", "ssp370", "ssp585"]
RANDOM_SEED = 20260428
TARGET = "npp_kgC_m2_yr"
CELL_KGC_M2_TO_MTC = 0.001
C_TO_CO2 = 44.0 / 12.0
SOC_RESPONSE_YEARS = 20.0
CLIMATE_FEATURES = {
    "precip_mm_year",
    "precip_mm_growing_season",
    "t2m_degC_year_mean",
    "t2m_degC_growing_season_mean",
    "ssrd_MJ_m2_year",
    "ssrd_MJ_m2_growing_season",
    "monthly_precip_max_mm",
    "monthly_t2m_max_degC",
    "monthly_t2m_min_degC",
}


def load_yaml(name: str) -> dict:
    with (ROOT / name).open("r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def dynamic_fbnpp_scalar(precip_mm_gs: float, cfg: dict) -> float:
    bounds = cfg["source"]["precipitation_range_mm_growing_season"]
    params = cfg["dynamic_fbnpp"].get("locked_values") or cfg["dynamic_fbnpp"].get("working_prior_not_final")
    unc = cfg["dynamic_fbnpp"]["uncertainty"]
    clipped = min(max(float(precip_mm_gs), float(bounds["min"])), float(bounds["max"]))
    raw = float(params["intercept"]) + float(params["slope_per_mm"]) * clipped
    return min(max(raw, float(unc["lower_bound"])), float(unc["upper_bound"]))


def stock_proxy(npp: np.ndarray, fbnpp: float, grass_cfg: dict) -> np.ndarray:
    rt = grass_cfg["vegetation_stock_turnover"]
    above_rt = float(rt["aboveground_residence_time_year"]["mode"])
    below_rt = float(rt["belowground_residence_time_year"]["mode"])
    return npp * (1.0 - fbnpp) * above_rt + npp * fbnpp * below_rt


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


def template_profile() -> dict:
    mask_path = ROOT / "data_interim" / "spatial_base" / "study_area_mask_1km_epsg6933.tif"
    with rasterio.open(mask_path) as src:
        profile = src.profile.copy()
    profile["crs"] = CRS.from_epsg(6933)
    return profile


def province_raster(profile: dict) -> np.ndarray:
    gpkg = READ_ROOT / "data_raw" / "admin_boundaries" / "gadm41_CHN.gpkg"
    gdf = gpd.read_file(gpkg, layer="ADM_ADM_1")
    gdf = gdf[gdf["NAME_1"].isin(PROVINCES.values())].to_crs(profile["crs"])
    code_by_name = {v: k for k, v in PROVINCES.items()}
    shapes = [(geom, code_by_name[name]) for geom, name in zip(gdf.geometry, gdf["NAME_1"])]
    return rasterio.features.rasterize(
        shapes,
        out_shape=(profile["height"], profile["width"]),
        transform=profile["transform"],
        fill=0,
        dtype="int32",
        all_touched=True,
    )


def read_float(path: Path) -> tuple[np.ndarray, dict]:
    with rasterio.open(path) as src:
        arr = src.read(1).astype("float32")
        profile = src.profile.copy()
        nodata = src.nodata
    if nodata is not None:
        arr[arr == nodata] = np.nan
    arr[~np.isfinite(arr)] = np.nan
    return arr, profile


def available_grass_years(ssp: str) -> list[int]:
    years: list[int] = []
    for path in FUTURE_GRASS.parent.glob(f"future_lulc_grassland_binary_{ssp}_*_epsg6933_1km.tif"):
        for part in path.name.split("_"):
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
    return Path(str(FUTURE_GRASS).format(ssp=ssp, year=nearest)), nearest, "nearest_available_lulc_year"


def training_support(features: list[str], province: np.ndarray, baseline_stock: np.ndarray) -> pd.DataFrame:
    usecols = ["row", "col", *[f for f in features if f not in CLIMATE_FEATURES]]
    df = pd.read_csv(SAMPLE, usecols=lambda c: c in set(usecols))
    df = df.drop_duplicates(["row", "col"]).copy()
    rows = df["row"].astype(int).to_numpy()
    cols = df["col"].astype(int).to_numpy()
    df["province_code"] = province[rows, cols].astype("int32")
    df["baseline_stock_kgC_m2"] = baseline_stock[rows, cols]
    keep = df["province_code"].isin(PROVINCE_LABELS) & np.isfinite(df["baseline_stock_kgC_m2"])
    for col in [f for f in features if f not in CLIMATE_FEATURES]:
        keep &= np.isfinite(pd.to_numeric(df[col], errors="coerce"))
    return df[keep].reset_index(drop=True)


def load_model(features: list[str]) -> RandomForestRegressor:
    train = pd.read_csv(SAMPLE)
    model = make_model()
    model.fit(train[features], train[TARGET])
    return model


def province_component_baseline() -> tuple[pd.DataFrame, float]:
    comp = pd.read_csv(HIST_PROVINCE_COMPONENTS)
    comp = comp[(comp["year"] == 2020) & (comp["province_code"].isin(PROVINCE_LABELS))].copy()
    h2 = pd.read_csv(H2_HISTORICAL)
    baseline_intensity = float(h2[h2["year"] == 2020].iloc[0]["mean_intensity_su_km2"])
    return comp, baseline_intensity


def future_activity_lookup() -> tuple[dict[tuple[str, int], float], dict[tuple[str, int], float]]:
    activity = pd.read_csv(ACTIVITY)
    emissions = pd.read_csv(EMISSIONS)
    intensity = {}
    for _, row in activity.iterrows():
        intensity[(str(row["target_ssp"]), int(row["year"]))] = float(
            row["future_grazing_intensity_su_per_grass_km2_p50"]
        )
    emission = {}
    p50 = emissions[emissions["quantile"].eq("p50")]
    for _, row in p50.iterrows():
        emission[(str(row["target_ssp"]), int(row["year"]))] = float(row["future_emission_tCO2e_yr"]) / 1e6
    return intensity, emission


def quantile_summary(member: pd.DataFrame) -> pd.DataFrame:
    rows = []
    group_cols = ["target_ssp", "year", "soil_depth", "region_type", "region_code", "region_name"]
    for keys, group in member.groupby(group_cols, dropna=False):
        row = dict(zip(group_cols, keys))
        row["gcm_count"] = int(group["gcm_model"].nunique())
        row["valid_area_km2"] = float(group["valid_area_km2"].median())
        row["future_lulc_source_year"] = int(group["future_lulc_source_year"].median())
        row["future_lulc_source_status"] = group["future_lulc_source_status"].mode().iloc[0]
        row["netc_balance_mean_MtCO2e"] = float(group["netc_balance_MtCO2e"].mean())
        row["netc_balance_q05_MtCO2e"] = float(group["netc_balance_MtCO2e"].quantile(0.05))
        row["netc_balance_q50_MtCO2e"] = float(group["netc_balance_MtCO2e"].quantile(0.50))
        row["netc_balance_q95_MtCO2e"] = float(group["netc_balance_MtCO2e"].quantile(0.95))
        row["h1_positive_sink_q50_MtCO2e"] = float(group["h1_positive_sink_MtCO2e"].quantile(0.50))
        row["cgrazing_loss_p50_MtCO2e"] = float(group["cgrazing_loss_MtCO2e"].quantile(0.50))
        row["clivestock_emissions_p50_MtCO2e"] = float(group["clivestock_emissions_MtCO2e"].quantile(0.50))
        row["offset_ratio_q05"] = float(group["offset_ratio"].quantile(0.05))
        row["offset_ratio_q50"] = float(group["offset_ratio"].quantile(0.50))
        row["offset_ratio_q95"] = float(group["offset_ratio"].quantile(0.95))
        row["deficit_probability_cross_gcm"] = float((group["netc_balance_MtCO2e"] < 0).mean())
        row["uncertainty_interval"] = "cross_gcm_p05_p50_p95"
        row["calculation_status"] = (
            "annual_regional_values_from_gcm_member_climate_rf_npp_model; "
            "no_annual_spatial_raster_written"
        )
        rows.append(row)
    return pd.DataFrame(rows).sort_values(group_cols).reset_index(drop=True)


def main() -> None:
    CHECK_DIR.mkdir(parents=True, exist_ok=True)
    config = json.loads(MODEL_CONFIG.read_text(encoding="utf-8"))
    features = list(config["features"])
    model = load_model(features)
    fbnpp_cfg = load_yaml("config_fbnpp.yml")
    grass_cfg = load_yaml("config_grass_carbon.yml")
    profile = template_profile()
    province = province_raster(profile)
    baseline_stock, _ = read_float(BASELINE_STOCK)
    support = training_support(features, province, baseline_stock)
    static_features = support[[f for f in features if f not in CLIMATE_FEATURES]].copy()

    comp, baseline_intensity = province_component_baseline()
    intensity_lookup, emission_lookup = future_activity_lookup()
    province_emission_base = (
        comp[comp["depth"] == "topsoil_0_30cm"].set_index("province_code")["clivestock_MtCO2e"].reindex(PROVINCE_LABELS)
    )
    emission_share = province_emission_base / province_emission_base.sum()
    h2_base = {
        depth: comp[comp["depth"] == depth].set_index("province_code")["cgrazing_loss_MtCO2e"].reindex(PROVINCE_LABELS)
        for depth in DEPTHS
    }

    climate = pd.read_csv(CLIMATE_GCM)
    climate = climate[climate["target_ssp"].isin(SSPS)].sort_values(["target_ssp", "year", "model"])

    grass_cache: dict[tuple[str, int], dict[str, object]] = {}
    member_rows: list[dict[str, object]] = []
    for _, clim in climate.iterrows():
        ssp = str(clim["target_ssp"])
        year = int(clim["year"])
        gcm = str(clim["model"])
        grass_path, grass_year, grass_status = grass_path_for(ssp, year)
        cache_key = (ssp, grass_year)
        if cache_key not in grass_cache:
            grass, _ = read_float(grass_path)
            rows = support["row"].astype(int).to_numpy()
            cols = support["col"].astype(int).to_numpy()
            support_grass = grass[rows, cols]
            grass_counts = {
                pcode: int(np.sum((province == pcode) & np.isfinite(grass) & (grass > 0)))
                for pcode in PROVINCE_LABELS
            }
            grass_cache[cache_key] = {
                "support_grass": support_grass.astype("float32"),
                "grass_counts": grass_counts,
            }
        cached = grass_cache[cache_key]
        support_grass = cached["support_grass"]
        grass_counts = cached["grass_counts"]
        valid = np.isfinite(support_grass) & (support_grass > 0)
        if not np.any(valid):
            continue

        x = static_features.loc[valid].copy()
        x["grass_fraction"] = support_grass[valid]
        for feature in CLIMATE_FEATURES:
            x[feature] = float(clim[feature])
        x = x[features]
        npp = np.clip(model.predict(x), 0.0, None)
        fbnpp = dynamic_fbnpp_scalar(float(clim["precip_mm_growing_season"]), fbnpp_cfg)
        stock = stock_proxy(npp, fbnpp, grass_cfg)
        valid_support = support.loc[valid].copy()
        delta = stock - valid_support["baseline_stock_kgC_m2"].to_numpy(dtype="float64")
        positive_delta = np.maximum(delta, 0.0)

        h1_by_province = {}
        for pcode, pname in PROVINCE_LABELS.items():
            pmask = valid_support["province_code"].to_numpy() == pcode
            area = float(grass_counts[pcode])
            if not np.any(pmask) or area <= 0:
                h1_mtco2e = np.nan
            else:
                h1_mtc = float(np.nanmean(positive_delta[pmask]) * area * CELL_KGC_M2_TO_MTC)
                h1_mtco2e = h1_mtc * C_TO_CO2
            h1_by_province[pcode] = h1_mtco2e

        intensity = intensity_lookup[(ssp, year)]
        scaler = intensity / baseline_intensity
        total_future_emission = emission_lookup[(ssp, year)]
        province_rows_for_total = []
        for depth in DEPTHS:
            for pcode, pname in PROVINCE_LABELS.items():
                h1 = h1_by_province[pcode]
                h2 = float(h2_base[depth].loc[pcode] * scaler / SOC_RESPONSE_YEARS)
                h3 = float(total_future_emission * emission_share.loc[pcode])
                netc = h1 - h2 - h3
                offset = (h2 + h3) / h1 if h1 and np.isfinite(h1) else np.nan
                row = {
                    "target_ssp": ssp,
                    "year": year,
                    "gcm_model": gcm,
                    "soil_depth": depth,
                    "region_type": "province",
                    "region_code": pcode,
                    "region_name": pname,
                    "valid_area_km2": float(grass_counts[pcode]),
                    "h1_positive_sink_MtCO2e": h1,
                    "cgrazing_loss_MtCO2e": h2,
                    "clivestock_emissions_MtCO2e": h3,
                    "netc_balance_MtCO2e": netc,
                    "offset_ratio": offset,
                    "dynamic_fbnpp": fbnpp,
                    "future_grazing_intensity_su_per_grass_km2_p50": intensity,
                    "future_lulc_source_year": grass_year,
                    "future_lulc_source_status": grass_status,
                    "climate_bias_correction": clim.get("bias_correction_method", ""),
                }
                member_rows.append(row)
                province_rows_for_total.append(row)
            total_rows = [r for r in province_rows_for_total if r["soil_depth"] == depth]
            h1_total = float(np.nansum([r["h1_positive_sink_MtCO2e"] for r in total_rows]))
            h2_total = float(np.nansum([r["cgrazing_loss_MtCO2e"] for r in total_rows]))
            h3_total = float(np.nansum([r["clivestock_emissions_MtCO2e"] for r in total_rows]))
            area_total = float(np.nansum([r["valid_area_km2"] for r in total_rows]))
            member_rows.append(
                {
                    "target_ssp": ssp,
                    "year": year,
                    "gcm_model": gcm,
                    "soil_depth": depth,
                    "region_type": "total",
                    "region_code": 0,
                    "region_name": "Study area total",
                    "valid_area_km2": area_total,
                    "h1_positive_sink_MtCO2e": h1_total,
                    "cgrazing_loss_MtCO2e": h2_total,
                    "clivestock_emissions_MtCO2e": h3_total,
                    "netc_balance_MtCO2e": h1_total - h2_total - h3_total,
                    "offset_ratio": (h2_total + h3_total) / h1_total if h1_total else np.nan,
                    "dynamic_fbnpp": fbnpp,
                    "future_grazing_intensity_su_per_grass_km2_p50": intensity,
                    "future_lulc_source_year": grass_year,
                    "future_lulc_source_status": grass_status,
                    "climate_bias_correction": clim.get("bias_correction_method", ""),
                }
            )

    member = pd.DataFrame(member_rows)
    summary = quantile_summary(member)
    member.to_csv(OUT_MEMBER, index=False, encoding="utf-8-sig")
    summary.to_csv(OUT_SUMMARY, index=False, encoding="utf-8-sig")

    coverage = (
        member.groupby(["target_ssp", "year"], as_index=False)["gcm_model"]
        .nunique()
        .rename(columns={"gcm_model": "gcm_count"})
    )
    lines = [
        "# Phase 8 Future Regional NetC by GCM",
        "",
        "Purpose: compute annual total and province NetC values directly from each available CMIP6 GCM member without writing annual spatial rasters.",
        "",
        "Method: each GCM-year climate row is passed through the future-compatible NPP random-forest model on the fixed regional support sample; dynamic fBNPP is recomputed from that GCM-year precipitation; H1 is aggregated to province and total level. H2 grazing-related SOC stock deficits are converted to CO2e and annualized with the main 20-year response horizon before applying annual SSP p50 grazing-activity scaling; H3 livestock emissions use the annual SSP p50 emission envelope and 2020 province shares. The reported P05-P95 intervals are cross-GCM climate intervals, not full process Monte Carlo intervals.",
        "",
        f"Member rows: {len(member)}",
        f"Summary rows: {len(summary)}",
        f"GCM count range per SSP-year: {int(coverage['gcm_count'].min())}-{int(coverage['gcm_count'].max())}",
        "",
        "Outputs:",
        f"- `{OUT_MEMBER.relative_to(ROOT)}`",
        f"- `{OUT_SUMMARY.relative_to(ROOT)}`",
    ]
    OUT_REPORT.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Wrote {OUT_MEMBER}")
    print(f"Wrote {OUT_SUMMARY}")
    print(f"Wrote {OUT_REPORT}")


if __name__ == "__main__":
    main()
