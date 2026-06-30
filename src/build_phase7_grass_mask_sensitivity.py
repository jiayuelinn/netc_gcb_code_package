from __future__ import annotations

import os
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
import rasterio
import rasterio.features
import yaml
from rasterio.crs import CRS


ROOT = Path(__file__).resolve().parents[1]
ASCII_ROOT = Path(os.environ.get("NETC_ASCII_ROOT", ROOT))
READ_ROOT = ASCII_ROOT if ASCII_ROOT.exists() else ROOT

PROJ_DATA = ROOT / ".python_packages" / "rasterio" / "proj_data"
if PROJ_DATA.exists():
    os.environ.setdefault("PROJ_LIB", str(PROJ_DATA))
    os.environ.setdefault("PROJ_DATA", str(PROJ_DATA))

YEARS = range(2001, 2025)
BASE_YEAR = 2020
C_TO_CO2 = 44.0 / 12.0
NEAR_BALANCE_THRESHOLD_KGCO2E_M2 = 0.01

PROVINCES = {
    150000: "Nei Mongol",
    620000: "Gansu",
    630000: "Qinghai",
    650000: "Xinjiang Uygur",
}
VARIABLE_BY_ANIMAL = {
    "cattle": "cattle_end_head_10k",
    "sheep": "sheep_end_head_10k",
    "goat": "goat_end_head_10k",
}
EMISSION_ANIMAL_TO_RASTER = {
    "beef_cattle": "cattle",
    "sheep": "sheep",
    "goat": "goat",
}
SHEEP_UNIT_PER_HEAD = {
    "cattle": 5.0,
    "sheep": 1.0,
    "goat": 1.0,
}
MASK_RULES = {
    "main_lc_type1_grass": "mcd12q1_main_lc_type1_grass_fraction_{year}_epsg6933_1km.tif",
    "pft_lc_type5_grass": "mcd12q1_pft_lc_type5_grass_fraction_{year}_epsg6933_1km.tif",
    "intersection": "mcd12q1_intersection_fraction_{year}_epsg6933_1km.tif",
    "union": "mcd12q1_union_fraction_{year}_epsg6933_1km.tif",
}
DEPTHS = {
    "topsoil_0_30cm": "scs_soc_bdod_derived_0_30cm_mean_epsg6933_1km.tif",
    "one_meter_0_100cm": "scs_soc_bdod_derived_0_100cm_mean_epsg6933_1km.tif",
}
CLASS_NAMES = {1: "light", 2: "moderate", 3: "heavy"}

LIVESTOCK_DIR = ROOT / "data_processed" / "livestock"
EMISSION_DIR = ROOT / "data_processed" / "emissions"
DELTA_DIR = ROOT / "data_processed" / "grass_carbon" / "full_raster_delta_cgrass_proxy"
SOIL_DIR = ROOT / "data_processed" / "soil" / "soilgrids_depth_aggregates_1km_epsg6933" / "scs_derived"
GRASS_ROOT = ROOT / "data_interim" / "landcover" / "mcd12q1_grassland_1km_epsg6933"
CHECK_DIR = ROOT / "outputs" / "checks"
GRAZING_RESPONSE = ROOT / "config_grazing_response.yml"
GRAZING_THRESHOLDS = ROOT / "config_grazing_intensity_thresholds.yml"


def template_profile() -> tuple[dict, np.ndarray]:
    mask_path = ROOT / "data_interim" / "spatial_base" / "study_area_mask_1km_epsg6933.tif"
    with rasterio.open(mask_path) as src:
        profile = src.profile.copy()
        mask = src.read(1) > 0
    profile["crs"] = CRS.from_epsg(6933)
    return profile, mask


def province_raster(profile: dict) -> np.ndarray:
    gpkg = READ_ROOT / "data_raw" / "admin_boundaries" / "gadm41_CHN.gpkg"
    gdf = gpd.read_file(gpkg, layer="ADM_ADM_1")
    gdf = gdf[gdf["GID_1"].str.startswith("CHN")].copy()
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
        arr = src.read(1).astype("float64")
        profile = src.profile.copy()
        nodata = src.nodata
    if nodata is not None:
        arr[arr == nodata] = np.nan
    arr[~np.isfinite(arr)] = np.nan
    return arr, profile


def inventory_table() -> pd.DataFrame:
    inv = pd.read_csv(READ_ROOT / "data_processed" / "livestock" / "livestock_inventory_province_2001_2024_interim.csv")
    inv = inv[inv["variable"].isin(VARIABLE_BY_ANIMAL.values())].copy()
    inv["animal"] = inv["variable"].map({v: k for k, v in VARIABLE_BY_ANIMAL.items()})
    inv["heads"] = inv["value"].astype(float) * 10000.0
    return inv[["province_code", "province_name", "year", "animal", "heads"]]


def annual_scalers(inv: pd.DataFrame) -> dict[tuple[int, str, int], float]:
    base = inv[inv["year"] == BASE_YEAR].set_index(["province_code", "animal"])["heads"].to_dict()
    out: dict[tuple[int, str, int], float] = {}
    for _, row in inv.iterrows():
        key = (int(row["province_code"]), row["animal"])
        out[(int(row["province_code"]), row["animal"], int(row["year"]))] = float(row["heads"]) / float(base[key])
    return out


def grass_fraction(rule: str, year: int) -> np.ndarray:
    return read_float(GRASS_ROOT / rule / "fraction" / MASK_RULES[rule].format(year=year))[0]


def classify_intensity(intensity: np.ndarray, thresholds: dict) -> np.ndarray:
    light_max = float(thresholds["thresholds"]["light"]["max"])
    moderate_max = float(thresholds["thresholds"]["moderate"]["max"])
    out = np.zeros(intensity.shape, dtype="uint8")
    valid = np.isfinite(intensity) & (intensity > 0)
    out[valid & (intensity <= light_max)] = 1
    out[valid & (intensity > light_max) & (intensity <= moderate_max)] = 2
    out[valid & (intensity > moderate_max)] = 3
    return out


def classify_netc(netc: np.ndarray, valid: np.ndarray) -> np.ndarray:
    out = np.zeros(netc.shape, dtype="uint8")
    out[valid & (netc < -NEAR_BALANCE_THRESHOLD_KGCO2E_M2)] = 1
    out[valid & (np.abs(netc) <= NEAR_BALANCE_THRESHOLD_KGCO2E_M2)] = 2
    out[valid & (netc > NEAR_BALANCE_THRESHOLD_KGCO2E_M2)] = 3
    return out


def area_km2(area_m2: np.ndarray, mask: np.ndarray) -> float:
    return float(np.nansum(area_m2[mask]) / 1e6)


def total_mtco2e(arr: np.ndarray, area_m2: np.ndarray, mask: np.ndarray) -> float:
    return float(np.nansum(arr[mask] * area_m2[mask]) / 1e9)


def sheep_units_for_year(
    year: int,
    province: np.ndarray,
    base_heads: dict[str, np.ndarray],
    scalers: dict[tuple[int, str, int], float],
    shape: tuple[int, int],
) -> np.ndarray:
    sheep_units = np.zeros(shape, dtype="float64")
    for animal, heads_2020 in base_heads.items():
        for pcode in PROVINCES:
            sheep_units[province == pcode] += (
                heads_2020[province == pcode]
                * scalers[(pcode, animal, year)]
                * SHEEP_UNIT_PER_HEAD[animal]
            )
    return sheep_units


def emission_kg_m2_for_year(
    year: int,
    grass: np.ndarray,
    grass_area_m2: np.ndarray,
    province: np.ndarray,
    base_heads: dict[str, np.ndarray],
    emissions: pd.DataFrame,
) -> np.ndarray:
    total_kg = np.zeros(grass.shape, dtype="float64")
    annual = emissions[emissions["year"] == year]
    for _, row in annual.iterrows():
        pcode = int(row["province_code"])
        raster_animal = row["raster_animal"]
        base = base_heads[raster_animal]
        domain = (province == pcode) & np.isfinite(grass_area_m2) & np.isfinite(base) & (base > 0)
        weights = np.where(domain, base * grass, 0.0)
        weight_sum = float(np.nansum(weights))
        if weight_sum <= 0:
            weights = np.where((province == pcode) & np.isfinite(grass_area_m2), grass, 0.0)
            weight_sum = float(np.nansum(weights))
        if weight_sum <= 0:
            continue
        total_kg += weights / weight_sum * float(row["emission_tCO2e_yr"]) * 1000.0
    out = np.full(grass.shape, np.nan, dtype="float64")
    valid = np.isfinite(grass_area_m2) & (grass_area_m2 > 0)
    out[valid] = total_kg[valid] / grass_area_m2[valid]
    return out


def main() -> None:
    CHECK_DIR.mkdir(parents=True, exist_ok=True)
    profile, study_mask = template_profile()
    province = province_raster(profile)
    pixel_area_m2 = abs(profile["transform"].a * profile["transform"].e)
    inv = inventory_table()
    scalers = annual_scalers(inv)
    emissions = pd.read_csv(EMISSION_DIR / "livestock_emissions_province_2001_2024_main_ar6.csv")
    emissions["raster_animal"] = emissions["animal"].map(EMISSION_ANIMAL_TO_RASTER)
    emissions = emissions.groupby(
        ["year", "province_code", "province_name", "animal", "raster_animal"],
        as_index=False,
    ).agg(emission_tCO2e_yr=("emission_tCO2e_yr", "sum"))
    with GRAZING_RESPONSE.open("r", encoding="utf-8") as f:
        response = yaml.safe_load(f)["effect_size_driven_percent_change_initial"]
    with GRAZING_THRESHOLDS.open("r", encoding="utf-8") as f:
        thresholds = yaml.safe_load(f)
    base_heads = {
        animal: read_float(LIVESTOCK_DIR / f"livestock_heads_{animal}_{BASE_YEAR}_glw_downscaled.tif")[0]
        for animal in VARIABLE_BY_ANIMAL
    }
    scs = {depth: read_float(SOIL_DIR / filename)[0] for depth, filename in DEPTHS.items()}

    summary_rows: list[dict[str, float | int | str]] = []
    baseline_classes: dict[tuple[int, str], np.ndarray] = {}
    baseline_valid: dict[tuple[int, str], np.ndarray] = {}

    for year in YEARS:
        delta, _ = read_float(DELTA_DIR / f"delta_cgrass_dynamic_fbnpp_proxy_{year}_kgC_m2.tif")
        delta_co2e = delta * C_TO_CO2
        sheep_units = sheep_units_for_year(year, province, base_heads, scalers, delta.shape)

        for rule in MASK_RULES:
            grass = grass_fraction(rule, year)
            grass_area_m2 = np.where(study_mask & np.isfinite(grass) & (grass > 0.05), grass * pixel_area_m2, np.nan)
            emission = emission_kg_m2_for_year(year, grass, grass_area_m2, province, base_heads, emissions)
            intensity = np.divide(
                sheep_units,
                grass,
                out=np.full(grass.shape, np.nan, dtype="float64"),
                where=np.isfinite(grass_area_m2) & np.isfinite(grass) & (grass > 0),
            )
            grazing_class = classify_intensity(intensity, thresholds)
            h1_missing = np.isfinite(grass_area_m2) & ~np.isfinite(delta_co2e)

            for depth, scs_arr in scs.items():
                loss = np.full(delta.shape, np.nan, dtype="float64")
                valid_domain = np.isfinite(grass_area_m2) & np.isfinite(delta_co2e) & np.isfinite(emission) & np.isfinite(scs_arr)
                for class_id, class_name in CLASS_NAMES.items():
                    pct = float(response[depth][class_name]["weighted_mean_percent_change"])
                    mask = valid_domain & (grazing_class == class_id)
                    loss[mask] = scs_arr[mask] * max(0.0, -pct / 100.0) * C_TO_CO2
                valid = valid_domain & np.isfinite(loss)
                netc = delta_co2e - loss - emission
                netc_class = classify_netc(netc, valid)
                key = (year, depth)
                if rule == "main_lc_type1_grass":
                    baseline_classes[key] = netc_class
                    baseline_valid[key] = valid
                compare_valid = valid & baseline_valid.get(key, valid)
                agreement = (
                    area_km2(grass_area_m2, compare_valid & (netc_class == baseline_classes[key])) / area_km2(grass_area_m2, compare_valid)
                    if key in baseline_classes and area_km2(grass_area_m2, compare_valid) > 0
                    else 1.0
                )
                deficit = valid & (netc_class == 1)
                balance = valid & (netc_class == 2)
                surplus = valid & (netc_class == 3)
                summary_rows.append(
                    {
                        "year": year,
                        "depth": depth,
                        "grass_mask_rule": rule,
                        "total_mask_area_km2": area_km2(grass_area_m2, np.isfinite(grass_area_m2)),
                        "valid_h1_netc_area_km2": area_km2(grass_area_m2, valid),
                        "mask_area_missing_h1_delta_km2": area_km2(grass_area_m2, h1_missing),
                        "netc_total_MtCO2e": total_mtco2e(netc, grass_area_m2, valid),
                        "delta_cgrass_total_MtCO2e": total_mtco2e(delta_co2e, grass_area_m2, valid),
                        "cgrazing_loss_total_MtCO2e": total_mtco2e(loss, grass_area_m2, valid),
                        "clivestock_total_MtCO2e": total_mtco2e(emission, grass_area_m2, valid),
                        "deficit_share": area_km2(grass_area_m2, deficit) / area_km2(grass_area_m2, valid) if area_km2(grass_area_m2, valid) > 0 else np.nan,
                        "near_balance_share": area_km2(grass_area_m2, balance) / area_km2(grass_area_m2, valid) if area_km2(grass_area_m2, valid) > 0 else np.nan,
                        "surplus_share": area_km2(grass_area_m2, surplus) / area_km2(grass_area_m2, valid) if area_km2(grass_area_m2, valid) > 0 else np.nan,
                        "classification_agreement_with_main_mask_on_common_area": agreement,
                    }
                )

    summary = pd.DataFrame(summary_rows)
    summary_path = CHECK_DIR / "phase7_grass_mask_sensitivity_summary_2001_2024.csv"
    summary.to_csv(summary_path, index=False, encoding="utf-8-sig")
    latest = summary[(summary["year"] == 2024) & (summary["depth"] == "topsoil_0_30cm")].copy()
    variant_lines = []
    for _, row in latest.sort_values("grass_mask_rule").iterrows():
        variant_lines.append(
            f"| {row['grass_mask_rule']} | {row['total_mask_area_km2']:.0f} | {row['valid_h1_netc_area_km2']:.0f} | {row['mask_area_missing_h1_delta_km2']:.0f} | {row['netc_total_MtCO2e']:.1f} | {row['deficit_share']:.3f} | {row['classification_agreement_with_main_mask_on_common_area']:.3f} |"
        )
    min_agreement = float(summary["classification_agreement_with_main_mask_on_common_area"].min())
    lines = [
        "# Phase 7.3 grass-mask sensitivity",
        "",
        "This reruns H2 grazing loss and H3 livestock-emission allocation under MCD12Q1 alternative grassland masks.",
        "",
        "## Boundary",
        "",
        "Delta Cgrass is currently available from the main H1 processing chain. Therefore this is an H1-constrained mask sensitivity: alternative-mask pixels without Delta Cgrass are reported as missing H1 area and excluded from NetC classification.",
        "",
        "## 2024 topsoil result",
        "",
        "| mask | mask area km2 | NetC valid area km2 | missing H1 area km2 | NetC MtCO2e | deficit share | agreement with main |",
        "|---|---:|---:|---:|---:|---:|---:|",
        *variant_lines,
        "",
        "## Across all years/depths",
        "",
        f"- Minimum class agreement with main-mask classification on common H1-valid area: {min_agreement:.3f}",
        "",
        "## Outputs",
        "",
        f"- `{summary_path.relative_to(ROOT)}`",
        "",
        "## Guardrail",
        "",
        "A full mask sensitivity still requires regenerating H1 Delta Cgrass under each alternative mask. This screen tests H2/H3 and NetC classification on the currently available H1 domain.",
    ]
    report_path = CHECK_DIR / "phase7_grass_mask_sensitivity_report.md"
    report_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(summary_path)
    print(report_path)


if __name__ == "__main__":
    main()
