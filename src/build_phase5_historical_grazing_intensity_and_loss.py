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

YEARS = list(range(2001, 2025))
BASE_YEAR = 2020
PROVINCES = {
    150000: "Nei Mongol",
    620000: "Gansu",
    630000: "Qinghai",
    650000: "Xinjiang Uygur",
}
PROVINCE_NAME_CANON = {
    150000: "Inner Mongolia",
    620000: "Gansu",
    630000: "Qinghai",
    650000: "Xinjiang",
}
VARIABLE_BY_ANIMAL = {
    "cattle": "cattle_end_head_10k",
    "sheep": "sheep_end_head_10k",
    "goat": "goat_end_head_10k",
}
SHEEP_UNIT_PER_HEAD = {
    "cattle": 5.0,
    "sheep": 1.0,
    "goat": 1.0,
}
CLASS_NAMES = {1: "light", 2: "moderate", 3: "heavy"}
DEPTHS = {
    "topsoil_0_30cm": "scs_soc_bdod_derived_0_30cm_mean_epsg6933_1km.tif",
    "one_meter_0_100cm": "scs_soc_bdod_derived_0_100cm_mean_epsg6933_1km.tif",
}

LIVESTOCK_DIR = ROOT / "data_processed" / "livestock"
LOSS_DIR = ROOT / "data_processed" / "grazing_loss" / "historical_empirical"
CHECK_DIR = ROOT / "outputs" / "checks"
SOIL_DIR = ROOT / "data_processed" / "soil" / "soilgrids_depth_aggregates_1km_epsg6933" / "scs_derived"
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


def read_raster(path: Path) -> tuple[np.ndarray, dict]:
    with rasterio.open(path) as src:
        arr = src.read(1).astype("float64")
        profile = src.profile.copy()
        nodata = src.nodata
    if nodata is not None:
        arr[arr == nodata] = np.nan
    return arr, profile


def write_tif(path: Path, arr: np.ndarray, profile: dict) -> None:
    out_profile = profile.copy()
    out_profile.update(dtype="float32", nodata=-9999.0, compress="deflate", predictor=2)
    out = np.where(np.isfinite(arr), arr, -9999.0).astype("float32")
    path.parent.mkdir(parents=True, exist_ok=True)
    with rasterio.open(path, "w", **out_profile) as dst:
        dst.write(out, 1)


def grass_fraction(year: int) -> np.ndarray:
    path = (
        ROOT
        / "data_interim"
        / "landcover"
        / "mcd12q1_grassland_1km_epsg6933"
        / "main_lc_type1_grass"
        / "fraction"
        / f"mcd12q1_main_lc_type1_grass_fraction_{year}_epsg6933_1km.tif"
    )
    arr, _ = read_raster(path)
    return np.where(np.isfinite(arr) & (arr > 0), arr, np.nan)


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
        base_heads = base.get(key, np.nan)
        out[(int(row["province_code"]), row["animal"], int(row["year"]))] = float(row["heads"]) / float(base_heads)
    return out


def classify_intensity(intensity: np.ndarray, thresholds: dict) -> np.ndarray:
    light_max = float(thresholds["thresholds"]["light"]["max"])
    moderate_max = float(thresholds["thresholds"]["moderate"]["max"])
    out = np.zeros(intensity.shape, dtype="uint8")
    valid = np.isfinite(intensity) & (intensity > 0)
    out[valid & (intensity <= light_max)] = 1
    out[valid & (intensity > light_max) & (intensity <= moderate_max)] = 2
    out[valid & (intensity > moderate_max)] = 3
    return out


def main() -> None:
    LIVESTOCK_DIR.mkdir(parents=True, exist_ok=True)
    LOSS_DIR.mkdir(parents=True, exist_ok=True)
    CHECK_DIR.mkdir(parents=True, exist_ok=True)
    profile, study_mask = template_profile()
    province = province_raster(profile)
    inv = inventory_table()
    scalers = annual_scalers(inv)
    with GRAZING_RESPONSE.open("r", encoding="utf-8") as f:
        response = yaml.safe_load(f)["effect_size_driven_percent_change_initial"]
    with GRAZING_THRESHOLDS.open("r", encoding="utf-8") as f:
        thresholds = yaml.safe_load(f)

    base_heads = {
        animal: read_raster(LIVESTOCK_DIR / f"livestock_heads_{animal}_{BASE_YEAR}_glw_downscaled.tif")[0]
        for animal in VARIABLE_BY_ANIMAL
    }
    scs = {depth: read_raster(SOIL_DIR / fname)[0] for depth, fname in DEPTHS.items()}

    yearly_rows: list[dict[str, object]] = []
    class_rows: list[dict[str, object]] = []
    for year in YEARS:
        grass = grass_fraction(year)
        domain = study_mask & np.isfinite(grass) & (grass > 0.05) & (province > 0)
        sheep_units = np.zeros((profile["height"], profile["width"]), dtype="float64")
        for animal, heads_2020 in base_heads.items():
            su_per_head = SHEEP_UNIT_PER_HEAD[animal]
            for pcode in PROVINCES:
                scale = scalers[(pcode, animal, year)]
                mask = province == pcode
                sheep_units[mask] += heads_2020[mask] * scale * su_per_head

        intensity = np.where(domain, sheep_units / grass, np.nan)
        classes = classify_intensity(intensity, thresholds)
        write_tif(LIVESTOCK_DIR / f"grazing_intensity_sheep_unit_per_grassland_km2_{year}_historical_glw2020_scaled.tif", intensity, profile)
        write_tif(LIVESTOCK_DIR / f"grazing_intensity_class_light_moderate_heavy_{year}_historical_glw2020_scaled.tif", classes.astype("float64"), profile)

        valid_intensity = intensity[np.isfinite(intensity)]
        row = {
            "year": year,
            "valid_pixels": int(valid_intensity.size),
            "grass_area_km2": float(np.nansum(grass[domain])),
            "mean_intensity_su_km2": float(np.nanmean(valid_intensity)),
            "median_intensity_su_km2": float(np.nanmedian(valid_intensity)),
            "p95_intensity_su_km2": float(np.nanpercentile(valid_intensity, 95)),
            "total_sheep_units": float(np.nansum(sheep_units[domain])),
        }

        for depth_group, scs_arr in scs.items():
            loss = np.full(classes.shape, np.nan, dtype="float64")
            for class_id, class_name in CLASS_NAMES.items():
                pct = float(response[depth_group][class_name]["weighted_mean_percent_change"])
                mask = domain & (classes == class_id) & np.isfinite(scs_arr)
                loss[mask] = scs_arr[mask] * max(0.0, -pct / 100.0)
                class_rows.append(
                    {
                        "year": year,
                        "depth_group": depth_group,
                        "class_id": class_id,
                        "grazing_class": class_name,
                        "pixels": int(np.sum(mask)),
                        "grass_area_km2": float(np.nansum(grass[mask])),
                        "percent_change": pct,
                        "mean_loss_kgC_m2": float(np.nanmean(loss[mask])) if np.any(mask) else np.nan,
                        "total_loss_MtC": float(np.nansum(loss[mask] * grass[mask] * 1000.0) / 1e6),
                    }
                )
            write_tif(LOSS_DIR / f"cgrazing_loss_{depth_group}_{year}_empirical_class_mean_kgC_m2.tif", loss, profile)
            row[f"{depth_group}_total_loss_MtC"] = float(np.nansum(loss[domain] * grass[domain] * 1000.0) / 1e6)
            row[f"{depth_group}_area_weighted_loss_kgC_m2"] = row[f"{depth_group}_total_loss_MtC"] * 1e6 / (row["grass_area_km2"] * 1000.0)

        yearly_rows.append(row)

    yearly = pd.DataFrame(yearly_rows)
    by_class = pd.DataFrame(class_rows)
    yearly.to_csv(CHECK_DIR / "phase5_historical_grazing_intensity_and_loss_summary_2001_2024.csv", index=False, encoding="utf-8-sig")
    by_class.to_csv(CHECK_DIR / "phase5_historical_cgrazing_loss_by_class_2001_2024.csv", index=False, encoding="utf-8-sig")

    first = yearly.iloc[0]
    last = yearly.iloc[-1]
    lines = [
        "# Phase 5.3 historical grazing intensity and Cgrazing loss",
        "",
        "This extends the 2020 GLW-downscaled grazing-pressure layer to 2001-2024 by scaling each province-animal 2020 spatial pattern with annual provincial inventory ratios. It then applies Ren et al. effect-size class means to estimate empirical Cgrazing_loss by year.",
        "",
        "## Method Boundary",
        "",
        "- Spatial pattern is fixed to GLW4 2020 within each province-animal group.",
        "- Annual magnitude changes with provincial cattle, sheep and goat inventories.",
        "- Sheep-unit intensity classes are a bridge to Ren et al. grazing classes; biomass-consumption GI is not locally calibrated yet.",
        "",
        "## Summary",
        "",
        f"- Years: {YEARS[0]}-{YEARS[-1]}",
        f"- 2001 mean intensity: {first['mean_intensity_su_km2']:.2f} sheep unit km-2 grassland",
        f"- 2024 mean intensity: {last['mean_intensity_su_km2']:.2f} sheep unit km-2 grassland",
        f"- 2001 topsoil loss: {first['topsoil_0_30cm_total_loss_MtC']:.1f} MtC",
        f"- 2024 topsoil loss: {last['topsoil_0_30cm_total_loss_MtC']:.1f} MtC",
        f"- 2001 0-100 cm loss: {first['one_meter_0_100cm_total_loss_MtC']:.1f} MtC",
        f"- 2024 0-100 cm loss: {last['one_meter_0_100cm_total_loss_MtC']:.1f} MtC",
        "",
        "## Outputs",
        "",
        "- `outputs/checks/phase5_historical_grazing_intensity_and_loss_summary_2001_2024.csv`",
        "- `outputs/checks/phase5_historical_cgrazing_loss_by_class_2001_2024.csv`",
        "- annual intensity rasters in `data_processed/livestock/*historical_glw2020_scaled.tif`",
        "- annual loss rasters in `data_processed/grazing_loss/historical_empirical/`",
        "",
        "## Guardrail",
        "",
        "This is the first annual H2 loss layer, but it remains an empirical-class estimate. Final H2 needs uncertainty propagation and local calibration from sheep-unit intensity to biomass-consumption GI.",
    ]
    (CHECK_DIR / "phase5_historical_grazing_intensity_and_loss_report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(CHECK_DIR / "phase5_historical_grazing_intensity_and_loss_report.md")


if __name__ == "__main__":
    main()
