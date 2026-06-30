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
from rasterio.warp import Resampling, reproject


ROOT = Path(__file__).resolve().parents[1]
ASCII_ROOT = Path(os.environ.get("NETC_ASCII_ROOT", ROOT))
READ_ROOT = ASCII_ROOT if ASCII_ROOT.exists() else ROOT
OUT_DIR = ROOT / "data_processed" / "livestock"
CHECK_DIR = ROOT / "outputs" / "checks"
PROJ_DATA = ROOT / ".python_packages" / "rasterio" / "proj_data"
if PROJ_DATA.exists():
    os.environ.setdefault("PROJ_LIB", str(PROJ_DATA))
    os.environ.setdefault("PROJ_DATA", str(PROJ_DATA))

YEAR = 2020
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


def load_cfg() -> dict:
    with (ROOT / "config_livestock_units.yml").open("r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def template_profile() -> tuple[dict, np.ndarray]:
    mask_path = ROOT / "data_interim" / "spatial_base" / "study_area_mask_1km_epsg6933.tif"
    with rasterio.open(mask_path) as src:
        profile = src.profile.copy()
        mask = src.read(1) > 0
    return profile, mask


def read_grass_fraction() -> np.ndarray:
    path = ROOT / "data_interim" / "landcover" / "mcd12q1_grassland_1km_epsg6933" / "main_lc_type1_grass" / "fraction" / f"mcd12q1_main_lc_type1_grass_fraction_{YEAR}_epsg6933_1km.tif"
    with rasterio.open(path) as src:
        arr = src.read(1).astype("float32")
        nodata = src.nodata
    if nodata is not None:
        arr = np.where(arr == nodata, np.nan, arr)
    return arr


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


def reproject_glw(path: Path, profile: dict) -> np.ndarray:
    dest = np.full((profile["height"], profile["width"]), np.nan, dtype="float32")
    with rasterio.open(path) as src:
        src_arr = src.read(1).astype("float32")
        if src.nodata is not None:
            src_arr = np.where(src_arr == src.nodata, np.nan, src_arr)
        src_arr = np.where(src_arr < 0, np.nan, src_arr)
        reproject(
            source=src_arr,
            destination=dest,
            src_transform=src.transform,
            src_crs=src.crs,
            dst_transform=profile["transform"],
            dst_crs=profile["crs"],
            resampling=Resampling.bilinear,
            src_nodata=np.nan,
            dst_nodata=np.nan,
        )
    return np.where(np.isfinite(dest) & (dest > 0), dest, 0.0).astype("float32")


def inventory_2020() -> pd.DataFrame:
    inv = pd.read_csv(READ_ROOT / "data_processed" / "livestock" / "livestock_inventory_province_2001_2024_interim.csv")
    inv = inv[(inv["year"] == YEAR) & (inv["variable"].isin(VARIABLE_BY_ANIMAL.values()))].copy()
    inv["animal"] = inv["variable"].map({v: k for k, v in VARIABLE_BY_ANIMAL.items()})
    inv["heads"] = inv["value"].astype(float) * 10000.0
    return inv[["province_code", "province_name", "animal", "variable", "heads", "source"]]


def write_tif(path: Path, arr: np.ndarray, profile: dict, dtype: str = "float32") -> None:
    out_profile = profile.copy()
    out_profile.update(driver="GTiff", count=1, dtype=dtype, nodata=-9999.0, compress="deflate", predictor=2)
    out = np.where(np.isfinite(arr), arr, -9999.0).astype(dtype)
    with rasterio.open(path, "w", **out_profile) as dst:
        dst.write(out, 1)


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    CHECK_DIR.mkdir(parents=True, exist_ok=True)
    cfg = load_cfg()
    profile, study_mask = template_profile()
    profile["crs"] = CRS.from_epsg(6933)
    grass = read_grass_fraction()
    province = province_raster(profile)
    allocation_domain = study_mask & np.isfinite(grass) & (grass > 0.05) & (province > 0)
    inv = inventory_2020()

    animal_su_total = np.zeros((profile["height"], profile["width"]), dtype="float64")
    animal_heads_total = np.zeros_like(animal_su_total)
    summary_rows = []

    for animal, animal_cfg in cfg["conversion_factors"].items():
        if not animal_cfg.get("included_in_2020_spatial_baseline", False):
            continue
        glw_path = READ_ROOT / "data_raw" / "livestock" / "glw4" / animal_cfg["spatial_weight"]
        glw = reproject_glw(glw_path, profile)
        animal_heads = np.zeros_like(animal_su_total)
        for _, row in inv[inv["animal"] == animal].iterrows():
            pcode = int(row["province_code"])
            province_mask = province == pcode
            full_weight = np.where(province_mask, glw, 0.0)
            study_share_weight = np.where(province_mask & study_mask, glw, 0.0)
            full_sum = float(np.nansum(full_weight))
            study_sum = float(np.nansum(study_share_weight))
            study_share = study_sum / full_sum if full_sum > 0 else np.nan
            heads_study = float(row["heads"]) * (study_share if np.isfinite(study_share) else 1.0)

            alloc_weight = np.where(province_mask & allocation_domain, glw * grass, 0.0)
            alloc_sum = float(np.nansum(alloc_weight))
            if alloc_sum <= 0:
                alloc_weight = np.where(province_mask & allocation_domain, grass, 0.0)
                alloc_sum = float(np.nansum(alloc_weight))
            allocated = heads_study * alloc_weight / alloc_sum if alloc_sum > 0 else np.zeros_like(alloc_weight)
            animal_heads += allocated
            summary_rows.append(
                {
                    "year": YEAR,
                    "province_code": pcode,
                    "province_name": row["province_name"],
                    "animal": animal,
                    "province_heads": float(row["heads"]),
                    "study_area_share_by_glw": study_share,
                    "allocated_heads_to_study_grassland": float(np.nansum(allocated)),
                    "sheep_unit_per_head": float(animal_cfg["sheep_unit_per_head"]),
                    "allocated_sheep_units": float(np.nansum(allocated) * float(animal_cfg["sheep_unit_per_head"])),
                }
            )
        su = animal_heads * float(animal_cfg["sheep_unit_per_head"])
        animal_heads_total += animal_heads
        animal_su_total += su
        write_tif(OUT_DIR / f"livestock_heads_{animal}_{YEAR}_glw_downscaled.tif", animal_heads, profile)
        write_tif(OUT_DIR / f"livestock_sheep_units_{animal}_{YEAR}_glw_downscaled.tif", su, profile)

    grass_area_km2 = np.where(allocation_domain, grass, np.nan)
    intensity = animal_su_total / grass_area_km2
    intensity = np.where(allocation_domain & np.isfinite(intensity), intensity, np.nan)
    write_tif(OUT_DIR / f"livestock_sheep_units_total_{YEAR}_glw_downscaled.tif", animal_su_total, profile)
    write_tif(OUT_DIR / f"grazing_intensity_sheep_unit_per_grassland_km2_{YEAR}.tif", intensity, profile)

    summary = pd.DataFrame(summary_rows)
    summary.to_csv(CHECK_DIR / "phase5_livestock_intensity_2020_allocation_summary.csv", index=False, encoding="utf-8-sig")

    factor_rows = []
    for animal, item in cfg["conversion_factors"].items():
        factor_rows.append(
            {
                "animal": animal,
                "sheep_unit_per_head": item["sheep_unit_per_head"],
                "spatial_weight": item["spatial_weight"],
                "included_in_2020_spatial_baseline": item["included_in_2020_spatial_baseline"],
                "note": item.get("note", ""),
            }
        )
    pd.DataFrame(factor_rows).to_csv(OUT_DIR / "livestock_unit_conversion_factors.csv", index=False, encoding="utf-8-sig")

    valid_intensity = intensity[np.isfinite(intensity)]
    lines = [
        "# Phase 5 livestock intensity 2020 baseline",
        "",
        "This implements the first grazing-pressure spatialization needed for H2: province livestock inventories are converted to sheep units and downscaled to grassland pixels with GLW4 2020 animal-density weights.",
        "",
        "## Outputs",
        "",
        f"- Total sheep-unit raster: `data_processed/livestock/livestock_sheep_units_total_{YEAR}_glw_downscaled.tif`",
        f"- Grazing intensity raster: `data_processed/livestock/grazing_intensity_sheep_unit_per_grassland_km2_{YEAR}.tif`",
        "- Allocation summary: `outputs/checks/phase5_livestock_intensity_2020_allocation_summary.csv`",
        "- Unit conversion table: `data_processed/livestock/livestock_unit_conversion_factors.csv`",
        "",
        "## Intensity QC",
        "",
        f"- Valid grassland pixels: {valid_intensity.size:,}",
        f"- Mean sheep units per grassland km2: {float(np.nanmean(valid_intensity)):.3f}",
        f"- Median sheep units per grassland km2: {float(np.nanmedian(valid_intensity)):.3f}",
        f"- 95th percentile sheep units per grassland km2: {float(np.nanpercentile(valid_intensity, 95)):.3f}",
        "",
        "## Guardrail",
        "",
        "This is a 2020 baseline layer, not a full historical grazing series. Inner Mongolia province totals are scaled to the study-area intersection using GLW density share before allocation, but a city-level split remains a later improvement.",
    ]
    (CHECK_DIR / "phase5_livestock_intensity_2020_design.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(OUT_DIR / f"grazing_intensity_sheep_unit_per_grassland_km2_{YEAR}.tif")
    print(CHECK_DIR / "phase5_livestock_intensity_2020_design.md")


if __name__ == "__main__":
    main()
