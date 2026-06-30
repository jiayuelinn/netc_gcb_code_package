from __future__ import annotations

import csv
import os
import sys
from pathlib import Path

import numpy as np

for base in map(Path, sys.path):
    candidate = base / "rasterio" / "proj_data"
    if (candidate / "proj.db").exists():
        os.environ.setdefault("PROJ_LIB", str(candidate))
        os.environ.setdefault("PROJ_DATA", str(candidate))
        break

import rasterio
from rasterio.crs import CRS
from rasterio.enums import Resampling
from rasterio.warp import reproject


ROOT = Path(__file__).resolve().parents[1]

TEMPLATE = ROOT / "data_interim" / "spatial_base" / "study_area_mask_1km_epsg6933.tif"
LULC_SRC_DIR = (
    ROOT
    / "data_interim"
    / "future_lulc"
    / "global_1km_lulc_ssp_rcp_2020_2100_extracted"
)
GDP_SRC_DIR = ROOT / "data_interim" / "gdp" / "wang_sun_zenodo_7898409_extracted"

LULC_OUT_DIR = (
    ROOT / "data_interim" / "future_lulc" / "global_1km_lulc_ssp_rcp_2020_2100_epsg6933"
)
GDP_OUT_DIR = ROOT / "data_interim" / "gdp" / "wang_sun_zenodo_7898409_epsg6933"
CHECK_DIR = ROOT / "outputs" / "checks"

TARGET_CRS = CRS.from_epsg(6933)
NODATA_FLOAT = -9999.0

SCENARIOS = {
    "ssp126": {"gdp_ssp": "SSP1", "gdp_suffix": "ssp1", "lulc_prefix": "ssp1_26"},
    "ssp245": {"gdp_ssp": "SSP2", "gdp_suffix": "ssp2", "lulc_prefix": "ssp2_45"},
    "ssp370": {"gdp_ssp": "SSP3", "gdp_suffix": "ssp3", "lulc_prefix": "ssp3_70"},
    "ssp585": {"gdp_ssp": "SSP5", "gdp_suffix": "ssp5", "lulc_prefix": "ssp5_85"},
}

LULC_CLASS = {
    1: "cropland",
    2: "forest",
    3: "grassland",
    4: "urban_rural_industrial_mining_residential",
    5: "barren",
    6: "water",
}

SNAPSHOT_YEARS = [2030, 2050, 2070, 2100]


def template_meta() -> tuple[dict, np.ndarray, float]:
    with rasterio.open(TEMPLATE) as src:
        profile = src.profile.copy()
        mask = src.read(1) == 1
        transform = src.transform
    profile.update(crs=TARGET_CRS)
    pixel_area_km2 = abs(transform.a * transform.e) / 1_000_000.0
    return profile, mask, pixel_area_km2


def reproject_to_template(src_path: Path, dst_dtype: str, resampling: Resampling) -> tuple[np.ndarray, dict]:
    profile, _, _ = template_meta()
    dst = np.zeros((profile["height"], profile["width"]), dtype=dst_dtype)
    with rasterio.open(src_path) as src:
        src_crs = src.crs
        # The GDP source advertises WGS84 with axis labels in latitude/longitude,
        # but its affine transform is standard lon/lat. EPSG:4326 is the intended
        # grid CRS for raster reprojection.
        if src_path.name.lower().startswith("gdp"):
            src_crs = CRS.from_epsg(4326)
        reproject(
            source=rasterio.band(src, 1),
            destination=dst,
            src_transform=src.transform,
            src_crs=src_crs,
            src_nodata=src.nodata,
            dst_transform=profile["transform"],
            dst_crs=TARGET_CRS,
            dst_nodata=0 if np.issubdtype(np.dtype(dst_dtype), np.integer) else NODATA_FLOAT,
            resampling=resampling,
        )
    return dst, profile


def write_raster(path: Path, arr: np.ndarray, profile: dict, nodata, dtype: str) -> None:
    out_profile = profile.copy()
    out_profile.update(
        driver="GTiff",
        count=1,
        dtype=dtype,
        nodata=nodata,
        compress="deflate",
        tiled=True,
        blockxsize=256,
        blockysize=256,
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    with rasterio.open(path, "w", **out_profile) as dst:
        dst.write(arr.astype(dtype), 1)


def process_lulc(profile: dict, study_mask: np.ndarray, pixel_area_km2: float) -> list[dict]:
    rows: list[dict] = []
    LULC_OUT_DIR.mkdir(parents=True, exist_ok=True)

    sources: list[tuple[str, int, Path]] = [("history2020", 2020, LULC_SRC_DIR / "history_2020.tif")]
    for target_ssp, meta in SCENARIOS.items():
        for year in SNAPSHOT_YEARS:
            sources.append((target_ssp, year, LULC_SRC_DIR / f"{meta['lulc_prefix']}_{year}.tif"))

    for target_ssp, year, src_path in sources:
        arr, _ = reproject_to_template(src_path, "uint8", Resampling.nearest)
        arr = np.where(study_mask, arr, 0).astype("uint8")

        out_lulc = LULC_OUT_DIR / f"future_lulc_{target_ssp}_{year}_epsg6933_1km.tif"
        out_grass = LULC_OUT_DIR / f"future_lulc_grassland_binary_{target_ssp}_{year}_epsg6933_1km.tif"
        out_urban = LULC_OUT_DIR / f"future_lulc_urban_binary_{target_ssp}_{year}_epsg6933_1km.tif"
        write_raster(out_lulc, arr, profile, 0, "uint8")
        write_raster(out_grass, np.where(arr == 3, 1, 0).astype("uint8"), profile, 0, "uint8")
        write_raster(out_urban, np.where(arr == 4, 1, 0).astype("uint8"), profile, 0, "uint8")

        valid = study_mask & (arr > 0)
        rec = {
            "target_ssp": target_ssp,
            "year": year,
            "source_file": str(src_path.relative_to(ROOT)),
            "aligned_lulc": str(out_lulc.relative_to(ROOT)),
            "grassland_binary": str(out_grass.relative_to(ROOT)),
            "urban_binary_sedac_replacement": str(out_urban.relative_to(ROOT)),
            "valid_area_km2": round(float(valid.sum() * pixel_area_km2), 3),
        }
        for code, label in LULC_CLASS.items():
            area = float(((arr == code) & study_mask).sum() * pixel_area_km2)
            rec[f"{label}_area_km2"] = round(area, 3)
            rec[f"{label}_share"] = round(area / rec["valid_area_km2"], 6) if rec["valid_area_km2"] else None
        rows.append(rec)
    return rows


def process_gdp(profile: dict, study_mask: np.ndarray, pixel_area_km2: float) -> list[dict]:
    rows: list[dict] = []
    GDP_OUT_DIR.mkdir(parents=True, exist_ok=True)

    for target_ssp, meta in SCENARIOS.items():
        for year in SNAPSHOT_YEARS:
            src_path = GDP_SRC_DIR / meta["gdp_ssp"] / f"GDP{year}_{meta['gdp_suffix']}.tif"
            arr, _ = reproject_to_template(src_path, "float32", Resampling.bilinear)
            arr = np.where(study_mask & np.isfinite(arr) & (arr != NODATA_FLOAT), arr, np.nan).astype("float32")

            out_path = GDP_OUT_DIR / f"future_gdp_{target_ssp}_{year}_epsg6933_1km_proxy.tif"
            write_raster(out_path, np.where(np.isfinite(arr), arr, NODATA_FLOAT), profile, NODATA_FLOAT, "float32")

            valid = np.isfinite(arr)
            rows.append(
                {
                    "target_ssp": target_ssp,
                    "year": year,
                    "source_file": str(src_path.relative_to(ROOT)),
                    "aligned_gdp_proxy": str(out_path.relative_to(ROOT)),
                    "valid_area_km2": round(float((valid & study_mask).sum() * pixel_area_km2), 3),
                    "gdp_proxy_sum": round(float(np.nansum(arr)), 3),
                    "gdp_proxy_mean": round(float(np.nanmean(arr)), 6),
                    "gdp_proxy_p50": round(float(np.nanpercentile(arr, 50)), 6),
                    "gdp_proxy_p95": round(float(np.nanpercentile(arr, 95)), 6),
                }
            )
    return rows


def write_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = sorted({k for r in rows for k in r})
    with path.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def write_report(lulc_rows: list[dict], gdp_rows: list[dict]) -> None:
    report = CHECK_DIR / "phase8_future_lulc_gdp_covariates_report.md"
    lines = [
        "# Phase 8 future LULC/GDP covariate bridge",
        "",
        "## What this step completed",
        "",
        "- Extracted the newly downloaded GDP and LULC archives into `data_interim`.",
        "- Reprojected SSP126/245/370/585 snapshot years 2030, 2050, 2070 and 2100 onto the project 1 km EPSG:6933 template.",
        "- Extracted LULC class 3 as future grassland area and class 4 as the SEDAC urban-expansion replacement covariate.",
        "- Built GDP template rasters as socioeconomic pressure covariates for future livestock activity scenarios.",
        "",
        "## Important interpretation boundary",
        "",
        "The GDP rasters are aligned pressure covariates, not conservative GDP accounting rasters. Their `gdp_proxy_sum` is useful for scenario comparison and model inputs, but final economic totals should be reported only after a conservative aggregation method is chosen.",
        "",
        "The LULC class mapping follows the dataset ReadMe: 1 cropland, 2 forest, 3 grassland, 4 urban/rural/industrial/mining/residential, 5 barren, 6 water. Because SEDAC is dropped, class 4 is now the documented urban-pressure replacement.",
        "",
        "## Quick check",
        "",
        f"- LULC rows: {len(lulc_rows)}",
        f"- GDP rows: {len(gdp_rows)}",
    ]

    for target_ssp in SCENARIOS:
        subset = [r for r in lulc_rows if r["target_ssp"] == target_ssp]
        if not subset:
            continue
        first = next(r for r in subset if r["year"] == 2030)
        last = next(r for r in subset if r["year"] == 2100)
        lines.append(
            f"- {target_ssp}: grassland area {first['grassland_area_km2']:.0f} km2 in 2030 -> {last['grassland_area_km2']:.0f} km2 in 2100; "
            f"urban replacement area {first['urban_rural_industrial_mining_residential_area_km2']:.0f} km2 -> {last['urban_rural_industrial_mining_residential_area_km2']:.0f} km2."
        )

    report.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    profile, study_mask, pixel_area_km2 = template_meta()
    profile.update(crs=TARGET_CRS)

    lulc_rows = process_lulc(profile, study_mask, pixel_area_km2)
    gdp_rows = process_gdp(profile, study_mask, pixel_area_km2)

    CHECK_DIR.mkdir(parents=True, exist_ok=True)
    write_csv(CHECK_DIR / "phase8_future_lulc_grass_urban_area_summary.csv", lulc_rows)
    write_csv(CHECK_DIR / "phase8_future_gdp_covariate_summary.csv", gdp_rows)

    combined = []
    for lrow in lulc_rows:
        grow = next(
            (
                r
                for r in gdp_rows
                if r["target_ssp"] == lrow["target_ssp"] and r["year"] == lrow["year"]
            ),
            None,
        )
        if grow is None:
            continue
        combined.append(
            {
                "target_ssp": lrow["target_ssp"],
                "year": lrow["year"],
                "grassland_area_km2": lrow["grassland_area_km2"],
                "urban_replacement_area_km2": lrow[
                    "urban_rural_industrial_mining_residential_area_km2"
                ],
                "gdp_proxy_sum": grow["gdp_proxy_sum"],
                "gdp_proxy_mean": grow["gdp_proxy_mean"],
                "grassland_binary": lrow["grassland_binary"],
                "urban_binary_sedac_replacement": lrow["urban_binary_sedac_replacement"],
                "aligned_gdp_proxy": grow["aligned_gdp_proxy"],
            }
        )
    write_csv(CHECK_DIR / "phase8_future_livestock_activity_covariate_bridge.csv", combined)
    write_report(lulc_rows, gdp_rows)

    print(CHECK_DIR / "phase8_future_lulc_gdp_covariates_report.md")
    print(CHECK_DIR / "phase8_future_livestock_activity_covariate_bridge.csv")


if __name__ == "__main__":
    main()
