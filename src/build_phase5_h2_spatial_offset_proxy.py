from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pandas as pd
import rasterio


ROOT = Path(__file__).resolve().parents[1]
ASCII_ROOT = Path(os.environ.get("NETC_ASCII_ROOT", ROOT))
READ_ROOT = ASCII_ROOT if ASCII_ROOT.exists() else ROOT

PROJ_DATA = ROOT / ".python_packages" / "rasterio" / "proj_data"
if PROJ_DATA.exists():
    os.environ.setdefault("PROJ_LIB", str(PROJ_DATA))
    os.environ.setdefault("PROJ_DATA", str(PROJ_DATA))

DELTA_DIR = ROOT / "data_processed" / "grass_carbon" / "full_raster_delta_cgrass_proxy"
LOSS_DIR = ROOT / "data_processed" / "grazing_loss" / "historical_empirical"
GRASS_DIR = (
    ROOT
    / "data_interim"
    / "landcover"
    / "mcd12q1_grassland_1km_epsg6933"
    / "main_lc_type1_grass"
    / "fraction"
)
OUT_DIR = ROOT / "data_processed" / "grazing_loss" / "h2_spatial_offset_proxy"
CHECK_DIR = ROOT / "outputs" / "checks"
SUMMARY_PATH = CHECK_DIR / "phase5_h2_spatial_offset_proxy_summary.csv"
REPORT_PATH = CHECK_DIR / "phase5_h2_spatial_offset_proxy_report.md"
NODATA_FLOAT = -9999.0
NODATA_BYTE = 255

DEPTHS = {
    "topsoil_0_30cm": "cgrazing_loss_topsoil_0_30cm_{year}_empirical_class_mean_kgC_m2.tif",
    "one_meter_0_100cm": "cgrazing_loss_one_meter_0_100cm_{year}_empirical_class_mean_kgC_m2.tif",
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


def grass_path(year: int) -> Path:
    return GRASS_DIR / f"mcd12q1_main_lc_type1_grass_fraction_{year}_epsg6933_1km.tif"


def delta_path(year: int) -> Path:
    return DELTA_DIR / f"delta_cgrass_dynamic_fbnpp_proxy_{year}_kgC_m2.tif"


def loss_path(depth: str, year: int) -> Path:
    return LOSS_DIR / DEPTHS[depth].format(year=year)


def float_profile(profile: dict) -> dict:
    out = profile.copy()
    out.update(dtype="float32", nodata=NODATA_FLOAT, compress="deflate", predictor=2, count=1)
    return out


def byte_profile(profile: dict) -> dict:
    out = profile.copy()
    out.update(dtype="uint8", nodata=NODATA_BYTE, compress="deflate", count=1)
    return out


def write_float(path: Path, arr: np.ndarray, profile: dict) -> None:
    out = np.where(np.isfinite(arr), arr, NODATA_FLOAT).astype("float32")
    with rasterio.open(path, "w", **float_profile(profile)) as dst:
        dst.write(out, 1)


def write_byte(path: Path, arr: np.ndarray, profile: dict) -> None:
    out = np.where(np.isfinite(arr), arr, NODATA_BYTE).astype("uint8")
    with rasterio.open(path, "w", **byte_profile(profile)) as dst:
        dst.write(out, 1)


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    CHECK_DIR.mkdir(parents=True, exist_ok=True)
    rows = []

    for year in range(2001, 2025):
        delta, profile = read_float(delta_path(year))
        grass, _ = read_float(grass_path(year))
        pixel_area_m2 = abs(profile["transform"].a * profile["transform"].e)
        area_m2 = np.where(np.isfinite(grass) & (grass > 0), grass * pixel_area_m2, np.nan)
        positive_gain = np.isfinite(delta) & (delta > 0) & np.isfinite(area_m2)

        for depth in DEPTHS:
            loss, _ = read_float(loss_path(depth, year))
            valid = positive_gain & np.isfinite(loss)
            exceed = valid & (loss > delta)
            ratio = np.divide(loss, delta, out=np.full_like(loss, np.nan, dtype="float32"), where=valid & (delta > 0))
            exceed_class = np.full(delta.shape, np.nan, dtype="float32")
            exceed_class[valid & ~exceed] = 0
            exceed_class[exceed] = 1

            ratio_path = OUT_DIR / f"h2_loss_to_delta_cgrass_ratio_{depth}_{year}_dynamic_proxy.tif"
            exceed_path = OUT_DIR / f"h2_loss_exceeds_delta_cgrass_{depth}_{year}_dynamic_proxy.tif"
            write_float(ratio_path, ratio, profile)
            write_byte(exceed_path, exceed_class, profile)

            rows.append(
                {
                    "year": year,
                    "depth": depth,
                    "positive_delta_area_km2": float(np.nansum(area_m2[positive_gain]) / 1e6),
                    "exceed_area_km2": float(np.nansum(area_m2[exceed]) / 1e6),
                    "exceed_share_of_positive_delta_area": float(
                        np.nansum(area_m2[exceed]) / np.nansum(area_m2[positive_gain])
                    )
                    if np.nansum(area_m2[positive_gain]) > 0
                    else np.nan,
                    "positive_delta_total_MtC": float(np.nansum(delta[valid] * area_m2[valid]) / 1e9),
                    "loss_on_positive_delta_pixels_MtC": float(np.nansum(loss[valid] * area_m2[valid]) / 1e9),
                    "loss_to_positive_delta_total_ratio": float(
                        np.nansum(loss[valid] * area_m2[valid]) / np.nansum(delta[valid] * area_m2[valid])
                    )
                    if np.nansum(delta[valid] * area_m2[valid]) > 0
                    else np.nan,
                    "median_pixel_ratio_loss_to_delta": float(np.nanmedian(ratio[valid])) if np.any(valid) else np.nan,
                }
            )

    summary = pd.DataFrame(rows)
    summary.to_csv(SUMMARY_PATH, index=False, encoding="utf-8-sig")
    final_rows = summary[summary["year"] == 2024].copy()
    top = final_rows[final_rows["depth"] == "topsoil_0_30cm"].iloc[0]
    meter = final_rows[final_rows["depth"] == "one_meter_0_100cm"].iloc[0]

    lines = [
        "# Phase 5.4 H2 spatial offset proxy",
        "",
        "This compares annual empirical grazing SOC loss rasters with the full-raster dynamic-fBNPP Delta Cgrass proxy. It is a spatial screening product, not final NetC.",
        "",
        "## 2024 screening result",
        "",
        "| depth | exceed area km2 | exceed share of positive-gain area | loss/gain total ratio on positive-gain pixels |",
        "|---|---:|---:|---:|",
        f"| 0-30 cm | {top['exceed_area_km2']:.0f} | {top['exceed_share_of_positive_delta_area']:.3f} | {top['loss_to_positive_delta_total_ratio']:.2f} |",
        f"| 0-100 cm | {meter['exceed_area_km2']:.0f} | {meter['exceed_share_of_positive_delta_area']:.3f} | {meter['loss_to_positive_delta_total_ratio']:.2f} |",
        "",
        "## Outputs",
        "",
        f"- `{OUT_DIR.relative_to(ROOT)}/h2_loss_exceeds_delta_cgrass_<depth>_<year>_dynamic_proxy.tif`",
        f"- `{OUT_DIR.relative_to(ROOT)}/h2_loss_to_delta_cgrass_ratio_<depth>_<year>_dynamic_proxy.tif`",
        f"- `{SUMMARY_PATH.relative_to(ROOT)}`",
        "",
        "## Guardrail",
        "",
        "Only pixels with positive Delta Cgrass proxy are tested for offset. Dynamic fBNPP, vegetation residence time and grazing response are working-prior/empirical layers; H3 livestock emissions and uncertainty propagation are not included.",
    ]
    REPORT_PATH.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(SUMMARY_PATH)
    print(REPORT_PATH)


if __name__ == "__main__":
    main()
