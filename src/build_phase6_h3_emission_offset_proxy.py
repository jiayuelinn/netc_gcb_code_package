from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pandas as pd
import rasterio


ROOT = Path(__file__).resolve().parents[1]
PROJ_DATA = ROOT / ".python_packages" / "rasterio" / "proj_data"
if PROJ_DATA.exists():
    os.environ.setdefault("PROJ_LIB", str(PROJ_DATA))
    os.environ.setdefault("PROJ_DATA", str(PROJ_DATA))

YEARS = range(2001, 2025)
C_TO_CO2 = 44.0 / 12.0
NODATA_FLOAT = -9999.0
NODATA_BYTE = 255

DELTA_DIR = ROOT / "data_processed" / "grass_carbon" / "full_raster_delta_cgrass_proxy"
LOSS_DIR = ROOT / "data_processed" / "grazing_loss" / "historical_empirical"
EMISSION_DIR = ROOT / "data_processed" / "emissions" / "spatial_livestock_emissions"
OUT_DIR = ROOT / "data_processed" / "emissions" / "h3_offset_proxy"
CHECK_DIR = ROOT / "outputs" / "checks"
GRASS_DIR = (
    ROOT
    / "data_interim"
    / "landcover"
    / "mcd12q1_grassland_1km_epsg6933"
    / "main_lc_type1_grass"
    / "fraction"
)
DEPTHS = {
    "topsoil_0_30cm": "cgrazing_loss_topsoil_0_30cm_{year}_empirical_class_mean_kgC_m2.tif",
    "one_meter_0_100cm": "cgrazing_loss_one_meter_0_100cm_{year}_empirical_class_mean_kgC_m2.tif",
}


def read_float(path: Path) -> tuple[np.ndarray, dict]:
    with rasterio.open(path) as src:
        arr = src.read(1).astype("float64")
        profile = src.profile.copy()
        nodata = src.nodata
    if nodata is not None:
        arr[arr == nodata] = np.nan
    arr[~np.isfinite(arr)] = np.nan
    return arr, profile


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
    path.parent.mkdir(parents=True, exist_ok=True)
    with rasterio.open(path, "w", **float_profile(profile)) as dst:
        dst.write(out, 1)


def write_byte(path: Path, arr: np.ndarray, profile: dict) -> None:
    out = np.where(np.isfinite(arr), arr, NODATA_BYTE).astype("uint8")
    path.parent.mkdir(parents=True, exist_ok=True)
    with rasterio.open(path, "w", **byte_profile(profile)) as dst:
        dst.write(out, 1)


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    CHECK_DIR.mkdir(parents=True, exist_ok=True)
    rows: list[dict[str, float | int | str]] = []

    for year in YEARS:
        delta, profile = read_float(DELTA_DIR / f"delta_cgrass_dynamic_fbnpp_proxy_{year}_kgC_m2.tif")
        emission, _ = read_float(EMISSION_DIR / f"livestock_emissions_total_ar6_{year}_kgCO2e_m2_grass.tif")
        grass, _ = read_float(GRASS_DIR / f"mcd12q1_main_lc_type1_grass_fraction_{year}_epsg6933_1km.tif")
        pixel_area_m2 = abs(profile["transform"].a * profile["transform"].e)
        area_m2 = np.where(np.isfinite(grass) & (grass > 0), grass * pixel_area_m2, np.nan)
        delta_co2e = delta * C_TO_CO2
        positive_gain = np.isfinite(delta_co2e) & (delta_co2e > 0) & np.isfinite(emission) & np.isfinite(area_m2)
        h3_ratio = np.divide(
            emission,
            delta_co2e,
            out=np.full(delta.shape, np.nan, dtype="float64"),
            where=positive_gain,
        )
        h3_only_exceeds = np.full(delta.shape, np.nan, dtype="float64")
        h3_only_exceeds[positive_gain & (emission <= delta_co2e)] = 0
        h3_only_exceeds[positive_gain & (emission > delta_co2e)] = 1
        write_float(OUT_DIR / f"h3_clivestock_to_delta_cgrass_ratio_{year}_dynamic_proxy.tif", h3_ratio, profile)
        write_byte(OUT_DIR / f"h3_clivestock_exceeds_delta_cgrass_{year}_dynamic_proxy.tif", h3_only_exceeds, profile)

        for depth, loss_name in DEPTHS.items():
            loss, _ = read_float(LOSS_DIR / loss_name.format(year=year))
            loss_co2e = loss * C_TO_CO2
            valid = positive_gain & np.isfinite(loss_co2e)
            combined = loss_co2e + emission
            combined_ratio = np.divide(
                combined,
                delta_co2e,
                out=np.full(delta.shape, np.nan, dtype="float64"),
                where=valid,
            )
            total_deficit = valid & (combined > delta_co2e)
            emission_dominant_deficit = total_deficit & (emission > loss_co2e)
            dominant = np.full(delta.shape, np.nan, dtype="float64")
            dominant[valid & ~emission_dominant_deficit] = 0
            dominant[emission_dominant_deficit] = 1
            write_float(
                OUT_DIR / f"h2_h3_combined_to_delta_cgrass_ratio_{depth}_{year}_dynamic_proxy.tif",
                combined_ratio,
                profile,
            )
            write_byte(
                OUT_DIR / f"h3_emission_dominant_deficit_{depth}_{year}_dynamic_proxy.tif",
                dominant,
                profile,
            )

            positive_area = float(np.nansum(area_m2[valid]) / 1e6)
            delta_total = float(np.nansum(delta_co2e[valid] * area_m2[valid]) / 1e9)
            emission_total = float(np.nansum(emission[valid] * area_m2[valid]) / 1e9)
            loss_total = float(np.nansum(loss_co2e[valid] * area_m2[valid]) / 1e9)
            rows.append(
                {
                    "year": year,
                    "depth": depth,
                    "positive_delta_area_km2": positive_area,
                    "positive_delta_total_MtCO2e": delta_total,
                    "clivestock_on_positive_delta_MtCO2e": emission_total,
                    "cgrazing_loss_on_positive_delta_MtCO2e": loss_total,
                    "clivestock_to_positive_delta_total_ratio": emission_total / delta_total if delta_total > 0 else np.nan,
                    "h2_h3_to_positive_delta_total_ratio": (loss_total + emission_total) / delta_total if delta_total > 0 else np.nan,
                    "h3_only_exceed_area_km2": float(np.nansum(area_m2[positive_gain & (emission > delta_co2e)]) / 1e6),
                    "h3_only_exceed_share_of_positive_delta_area": float(
                        np.nansum(area_m2[positive_gain & (emission > delta_co2e)]) / np.nansum(area_m2[positive_gain])
                    )
                    if np.nansum(area_m2[positive_gain]) > 0
                    else np.nan,
                    "emission_dominant_deficit_area_km2": float(np.nansum(area_m2[emission_dominant_deficit]) / 1e6),
                    "emission_dominant_deficit_share_of_positive_delta_area": float(
                        np.nansum(area_m2[emission_dominant_deficit]) / np.nansum(area_m2[valid])
                    )
                    if np.nansum(area_m2[valid]) > 0
                    else np.nan,
                    "median_pixel_clivestock_to_delta_ratio": float(np.nanmedian(h3_ratio[positive_gain]))
                    if np.any(positive_gain)
                    else np.nan,
                    "median_pixel_h2_h3_to_delta_ratio": float(np.nanmedian(combined_ratio[valid]))
                    if np.any(valid)
                    else np.nan,
                }
            )

    summary = pd.DataFrame(rows)
    summary_path = CHECK_DIR / "phase6_h3_emission_offset_proxy_summary_2001_2024.csv"
    summary.to_csv(summary_path, index=False, encoding="utf-8-sig")
    last_top = summary[(summary["year"] == 2024) & (summary["depth"] == "topsoil_0_30cm")].iloc[0]
    last_meter = summary[(summary["year"] == 2024) & (summary["depth"] == "one_meter_0_100cm")].iloc[0]
    lines = [
        "# Phase 6.4 H3 livestock-emission offset proxy",
        "",
        "This compares spatialized livestock CH4/N2O CO2e emissions with positive Delta Cgrass and the H2 grazing-loss proxy on the same grassland-area basis.",
        "",
        "## 2024 screening result",
        "",
        "| depth | Clivestock / positive Delta Cgrass | (H2 + H3) / positive Delta Cgrass | emission-dominant deficit area km2 |",
        "|---|---:|---:|---:|",
        f"| 0-30 cm | {last_top['clivestock_to_positive_delta_total_ratio']:.2f} | {last_top['h2_h3_to_positive_delta_total_ratio']:.2f} | {last_top['emission_dominant_deficit_area_km2']:.0f} |",
        f"| 0-100 cm | {last_meter['clivestock_to_positive_delta_total_ratio']:.2f} | {last_meter['h2_h3_to_positive_delta_total_ratio']:.2f} | {last_meter['emission_dominant_deficit_area_km2']:.0f} |",
        "",
        "## Outputs",
        "",
        f"- `{OUT_DIR.relative_to(ROOT)}/h3_clivestock_to_delta_cgrass_ratio_<year>_dynamic_proxy.tif`",
        f"- `{OUT_DIR.relative_to(ROOT)}/h2_h3_combined_to_delta_cgrass_ratio_<depth>_<year>_dynamic_proxy.tif`",
        f"- `{OUT_DIR.relative_to(ROOT)}/h3_emission_dominant_deficit_<depth>_<year>_dynamic_proxy.tif`",
        f"- `{summary_path.relative_to(ROOT)}`",
        "",
        "## Guardrail",
        "",
        "This is an H3 screening layer. Emission-dominant deficit means livestock emissions exceed grazing SOC loss in pixels where H2+H3 already offsets positive Delta Cgrass; it does not imply emissions are the only loss process.",
    ]
    report_path = CHECK_DIR / "phase6_h3_emission_offset_proxy_report.md"
    report_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(summary_path)
    print(report_path)


if __name__ == "__main__":
    main()
