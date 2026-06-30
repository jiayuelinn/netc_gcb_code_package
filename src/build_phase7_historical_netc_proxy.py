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
NEAR_BALANCE_THRESHOLD_KGCO2E_M2 = 0.01

DELTA_DIR = ROOT / "data_processed" / "grass_carbon" / "full_raster_delta_cgrass_proxy"
LOSS_DIR = ROOT / "data_processed" / "grazing_loss" / "historical_empirical"
EMISSION_DIR = ROOT / "data_processed" / "emissions" / "spatial_livestock_emissions"
OUT_DIR = ROOT / "data_processed" / "netc" / "historical_proxy"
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


def write_float(path: Path, arr: np.ndarray, profile: dict) -> None:
    out_profile = profile.copy()
    out_profile.update(dtype="float32", nodata=NODATA_FLOAT, compress="deflate", predictor=2, count=1)
    out = np.where(np.isfinite(arr), arr, NODATA_FLOAT).astype("float32")
    path.parent.mkdir(parents=True, exist_ok=True)
    with rasterio.open(path, "w", **out_profile) as dst:
        dst.write(out, 1)


def write_byte(path: Path, arr: np.ndarray, profile: dict) -> None:
    out_profile = profile.copy()
    out_profile.update(dtype="uint8", nodata=NODATA_BYTE, compress="deflate", count=1)
    out = np.where(np.isfinite(arr), arr, NODATA_BYTE).astype("uint8")
    path.parent.mkdir(parents=True, exist_ok=True)
    with rasterio.open(path, "w", **out_profile) as dst:
        dst.write(out, 1)


def classify_netc(netc: np.ndarray, valid: np.ndarray) -> np.ndarray:
    out = np.full(netc.shape, np.nan, dtype="float64")
    out[valid & (netc < -NEAR_BALANCE_THRESHOLD_KGCO2E_M2)] = 1
    out[valid & (np.abs(netc) <= NEAR_BALANCE_THRESHOLD_KGCO2E_M2)] = 2
    out[valid & (netc > NEAR_BALANCE_THRESHOLD_KGCO2E_M2)] = 3
    return out


def linear_slope(years: np.ndarray, values: np.ndarray) -> float:
    valid = np.isfinite(values)
    if valid.sum() < 2:
        return np.nan
    x = years[valid].astype("float64")
    y = values[valid].astype("float64")
    return float(np.polyfit(x, y, 1)[0])


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    CHECK_DIR.mkdir(parents=True, exist_ok=True)
    rows: list[dict[str, float | int | str]] = []
    stack_sum: dict[str, np.ndarray] = {}
    stack_count: dict[str, np.ndarray] = {}
    base_profile: dict | None = None

    for year in YEARS:
        delta, profile = read_float(DELTA_DIR / f"delta_cgrass_dynamic_fbnpp_proxy_{year}_kgC_m2.tif")
        base_profile = profile
        loss_by_depth = {
            depth: read_float(LOSS_DIR / filename.format(year=year))[0]
            for depth, filename in DEPTHS.items()
        }
        emission, _ = read_float(EMISSION_DIR / f"livestock_emissions_total_ar6_{year}_kgCO2e_m2_grass.tif")
        grass, _ = read_float(GRASS_DIR / f"mcd12q1_main_lc_type1_grass_fraction_{year}_epsg6933_1km.tif")
        pixel_area_m2 = abs(profile["transform"].a * profile["transform"].e)
        area_m2 = np.where(np.isfinite(grass) & (grass > 0), grass * pixel_area_m2, np.nan)
        valid_base = np.isfinite(area_m2) & np.isfinite(delta) & np.isfinite(emission)
        delta_co2e = delta * C_TO_CO2

        for depth, loss in loss_by_depth.items():
            loss_co2e = loss * C_TO_CO2
            valid = valid_base & np.isfinite(loss_co2e)
            netc = np.full(delta.shape, np.nan, dtype="float64")
            netc[valid] = delta_co2e[valid] - loss_co2e[valid] - emission[valid]
            netc_class = classify_netc(netc, valid)
            write_float(OUT_DIR / f"netc_historical_dynamic_proxy_{depth}_{year}_kgCO2e_m2_grass.tif", netc, profile)
            write_byte(OUT_DIR / f"netc_class_deficit_balance_surplus_{depth}_{year}_dynamic_proxy.tif", netc_class, profile)

            if depth not in stack_sum:
                stack_sum[depth] = np.zeros(delta.shape, dtype="float64")
                stack_count[depth] = np.zeros(delta.shape, dtype="float64")
            stack_sum[depth][valid] += netc[valid]
            stack_count[depth][valid] += 1

            total_area = float(np.nansum(area_m2[valid]) / 1e6)
            deficit = valid & (netc_class == 1)
            balance = valid & (netc_class == 2)
            surplus = valid & (netc_class == 3)
            rows.append(
                {
                    "year": year,
                    "depth": depth,
                    "valid_grass_area_km2": total_area,
                    "delta_cgrass_total_MtCO2e": float(np.nansum(delta_co2e[valid] * area_m2[valid]) / 1e9),
                    "cgrazing_loss_total_MtCO2e": float(np.nansum(loss_co2e[valid] * area_m2[valid]) / 1e9),
                    "clivestock_total_MtCO2e": float(np.nansum(emission[valid] * area_m2[valid]) / 1e9),
                    "netc_total_MtCO2e": float(np.nansum(netc[valid] * area_m2[valid]) / 1e9),
                    "netc_area_weighted_mean_kgCO2e_m2": float(
                        np.nansum(netc[valid] * area_m2[valid]) / np.nansum(area_m2[valid])
                    ),
                    "carbon_deficit_area_km2": float(np.nansum(area_m2[deficit]) / 1e6),
                    "near_balance_area_km2": float(np.nansum(area_m2[balance]) / 1e6),
                    "carbon_surplus_area_km2": float(np.nansum(area_m2[surplus]) / 1e6),
                    "carbon_deficit_share": float(np.nansum(area_m2[deficit]) / np.nansum(area_m2[valid])),
                    "carbon_surplus_share": float(np.nansum(area_m2[surplus]) / np.nansum(area_m2[valid])),
                }
            )

    if base_profile is None:
        raise RuntimeError("No rasters processed")

    summary = pd.DataFrame(rows)
    summary_path = CHECK_DIR / "phase7_historical_netc_proxy_summary_2001_2024.csv"
    summary.to_csv(summary_path, index=False, encoding="utf-8-sig")

    trend_rows = []
    years_arr = np.asarray(list(YEARS), dtype="float64")
    for depth in DEPTHS:
        depth_summary = summary[summary["depth"] == depth].sort_values("year")
        trend_rows.append(
            {
                "depth": depth,
                "netc_total_slope_MtCO2e_per_year": linear_slope(
                    years_arr, depth_summary["netc_total_MtCO2e"].to_numpy(dtype="float64")
                ),
                "deficit_share_slope_per_year": linear_slope(
                    years_arr, depth_summary["carbon_deficit_share"].to_numpy(dtype="float64")
                ),
                "mean_netc_total_MtCO2e": float(depth_summary["netc_total_MtCO2e"].mean()),
                "mean_deficit_share": float(depth_summary["carbon_deficit_share"].mean()),
            }
        )
        mean_netc = np.divide(
            stack_sum[depth],
            stack_count[depth],
            out=np.full(stack_sum[depth].shape, np.nan, dtype="float64"),
            where=stack_count[depth] > 0,
        )
        write_float(OUT_DIR / f"netc_historical_dynamic_proxy_{depth}_mean_2001_2024_kgCO2e_m2_grass.tif", mean_netc, base_profile)
        mean_class = classify_netc(mean_netc, np.isfinite(mean_netc))
        write_byte(OUT_DIR / f"netc_class_deficit_balance_surplus_{depth}_mean_2001_2024_dynamic_proxy.tif", mean_class, base_profile)

    trend = pd.DataFrame(trend_rows)
    trend_path = CHECK_DIR / "phase7_historical_netc_proxy_trend_2001_2024.csv"
    trend.to_csv(trend_path, index=False, encoding="utf-8-sig")

    latest_top = summary[(summary["year"] == 2024) & (summary["depth"] == "topsoil_0_30cm")].iloc[0]
    latest_meter = summary[(summary["year"] == 2024) & (summary["depth"] == "one_meter_0_100cm")].iloc[0]
    top_trend = trend[trend["depth"] == "topsoil_0_30cm"].iloc[0]
    meter_trend = trend[trend["depth"] == "one_meter_0_100cm"].iloc[0]
    lines = [
        "# Phase 7.1 historical NetC proxy",
        "",
        "This combines Delta Cgrass, empirical Cgrazing_loss and spatialized livestock CH4/N2O emissions on a common kgCO2e m-2 grassland yr-1 basis.",
        "",
        "NetC convention: positive values indicate net grassland-climate benefit proxy; negative values indicate carbon deficit after H2 and H3 offsets.",
        "",
        "## 2024 result",
        "",
        "| depth | NetC total MtCO2e | deficit share | surplus share |",
        "|---|---:|---:|---:|",
        f"| 0-30 cm | {latest_top['netc_total_MtCO2e']:.1f} | {latest_top['carbon_deficit_share']:.3f} | {latest_top['carbon_surplus_share']:.3f} |",
        f"| 0-100 cm | {latest_meter['netc_total_MtCO2e']:.1f} | {latest_meter['carbon_deficit_share']:.3f} | {latest_meter['carbon_surplus_share']:.3f} |",
        "",
        "## Total trend",
        "",
        f"- 0-30 cm NetC slope: {top_trend['netc_total_slope_MtCO2e_per_year']:.2f} MtCO2e yr-2",
        f"- 0-100 cm NetC slope: {meter_trend['netc_total_slope_MtCO2e_per_year']:.2f} MtCO2e yr-2",
        "",
        "## Outputs",
        "",
        f"- `{OUT_DIR.relative_to(ROOT)}/netc_historical_dynamic_proxy_<depth>_<year>_kgCO2e_m2_grass.tif`",
        f"- `{OUT_DIR.relative_to(ROOT)}/netc_class_deficit_balance_surplus_<depth>_<year>_dynamic_proxy.tif`",
        f"- `{OUT_DIR.relative_to(ROOT)}/netc_historical_dynamic_proxy_<depth>_mean_2001_2024_kgCO2e_m2_grass.tif`",
        f"- `{summary_path.relative_to(ROOT)}`",
        f"- `{trend_path.relative_to(ROOT)}`",
        "",
        "## Guardrail",
        "",
        "This is still a proxy layer: H1 fBNPP/turnover, H2 empirical grazing response and H3 GLW-based emission spatialization all need uncertainty propagation before final inference.",
    ]
    report_path = CHECK_DIR / "phase7_historical_netc_proxy_report.md"
    report_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(summary_path)
    print(trend_path)
    print(report_path)


if __name__ == "__main__":
    main()
