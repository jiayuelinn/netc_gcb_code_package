from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pandas as pd

PROJ_DATA = Path(".python_packages/rasterio/proj_data").resolve()
if PROJ_DATA.exists():
    os.environ.setdefault("PROJ_LIB", str(PROJ_DATA))
    os.environ.setdefault("PROJ_DATA", str(PROJ_DATA))

import rasterio


ROOT = Path(__file__).resolve().parents[1]
SCS_DIR = ROOT / "data_processed" / "soil" / "soilgrids_depth_aggregates_1km_epsg6933" / "scs_derived"
GRASS_FRACTION_2020 = (
    ROOT
    / "data_interim"
    / "landcover"
    / "mcd12q1_grassland_1km_epsg6933"
    / "main_lc_type1_grass"
    / "fraction"
    / "mcd12q1_main_lc_type1_grass_fraction_2020_epsg6933_1km.tif"
)
OUT_DIR = ROOT / "outputs" / "checks"


def read_raster(path: Path) -> np.ndarray:
    with rasterio.open(path) as src:
        arr = src.read(1).astype("float64")
        nodata = src.nodata
    if nodata is not None:
        arr[arr == nodata] = np.nan
    return arr


def scs_path(depth: str, stat: str) -> Path:
    return SCS_DIR / f"scs_soc_bdod_derived_{depth}_{stat}_epsg6933_1km.tif"


def weighted_quantile(values: np.ndarray, weights: np.ndarray, quantiles: list[float]) -> list[float]:
    valid = np.isfinite(values) & np.isfinite(weights) & (weights > 0)
    v = values[valid]
    w = weights[valid]
    if v.size == 0:
        return [float("nan")] * len(quantiles)
    order = np.argsort(v)
    v = v[order]
    w = w[order]
    cdf = np.cumsum(w) / np.sum(w)
    return [float(np.interp(q, cdf, v)) for q in quantiles]


def summarize_depth(depth: str, grass: np.ndarray) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    for stat in ["mean", "Q0.05", "Q0.5", "Q0.95"]:
        scs = read_raster(scs_path(depth, stat))
        valid = np.isfinite(scs) & np.isfinite(grass) & (grass > 0.05)
        weights = np.where(valid, grass, np.nan)
        values = scs[valid]
        w = weights[valid]
        wmean = float(np.nansum(values * w) / np.nansum(w))
        q05, q50, q95 = weighted_quantile(scs, weights, [0.05, 0.5, 0.95])
        total_tc = float(np.nansum(scs[valid] * grass[valid] * 1000.0))
        rows.append(
            {
                "depth": depth.replace("_", "-"),
                "stat": stat,
                "unit": "kgC m-2",
                "valid_pixels": int(np.sum(valid)),
                "grass_fraction_area_km2": float(np.nansum(grass[valid])),
                "weighted_mean_kgC_m2": wmean,
                "weighted_p05_kgC_m2": q05,
                "weighted_p50_kgC_m2": q50,
                "weighted_p95_kgC_m2": q95,
                "grass_weighted_total_MtC": total_tc / 1e6,
            }
        )
    return rows


def build_depth_comparison(grass: np.ndarray) -> pd.DataFrame:
    scs30 = read_raster(scs_path("0_30cm", "mean"))
    scs100 = read_raster(scs_path("0_100cm", "mean"))
    valid = np.isfinite(scs30) & np.isfinite(scs100) & np.isfinite(grass) & (grass > 0.05) & (scs30 > 0)
    ratio = np.where(valid, scs100 / scs30, np.nan)
    extra = np.where(valid, scs100 - scs30, np.nan)
    weights = np.where(valid, grass, np.nan)
    return pd.DataFrame(
        [
            {
                "comparison": "0-100cm_vs_0-30cm_mean",
                "valid_pixels": int(np.sum(valid)),
                "weighted_mean_ratio": float(np.nansum(ratio[valid] * grass[valid]) / np.nansum(grass[valid])),
                "weighted_mean_extra_kgC_m2": float(np.nansum(extra[valid] * grass[valid]) / np.nansum(grass[valid])),
                "ratio_p05": weighted_quantile(ratio, weights, [0.05])[0],
                "ratio_p50": weighted_quantile(ratio, weights, [0.5])[0],
                "ratio_p95": weighted_quantile(ratio, weights, [0.95])[0],
            }
        ]
    )


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    grass = read_raster(GRASS_FRACTION_2020)
    grass = np.where(np.isfinite(grass) & (grass > 0), grass, np.nan)

    rows = summarize_depth("0_30cm", grass) + summarize_depth("0_100cm", grass)
    summary = pd.DataFrame(rows)
    comparison = build_depth_comparison(grass)

    summary.to_csv(OUT_DIR / "phase5_soil_carbon_baseline_scs_summary.csv", index=False, encoding="utf-8-sig")
    comparison.to_csv(OUT_DIR / "phase5_soil_carbon_depth_comparison.csv", index=False, encoding="utf-8-sig")

    mean30 = summary[(summary["depth"] == "0-30cm") & (summary["stat"] == "mean")].iloc[0]
    mean100 = summary[(summary["depth"] == "0-100cm") & (summary["stat"] == "mean")].iloc[0]
    comp = comparison.iloc[0]
    lines = [
        "# Phase 5.2 soil carbon baseline",
        "",
        "This fixes the baseline soil-carbon stock input for H2. SoilGrids SOC and BDOD depth layers have already been converted to derived SCS rasters using:",
        "",
        "`SCS_layer = (SOC_g_kg / 1000) * (BD_kg_dm3 * 1000) * depth_m`",
        "",
        "Layer stocks are summed to 0-30 cm and 0-100 cm. Grassland summaries use the 2020 MCD12Q1 main grass fraction as area weight.",
        "",
        "## Grassland-Weighted Baseline",
        "",
        f"- 0-30 cm mean SCS: {mean30['weighted_mean_kgC_m2']:.3f} kgC m-2; total {mean30['grass_weighted_total_MtC']:.1f} MtC",
        f"- 0-100 cm mean SCS: {mean100['weighted_mean_kgC_m2']:.3f} kgC m-2; total {mean100['grass_weighted_total_MtC']:.1f} MtC",
        f"- 0-100 / 0-30 weighted mean ratio: {comp['weighted_mean_ratio']:.3f}",
        f"- Extra 30-100 cm stock: {comp['weighted_mean_extra_kgC_m2']:.3f} kgC m-2",
        "",
        "## Uncertainty Entry",
        "",
        "Q0.05/Q0.5/Q0.95 SCS rasters are available for both depths and summarized in `phase5_soil_carbon_baseline_scs_summary.csv`. These quantile rasters should drive the SoilGrids SOC/BD Monte Carlo branch.",
        "",
        "## Outputs",
        "",
        "- `outputs/checks/phase5_soil_carbon_baseline_scs_summary.csv`",
        "- `outputs/checks/phase5_soil_carbon_depth_comparison.csv`",
        "",
        "## Guardrail",
        "",
        "This is the baseline stock that grazing can deplete. It is not a grazing loss estimate, and it cannot be added directly to livestock CH4/N2O CO2e without the NetC unit convention.",
    ]
    (OUT_DIR / "phase5_soil_carbon_baseline_report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(OUT_DIR / "phase5_soil_carbon_baseline_report.md")


if __name__ == "__main__":
    main()
