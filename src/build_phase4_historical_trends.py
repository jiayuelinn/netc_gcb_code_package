from __future__ import annotations

import csv
import json
import math
import re
from pathlib import Path

import numpy as np
import pandas as pd
import rasterio.features
from affine import Affine
from scipy.stats import kendalltau, theilslopes


import os
ROOT = Path(__file__).resolve().parents[1]
ASCII_ROOT = Path(os.environ.get("NETC_ASCII_ROOT", ROOT))
XR_ROOT = ASCII_ROOT if ASCII_ROOT.exists() else ROOT
OUT_DIR = ROOT / "outputs" / "phase4_historical_trends"
CHECK_DIR = ROOT / "outputs" / "checks"


def trend_stats(years: np.ndarray, values: np.ndarray) -> dict:
    mask = np.isfinite(values)
    years = years[mask].astype(float)
    values = values[mask].astype(float)
    if len(values) < 3:
        return {
            "n": len(values),
            "mean": np.nan,
            "start": np.nan,
            "end": np.nan,
            "delta": np.nan,
            "sen_slope_per_year": np.nan,
            "sen_slope_per_decade": np.nan,
            "kendall_tau": np.nan,
            "p_value": np.nan,
        }
    slope, intercept, lo, hi = theilslopes(values, years, 0.95)
    tau, p = kendalltau(years, values)
    return {
        "n": len(values),
        "mean": float(np.nanmean(values)),
        "start": float(values[0]),
        "end": float(values[-1]),
        "delta": float(values[-1] - values[0]),
        "sen_slope_per_year": float(slope),
        "sen_slope_per_decade": float(slope * 10.0),
        "sen_slope_ci95_low_per_year": float(lo),
        "sen_slope_ci95_high_per_year": float(hi),
        "kendall_tau": float(tau),
        "p_value": float(p),
    }


def study_area_mask_for_climate(lat: np.ndarray, lon: np.ndarray) -> np.ndarray:
    geojson = ROOT / "data_interim" / "spatial_base" / "study_area_for_appeears_wgs84.geojson"
    obj = json.loads(geojson.read_text(encoding="utf-8"))
    shapes = [(feat["geometry"], 1) for feat in obj["features"]]
    dx = float(abs(lon[1] - lon[0]))
    dy = float(abs(lat[1] - lat[0]))
    transform = Affine(dx, 0, float(lon.min() - dx / 2), 0, -dy, float(lat.max() + dy / 2))
    mask = rasterio.features.rasterize(
        shapes,
        out_shape=(len(lat), len(lon)),
        transform=transform,
        fill=0,
        dtype="uint8",
        all_touched=True,
    )
    return mask.astype(bool)


def climate_series_and_trends() -> tuple[pd.DataFrame, pd.DataFrame]:
    import xarray as xr

    nc = XR_ROOT / "data_processed" / "climate" / "era5_land_annual_growing_season_climate_2001_2024_nw_bbox.nc"
    ds = xr.open_dataset(nc)
    years = ds["year"].values.astype(int)
    lat = ds["latitude"].values
    lon = ds["longitude"].values
    mask = study_area_mask_for_climate(lat, lon)
    lat_weights = np.cos(np.deg2rad(lat))[:, None]
    weights = np.where(mask, lat_weights, np.nan)

    variables = [
        "t2m_degC_year_mean",
        "t2m_degC_growing_season_mean",
        "precip_mm_year",
        "precip_mm_growing_season",
        "ssrd_MJ_m2_year",
        "ssrd_MJ_m2_growing_season",
        "swvl1_m3_m3_year_mean",
        "swvl1_m3_m3_growing_season_mean",
        "monthly_t2m_max_degC",
        "monthly_t2m_min_degC",
        "monthly_precip_max_mm",
    ]
    rows = []
    trend_rows = []
    for var in variables:
        arr = ds[var].values.astype("float64")
        vals = []
        for i, year in enumerate(years):
            layer = arr[i]
            value = np.nansum(layer * weights) / np.nansum(np.where(np.isfinite(layer), weights, np.nan))
            vals.append(value)
            rows.append({"source": "ERA5-Land", "variable": var, "year": int(year), "value": float(value)})
        stat = trend_stats(years, np.asarray(vals))
        stat.update({"source": "ERA5-Land", "variable": var, "unit_note": str(ds[var].attrs.get("units", ""))})
        trend_rows.append(stat)
    ds.close()
    return pd.DataFrame(rows), pd.DataFrame(trend_rows)


def remote_sensing_trends() -> tuple[pd.DataFrame, pd.DataFrame]:
    summary = CHECK_DIR / "remote_sensing_grassland_overlay_summary.csv"
    df = pd.read_csv(summary)
    keep = (
        ((df["dataset"] == "MOD13A3.061") & (df["qc_mode"] == "main") & (df["metric"].isin(["annual_mean", "growing_mean", "growing_max"])))
        | ((df["dataset"] == "MOD17A3HGF.061") & (df["metric"] == "annual"))
    )
    df = df.loc[keep].copy()
    rows = []
    trend_rows = []
    for key, part in df.groupby(["dataset", "variable", "metric", "qc_mode", "mask_rule"], dropna=False):
        part = part.sort_values("year")
        source, variable, metric, qc_mode, mask_rule = key
        series_name = f"{source}:{variable}:{metric}:{qc_mode}:{mask_rule}"
        for _, row in part.iterrows():
            rows.append(
                {
                    "source": source,
                    "variable": variable,
                    "metric": metric,
                    "qc_mode": qc_mode,
                    "mask_rule": mask_rule,
                    "year": int(row["year"]),
                    "value": float(row["mean"]),
                    "valid_fraction_in_grass": float(row["valid_fraction_in_grass"]),
                }
            )
        stat = trend_stats(part["year"].to_numpy(), part["mean"].to_numpy())
        stat.update(
            {
                "source": source,
                "variable": variable,
                "metric": metric,
                "qc_mode": qc_mode,
                "mask_rule": mask_rule,
                "series_name": series_name,
                "unit_note": "unitless VI" if source == "MOD13A3.061" else "kgC m-2 yr-1",
            }
        )
        trend_rows.append(stat)
    return pd.DataFrame(rows), pd.DataFrame(trend_rows)


def grassland_area_trends() -> tuple[pd.DataFrame, pd.DataFrame]:
    area = ROOT / "data_interim" / "landcover" / "mcd12q1_grassland_1km_epsg6933" / "mcd12q1_grassland_area_by_year.csv"
    df = pd.read_csv(area)
    df = df[df["rule"] == "main_lc_type1_grass"].sort_values("year").copy()
    series = df[["year", "fraction_area_km2", "binary_area_km2"]].copy()
    series_rows = []
    trend_rows = []
    for col in ["fraction_area_km2", "binary_area_km2"]:
        for _, row in series.iterrows():
            series_rows.append({"source": "MCD12Q1", "variable": col, "year": int(row["year"]), "value": float(row[col])})
        stat = trend_stats(series["year"].to_numpy(), series[col].to_numpy())
        stat.update({"source": "MCD12Q1", "variable": col, "unit_note": "km2"})
        trend_rows.append(stat)
    return pd.DataFrame(series_rows), pd.DataFrame(trend_rows)


def write_report(trends: pd.DataFrame) -> None:
    sig = trends.copy()
    sig["direction"] = np.where(sig["sen_slope_per_year"] > 0, "increasing", "decreasing")
    sig["significant_p05"] = sig["p_value"] < 0.05

    lines = [
        "# Phase 4 historical trend summary",
        "",
        "Main storyline checkpoint: this is the first H1 evidence layer. It tests whether climate and grassland greenness/productivity actually increased before asking whether those gains are offset by grazing soil carbon loss and livestock emissions.",
        "",
        "## Trend table",
        "",
        "| source | variable | metric | slope per decade | p | direction |",
        "|---|---|---|---:|---:|---|",
    ]
    for _, row in sig.sort_values(["source", "variable"]).iterrows():
        metric = row.get("metric", "")
        lines.append(
            f"| {row['source']} | {row['variable']} | {metric if isinstance(metric, str) else ''} | {row['sen_slope_per_decade']:.6g} | {row['p_value']:.3g} | {row['direction']} |"
        )
    lines.extend(
        [
            "",
            "## Interpretation guardrail",
            "",
            "A positive greenness or NPP trend is not yet a net climate benefit. It is only the carbon-gain side of the fixed storyline. The next phases must compare this gain with grazing soil carbon loss and livestock CH4/N2O emissions using the NetC unit convention.",
        ]
    )
    (OUT_DIR / "phase4_historical_trend_summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    climate_series, climate_trends = climate_series_and_trends()
    rs_series, rs_trends = remote_sensing_trends()
    area_series, area_trends = grassland_area_trends()

    climate_series.to_csv(OUT_DIR / "phase4_climate_study_area_annual_series.csv", index=False, encoding="utf-8-sig")
    climate_trends.to_csv(OUT_DIR / "phase4_climate_study_area_trends.csv", index=False, encoding="utf-8-sig")
    rs_series.to_csv(OUT_DIR / "phase4_remote_sensing_grassland_annual_series.csv", index=False, encoding="utf-8-sig")
    rs_trends.to_csv(OUT_DIR / "phase4_remote_sensing_grassland_trends.csv", index=False, encoding="utf-8-sig")
    area_series.to_csv(OUT_DIR / "phase4_grassland_area_annual_series.csv", index=False, encoding="utf-8-sig")
    area_trends.to_csv(OUT_DIR / "phase4_grassland_area_trends.csv", index=False, encoding="utf-8-sig")

    all_trends = pd.concat([climate_trends, rs_trends, area_trends], ignore_index=True, sort=False)
    all_trends.to_csv(OUT_DIR / "phase4_historical_trends_all.csv", index=False, encoding="utf-8-sig")
    write_report(all_trends)

    print(OUT_DIR / "phase4_historical_trends_all.csv")
    print(OUT_DIR / "phase4_historical_trend_summary.md")


if __name__ == "__main__":
    main()
