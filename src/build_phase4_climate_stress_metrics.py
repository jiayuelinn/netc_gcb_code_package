from __future__ import annotations

import math
import os
from pathlib import Path

import numpy as np
import pandas as pd
import rasterio
from affine import Affine
from rasterio.crs import CRS
from scipy.stats import linregress

from build_phase4_historical_trends import study_area_mask_for_climate, trend_stats


ROOT = Path(__file__).resolve().parents[1]
ASCII_ROOT = Path(os.environ.get("NETC_ASCII_ROOT", ROOT))
XR_ROOT = ASCII_ROOT if ASCII_ROOT.exists() else ROOT
OUT_DIR = ROOT / "outputs" / "phase4_climate_stress_metrics"
MAP_DIR = OUT_DIR / "trend_maps_wgs84_0p1deg"
PROJ_DATA = ROOT / ".python_packages" / "rasterio" / "proj_data"
if PROJ_DATA.exists():
    os.environ.setdefault("PROJ_LIB", str(PROJ_DATA))
    os.environ.setdefault("PROJ_DATA", str(PROJ_DATA))


def month_daylength_hours(lat_deg: np.ndarray, month: int) -> np.ndarray:
    # Mid-month day of year, enough for Thornthwaite PET correction.
    mid_month_doy = np.array([15, 46, 74, 105, 135, 166, 196, 227, 258, 288, 319, 349], dtype=float)
    doy = mid_month_doy[month - 1]
    lat = np.deg2rad(lat_deg)
    decl = 0.409 * np.sin((2.0 * np.pi / 365.0) * doy - 1.39)
    x = -np.tan(lat) * np.tan(decl)
    x = np.clip(x, -1.0, 1.0)
    return 24.0 / np.pi * np.arccos(x)


def thornthwaite_pet_mm(t_month: np.ndarray, lat: np.ndarray, times: pd.DatetimeIndex) -> np.ndarray:
    years = times.year.to_numpy()
    months = times.month.to_numpy()
    days = times.days_in_month.to_numpy(dtype=float)
    out = np.full(t_month.shape, np.nan, dtype="float32")
    lat_col = lat[:, None]

    for year in np.unique(years):
        idx = np.where(years == year)[0]
        t_year = np.maximum(t_month[idx].astype("float64"), 0.0)
        heat_index = np.nansum((t_year / 5.0) ** 1.514, axis=0)
        a = (
            (6.75e-7 * heat_index**3)
            - (7.71e-5 * heat_index**2)
            + (1.792e-2 * heat_index)
            + 0.49239
        )
        valid_i = heat_index > 0
        for pos, t_i in zip(idx, t_year):
            month = int(months[pos])
            dl = month_daylength_hours(lat_col, month)
            corr = (dl / 12.0) * (days[pos] / 30.0)
            ratio = np.divide(10.0 * t_i, heat_index, out=np.zeros_like(t_i), where=valid_i & (heat_index > 0))
            pet = np.where(valid_i & (t_i > 0), 16.0 * corr * (ratio ** a), 0.0)
            out[pos] = pet.astype("float32")
    return out


def weighted_mean(layer: np.ndarray, weights: np.ndarray) -> float:
    valid = np.isfinite(layer)
    denom = np.nansum(np.where(valid, weights, np.nan))
    if not np.isfinite(denom) or denom == 0:
        return float("nan")
    return float(np.nansum(layer * weights) / denom)


def annual_metrics(ds) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, np.ndarray], dict[str, str]]:
    times = pd.DatetimeIndex(ds["valid_time"].values)
    years = np.unique(times.year.to_numpy())
    lat = ds["latitude"].values
    lon = ds["longitude"].values
    mask = study_area_mask_for_climate(lat, lon)
    weights = np.where(mask, np.cos(np.deg2rad(lat))[:, None], np.nan)

    precip = ds["precip_mm_month"].values.astype("float32")
    temp = ds["t2m_degC_month"].values.astype("float32")
    swvl = ds["swvl1_m3_m3_month"].values.astype("float32")
    pet = thornthwaite_pet_mm(temp, lat, times)

    heat_q90 = np.nanpercentile(temp, 90, axis=0)
    precip_q95 = np.nanpercentile(precip, 95, axis=0)
    precip_q10 = np.nanpercentile(precip, 10, axis=0)
    swvl_q10 = np.nanpercentile(swvl, 10, axis=0)

    metric_arrays: dict[str, list[np.ndarray]] = {
        "aridity_index_p_pet_year": [],
        "aridity_index_p_pet_growing_season": [],
        "climate_water_balance_mm_year": [],
        "climate_water_balance_mm_growing_season": [],
        "pet_mm_year": [],
        "pet_mm_growing_season": [],
        "extreme_heat_months_q90_count": [],
        "extreme_precip_months_q95_count": [],
        "meteorological_drought_months_p10_count": [],
        "soil_moisture_drought_months_q10_count": [],
    }

    rows = []
    for year in years:
        idx = np.where(times.year == year)[0]
        growing = idx[np.isin(times.month[idx], np.arange(4, 11))]
        p_year = np.nansum(precip[idx], axis=0)
        pet_year = np.nansum(pet[idx], axis=0)
        p_grow = np.nansum(precip[growing], axis=0)
        pet_grow = np.nansum(pet[growing], axis=0)

        values = {
            "aridity_index_p_pet_year": np.divide(p_year, pet_year, out=np.full_like(p_year, np.nan), where=pet_year > 0),
            "aridity_index_p_pet_growing_season": np.divide(p_grow, pet_grow, out=np.full_like(p_grow, np.nan), where=pet_grow > 0),
            "climate_water_balance_mm_year": p_year - pet_year,
            "climate_water_balance_mm_growing_season": p_grow - pet_grow,
            "pet_mm_year": pet_year,
            "pet_mm_growing_season": pet_grow,
            "extreme_heat_months_q90_count": np.sum(temp[idx] > heat_q90, axis=0).astype("float32"),
            "extreme_precip_months_q95_count": np.sum(precip[idx] > precip_q95, axis=0).astype("float32"),
            "meteorological_drought_months_p10_count": np.sum(precip[idx] < precip_q10, axis=0).astype("float32"),
            "soil_moisture_drought_months_q10_count": np.sum(swvl[idx] < swvl_q10, axis=0).astype("float32"),
        }
        for name, arr in values.items():
            arr = np.where(mask, arr, np.nan).astype("float32")
            metric_arrays[name].append(arr)
            rows.append({"year": int(year), "metric": name, "value": weighted_mean(arr, weights)})

    stacked = {name: np.stack(arrs, axis=0) for name, arrs in metric_arrays.items()}
    series = pd.DataFrame(rows)
    trend_rows = []
    for name, part in series.groupby("metric"):
        stat = trend_stats(part["year"].to_numpy(), part["value"].to_numpy())
        stat.update({"metric": name, "unit_note": metric_units()[name]})
        trend_rows.append(stat)
    return series, pd.DataFrame(trend_rows), stacked, metric_units()


def metric_units() -> dict[str, str]:
    return {
        "aridity_index_p_pet_year": "ratio; higher is wetter",
        "aridity_index_p_pet_growing_season": "ratio; higher is wetter",
        "climate_water_balance_mm_year": "mm yr-1; precip minus Thornthwaite PET",
        "climate_water_balance_mm_growing_season": "mm growing-season-1; precip minus Thornthwaite PET",
        "pet_mm_year": "mm yr-1; Thornthwaite PET",
        "pet_mm_growing_season": "mm growing-season-1; Thornthwaite PET",
        "extreme_heat_months_q90_count": "months yr-1 above local monthly 90th percentile",
        "extreme_precip_months_q95_count": "months yr-1 above local monthly precipitation 95th percentile",
        "meteorological_drought_months_p10_count": "months yr-1 below local monthly precipitation 10th percentile",
        "soil_moisture_drought_months_q10_count": "months yr-1 below local monthly soil moisture 10th percentile",
    }


def slope_map(years: np.ndarray, cube: np.ndarray) -> np.ndarray:
    y = cube.reshape(cube.shape[0], -1).astype("float64")
    x = years.astype("float64")
    valid = np.isfinite(y)
    counts = valid.sum(axis=0)
    y_filled = np.where(valid, y, np.nan)
    x_center = x - x.mean()
    y_mean = np.nanmean(y_filled, axis=0)
    numerator = np.nansum((x_center[:, None]) * (y_filled - y_mean), axis=0)
    denominator = np.nansum((x_center[:, None] ** 2) * valid, axis=0)
    slopes = np.divide(numerator, denominator, out=np.full(y.shape[1], np.nan), where=(denominator > 0) & (counts >= 3))
    return (slopes.reshape(cube.shape[1:]) * 10.0).astype("float32")


def write_slope_maps(years: np.ndarray, metrics: dict[str, np.ndarray], lat: np.ndarray, lon: np.ndarray) -> None:
    MAP_DIR.mkdir(parents=True, exist_ok=True)
    dx = float(abs(lon[1] - lon[0]))
    dy = float(abs(lat[1] - lat[0]))
    transform = Affine(dx, 0, float(lon.min() - dx / 2), 0, -dy, float(lat.max() + dy / 2))
    profile = {
        "driver": "GTiff",
        "height": len(lat),
        "width": len(lon),
        "count": 1,
        "dtype": "float32",
        "crs": CRS.from_epsg(4326),
        "transform": transform,
        "nodata": -9999.0,
        "compress": "deflate",
        "predictor": 2,
    }
    for name, cube in metrics.items():
        slope = slope_map(years, cube)
        out = np.where(np.isfinite(slope), slope, -9999.0).astype("float32")
        with rasterio.open(MAP_DIR / f"{name}_linear_slope_per_decade_wgs84_0p1deg.tif", "w", **profile) as dst:
            dst.write(out, 1)


def write_report(trends: pd.DataFrame) -> None:
    lines = [
        "# Phase 4 climate moisture and stress metrics",
        "",
        "Main storyline checkpoint: these indicators refine H1 by separating simple greening from the hydrothermal stress background that controls whether added productivity can become a durable carbon sink.",
        "",
        "## Study-area trends",
        "",
        "| metric | slope per decade | p | interpretation |",
        "|---|---:|---:|---|",
    ]
    for _, row in trends.sort_values("metric").iterrows():
        interp = row["unit_note"]
        lines.append(f"| {row['metric']} | {row['sen_slope_per_decade']:.6g} | {row['p_value']:.3g} | {interp} |")
    lines.extend(
        [
            "",
            "## Method note",
            "",
            "PET is estimated with the Thornthwaite temperature-daylength method because ERA5-Land radiation, temperature, precipitation and surface soil moisture are already in the pipeline, while a full Penman-Monteith workflow would require wind and humidity. Treat P/PET and water-balance outputs as hydrothermal stress proxies, not final ecohydrological attribution.",
            "",
            "The extreme indicators are monthly-count proxies: heat months above the local 90th percentile, precipitation months above the local 95th percentile, precipitation drought months below the local 10th percentile, and soil-moisture drought months below the local 10th percentile.",
        ]
    )
    (OUT_DIR / "phase4_climate_stress_metrics_summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    import xarray as xr

    nc = XR_ROOT / "data_processed" / "climate" / "era5_land_monthly_climate_2001_2024_nw_bbox.nc"
    ds = xr.open_dataset(nc)
    series, trends, metrics, _units = annual_metrics(ds)
    years = np.sort(series["year"].unique()).astype(int)
    write_slope_maps(years, metrics, ds["latitude"].values, ds["longitude"].values)
    ds.close()

    series.to_csv(OUT_DIR / "phase4_climate_stress_annual_series.csv", index=False, encoding="utf-8-sig")
    trends.to_csv(OUT_DIR / "phase4_climate_stress_trends.csv", index=False, encoding="utf-8-sig")
    write_report(trends)

    print(OUT_DIR / "phase4_climate_stress_trends.csv")
    print(OUT_DIR / "phase4_climate_stress_metrics_summary.md")
    print(MAP_DIR)


if __name__ == "__main__":
    main()
