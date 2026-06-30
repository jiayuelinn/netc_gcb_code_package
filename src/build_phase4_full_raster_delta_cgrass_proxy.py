from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pandas as pd
import rasterio
from affine import Affine
from rasterio.crs import CRS
from rasterio.enums import Resampling
from rasterio.warp import reproject
import xarray as xr
import yaml


ROOT = Path(__file__).resolve().parents[1]
ASCII_ROOT = Path(os.environ.get("NETC_ASCII_ROOT", ROOT))
READ_ROOT = ASCII_ROOT if ASCII_ROOT.exists() else ROOT

PROJ_DATA = ROOT / ".python_packages" / "rasterio" / "proj_data"
if PROJ_DATA.exists():
    os.environ.setdefault("PROJ_LIB", str(PROJ_DATA))
    os.environ.setdefault("PROJ_DATA", str(PROJ_DATA))

NPP_DIR = (
    ROOT
    / "data_processed"
    / "remote_sensing"
    / "grassland_masked"
    / "mod17_npp"
    / "valid_range"
    / "main_lc_type1_grass"
)
GRASS_DIR = (
    ROOT
    / "data_interim"
    / "landcover"
    / "mcd12q1_grassland_1km_epsg6933"
    / "main_lc_type1_grass"
    / "fraction"
)
CLIMATE_NC = READ_ROOT / "data_processed" / "climate" / "era5_land_annual_growing_season_climate_2001_2024_nw_bbox.nc"
OUT_DIR = ROOT / "data_processed" / "grass_carbon" / "full_raster_delta_cgrass_proxy"
CHECK_DIR = ROOT / "outputs" / "checks"
SUMMARY_PATH = CHECK_DIR / "phase4_full_raster_delta_cgrass_proxy_summary.csv"
REPORT_PATH = CHECK_DIR / "phase4_full_raster_delta_cgrass_proxy_report.md"

BASELINE_YEARS = [2001, 2002, 2003]
NODATA = -9999.0


def load_yaml(name: str) -> dict:
    with (ROOT / name).open("r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def npp_path(year: int) -> Path:
    return NPP_DIR / f"mod17a3hgf_npp_valid_range_{year}_main_lc_type1_grass_grassland.tif"


def grass_path(year: int) -> Path:
    return GRASS_DIR / f"mcd12q1_main_lc_type1_grass_fraction_{year}_epsg6933_1km.tif"


def read_float(path: Path) -> np.ndarray:
    with rasterio.open(path) as src:
        arr = src.read(1).astype("float32")
        nodata = src.nodata
    if nodata is not None:
        arr[arr == nodata] = np.nan
    arr[~np.isfinite(arr)] = np.nan
    return arr


def climate_transform(lat: np.ndarray, lon: np.ndarray) -> Affine:
    dx = float(abs(lon[1] - lon[0]))
    dy = float(abs(lat[1] - lat[0]))
    return Affine(dx, 0.0, float(lon.min() - dx / 2.0), 0.0, -dy, float(lat.max() + dy / 2.0))


def reproject_precip_to_template(precip: np.ndarray, lat: np.ndarray, lon: np.ndarray, template) -> np.ndarray:
    dst = np.full((template.height, template.width), np.nan, dtype="float32")
    reproject(
        source=precip.astype("float32"),
        destination=dst,
        src_transform=climate_transform(lat, lon),
        src_crs=CRS.from_epsg(4326),
        src_nodata=np.nan,
        dst_transform=template.transform,
        dst_crs=template.crs,
        dst_nodata=np.nan,
        resampling=Resampling.bilinear,
    )
    return dst


def dynamic_fbnpp(precip_mm: np.ndarray, cfg: dict) -> np.ndarray:
    bounds = cfg["source"]["precipitation_range_mm_growing_season"]
    params = cfg["dynamic_fbnpp"]["working_prior_not_final"]
    unc = cfg["dynamic_fbnpp"]["uncertainty"]
    clipped = np.clip(precip_mm, float(bounds["min"]), float(bounds["max"]))
    raw = float(params["intercept"]) + float(params["slope_per_mm"]) * clipped
    return np.clip(raw, float(unc["lower_bound"]), float(unc["upper_bound"])).astype("float32")


def stock_proxy(npp: np.ndarray, fbnpp: np.ndarray | float, grass_cfg: dict) -> np.ndarray:
    rt = grass_cfg["vegetation_stock_turnover"]
    above_rt = float(rt["aboveground_residence_time_year"]["mode"])
    below_rt = float(rt["belowground_residence_time_year"]["mode"])
    f = np.asarray(fbnpp, dtype="float32")
    return (npp * (1.0 - f) * above_rt + npp * f * below_rt).astype("float32")


def profile_like(template) -> dict:
    profile = template.profile.copy()
    profile.update(dtype="float32", nodata=NODATA, compress="deflate", predictor=2, count=1)
    return profile


def write_raster(path: Path, arr: np.ndarray, profile: dict) -> None:
    out = np.where(np.isfinite(arr), arr, NODATA).astype("float32")
    with rasterio.open(path, "w", **profile) as dst:
        dst.write(out, 1)


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    CHECK_DIR.mkdir(parents=True, exist_ok=True)
    fbnpp_cfg = load_yaml("config_fbnpp.yml")
    grass_cfg = load_yaml("config_grass_carbon.yml")
    years = list(range(2001, 2025))

    with rasterio.open(npp_path(2001)) as template, xr.open_dataset(CLIMATE_NC) as ds:
        profile = profile_like(template)
        lat = ds["latitude"].values
        lon = ds["longitude"].values
        precip_cube = ds["precip_mm_growing_season"]
        climate_years = ds["year"].values.astype(int)
        pixel_area_m2 = abs(template.transform.a * template.transform.e)

        fixed_sum = np.zeros((template.height, template.width), dtype="float64")
        fixed_count = np.zeros((template.height, template.width), dtype="uint8")
        dyn_sum = np.zeros((template.height, template.width), dtype="float64")
        dyn_count = np.zeros((template.height, template.width), dtype="uint8")

        fixed_f = float(fbnpp_cfg["fixed_fbnpp"]["value"])
        for year in BASELINE_YEARS:
            npp = read_float(npp_path(year))
            precip = precip_cube.sel(year=year).values
            precip_1km = reproject_precip_to_template(precip, lat, lon, template)
            dyn_f = dynamic_fbnpp(precip_1km, fbnpp_cfg)
            fixed_stock = stock_proxy(npp, fixed_f, grass_cfg)
            dyn_stock = stock_proxy(npp, dyn_f, grass_cfg)
            fixed_valid = np.isfinite(fixed_stock)
            dyn_valid = np.isfinite(dyn_stock)
            fixed_sum[fixed_valid] += fixed_stock[fixed_valid]
            fixed_count[fixed_valid] += 1
            dyn_sum[dyn_valid] += dyn_stock[dyn_valid]
            dyn_count[dyn_valid] += 1

        fixed_base = np.divide(fixed_sum, fixed_count, out=np.full_like(fixed_sum, np.nan), where=fixed_count > 0).astype(
            "float32"
        )
        dyn_base = np.divide(dyn_sum, dyn_count, out=np.full_like(dyn_sum, np.nan), where=dyn_count > 0).astype("float32")

        write_raster(OUT_DIR / "delta_cgrass_fixed_fbnpp_proxy_baseline_2001_2003_kgC_m2.tif", fixed_base, profile)
        write_raster(OUT_DIR / "delta_cgrass_dynamic_fbnpp_proxy_baseline_2001_2003_kgC_m2.tif", dyn_base, profile)

        rows = []
        for year in years:
            if year not in climate_years:
                raise ValueError(f"Missing climate year {year}")
            npp = read_float(npp_path(year))
            grass = read_float(grass_path(year))
            precip = precip_cube.sel(year=year).values
            precip_1km = reproject_precip_to_template(precip, lat, lon, template)
            dyn_f = dynamic_fbnpp(precip_1km, fbnpp_cfg)
            fixed_stock = stock_proxy(npp, fixed_f, grass_cfg)
            dyn_stock = stock_proxy(npp, dyn_f, grass_cfg)
            fixed_delta = fixed_stock - fixed_base
            dyn_delta = dyn_stock - dyn_base
            valid_weight = np.where(np.isfinite(grass) & (grass > 0), grass, np.nan)
            area_m2 = valid_weight * pixel_area_m2

            fixed_out = OUT_DIR / f"delta_cgrass_fixed_fbnpp_proxy_{year}_kgC_m2.tif"
            dyn_out = OUT_DIR / f"delta_cgrass_dynamic_fbnpp_proxy_{year}_kgC_m2.tif"
            write_raster(fixed_out, fixed_delta, profile)
            write_raster(dyn_out, dyn_delta, profile)

            for scenario, delta in [("fixed_fbnpp", fixed_delta), ("dynamic_fbnpp_working_prior", dyn_delta)]:
                valid = np.isfinite(delta) & np.isfinite(area_m2)
                positive = valid & (delta > 0)
                rows.append(
                    {
                        "year": year,
                        "scenario": scenario,
                        "valid_area_km2": float(np.nansum(area_m2[valid]) / 1e6),
                        "positive_delta_area_km2": float(np.nansum(area_m2[positive]) / 1e6),
                        "delta_total_MtC": float(np.nansum(delta[valid] * area_m2[valid]) / 1e9),
                        "positive_delta_total_MtC": float(np.nansum(delta[positive] * area_m2[positive]) / 1e9),
                        "delta_mean_kgC_m2": float(np.nanmean(delta[valid])) if np.any(valid) else np.nan,
                        "positive_delta_mean_kgC_m2": float(np.nanmean(delta[positive])) if np.any(positive) else np.nan,
                    }
                )

    summary = pd.DataFrame(rows)
    summary.to_csv(SUMMARY_PATH, index=False, encoding="utf-8-sig")
    final = summary[(summary["year"] == 2024) & (summary["scenario"] == "dynamic_fbnpp_working_prior")].iloc[0]
    lines = [
        "# Phase 4 full-raster Delta Cgrass proxy",
        "",
        "This creates annual 1 km Delta Cgrass proxy rasters relative to the 2001-2003 baseline. It is a spatial bridge for H2 offset diagnostics, not the final H1 carbon-sink estimate.",
        "",
        "## Final-year dynamic-fBNPP proxy",
        "",
        f"- Year: 2024",
        f"- Total Delta Cgrass proxy: {final['delta_total_MtC']:.2f} MtC",
        f"- Positive Delta Cgrass proxy: {final['positive_delta_total_MtC']:.2f} MtC",
        f"- Positive Delta area: {final['positive_delta_area_km2']:.0f} km2",
        "",
        "## Outputs",
        "",
        f"- `{OUT_DIR.relative_to(ROOT)}/delta_cgrass_dynamic_fbnpp_proxy_<year>_kgC_m2.tif`",
        f"- `{SUMMARY_PATH.relative_to(ROOT)}`",
        "",
        "## Guardrail",
        "",
        "Sun Table S4 dynamic fBNPP coefficients are now entered, while vegetation residence times remain working priors. Use this layer only as a proxy entrance to offset screening until remaining parameter locking and Monte Carlo propagation are complete.",
    ]
    REPORT_PATH.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(SUMMARY_PATH)
    print(REPORT_PATH)


if __name__ == "__main__":
    main()
