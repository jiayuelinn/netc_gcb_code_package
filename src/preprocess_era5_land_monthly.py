from __future__ import annotations

import os
import sys
from pathlib import Path


# Use the current working directory when running through the ASCII junction
# an ASCII-only project path if needed; netCDF4 can fail on some Windows
# original project path because it contains a quote and non-ASCII characters.
ROOT = Path.cwd()
PKG = ROOT / ".python_packages"
if PKG.exists():
    sys.path.insert(0, str(PKG))

import xarray as xr  # noqa: E402


RAW_DIR = ROOT / "data_raw" / "era5_land_monthly"
OUT_DIR = ROOT / "data_processed" / "climate"

VARIABLE_FILES = {
    "tp": "era5_land_monthly_tp_*_nw_bbox.nc",
    "t2m": "era5_land_monthly_t2m_*_nw_bbox.nc",
    "ssrd": "era5_land_monthly_ssrd_*_nw_bbox.nc",
    "swvl1": "era5_land_monthly_swvl1_*_nw_bbox.nc",
}


def open_variable(short_name: str) -> xr.Dataset:
    paths = sorted(RAW_DIR.glob(VARIABLE_FILES[short_name]))
    if not paths:
        raise FileNotFoundError(f"No ERA5-Land chunks found for {short_name}")
    datasets = [xr.open_dataset(os.path.abspath(path)) for path in paths]
    ds = xr.concat(datasets, dim="valid_time").sortby("valid_time")
    _, unique_index = xr.DataArray(ds.valid_time).to_index().drop_duplicates(keep="first"), None
    # xarray concat keeps all months in order here; duplicate defense is kept simple and explicit.
    if ds.sizes["valid_time"] != len(set(ds.valid_time.values.tolist())):
        ds = ds.sel(valid_time=~ds.valid_time.to_index().duplicated())
    return ds[[short_name]]


def build_monthly_dataset() -> xr.Dataset:
    tp = open_variable("tp")
    t2m = open_variable("t2m")
    ssrd = open_variable("ssrd")
    swvl1 = open_variable("swvl1")

    ds = xr.merge([tp, t2m, ssrd, swvl1], compat="override")
    days = ds.valid_time.dt.days_in_month

    out = xr.Dataset(coords=ds.coords)
    out["precip_mm_month"] = ds["tp"] * 1000.0 * days
    out["precip_mm_month"].attrs.update(
        units="mm month-1",
        long_name="Monthly total precipitation",
        conversion="ERA5-Land monthly means for accumulations are daily totals averaged over the month; monthly total = tp * 1000 * days_in_month.",
    )

    out["t2m_degC_month"] = ds["t2m"] - 273.15
    out["t2m_degC_month"].attrs.update(units="degC", long_name="Monthly mean 2 m temperature")

    out["ssrd_MJ_m2_month"] = ds["ssrd"] * days / 1_000_000.0
    out["ssrd_MJ_m2_month"].attrs.update(
        units="MJ m-2 month-1",
        long_name="Monthly surface solar radiation downwards",
        conversion="ERA5-Land monthly means for accumulations are daily totals averaged over the month; monthly total = ssrd * days_in_month / 1e6.",
    )

    out["swvl1_m3_m3_month"] = ds["swvl1"]
    out["swvl1_m3_m3_month"].attrs.update(units="m3 m-3", long_name="Monthly mean volumetric soil water layer 1")
    return out


def annual_and_growing_season(monthly: xr.Dataset) -> xr.Dataset:
    year = monthly.valid_time.dt.year
    growing = monthly.valid_time.dt.month.isin([4, 5, 6, 7, 8, 9, 10])
    mon = monthly.assign_coords(year=("valid_time", year.data))
    gs = monthly.sel(valid_time=growing).assign_coords(year=("valid_time", year.sel(valid_time=growing).data))

    out = xr.Dataset()
    out["precip_mm_year"] = mon["precip_mm_month"].groupby("year").sum("valid_time")
    out["precip_mm_growing_season"] = gs["precip_mm_month"].groupby("year").sum("valid_time")
    out["t2m_degC_year_mean"] = mon["t2m_degC_month"].groupby("year").mean("valid_time")
    out["t2m_degC_growing_season_mean"] = gs["t2m_degC_month"].groupby("year").mean("valid_time")
    out["ssrd_MJ_m2_year"] = mon["ssrd_MJ_m2_month"].groupby("year").sum("valid_time")
    out["ssrd_MJ_m2_growing_season"] = gs["ssrd_MJ_m2_month"].groupby("year").sum("valid_time")
    out["swvl1_m3_m3_year_mean"] = mon["swvl1_m3_m3_month"].groupby("year").mean("valid_time")
    out["swvl1_m3_m3_growing_season_mean"] = gs["swvl1_m3_m3_month"].groupby("year").mean("valid_time")

    out["monthly_precip_min_mm"] = mon["precip_mm_month"].groupby("year").min("valid_time")
    out["monthly_precip_max_mm"] = mon["precip_mm_month"].groupby("year").max("valid_time")
    out["monthly_t2m_max_degC"] = mon["t2m_degC_month"].groupby("year").max("valid_time")
    out["monthly_t2m_min_degC"] = mon["t2m_degC_month"].groupby("year").min("valid_time")

    for name in out.data_vars:
        out[name].attrs["note"] = "Native ERA5-Land 0.1 degree grid clipped to Northwest China bbox; reprojection to the 1 km study mask is handled in the harmonization stage."
    return out


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    monthly = build_monthly_dataset()
    annual = annual_and_growing_season(monthly)

    monthly_path = OUT_DIR / "era5_land_monthly_climate_2001_2024_nw_bbox.nc"
    annual_path = OUT_DIR / "era5_land_annual_growing_season_climate_2001_2024_nw_bbox.nc"
    monthly.to_netcdf(os.path.abspath(monthly_path))
    annual.to_netcdf(os.path.abspath(annual_path))

    print(monthly_path)
    print(annual_path)
    print(monthly.sizes)
    print(annual.sizes)


if __name__ == "__main__":
    main()
