from __future__ import annotations

import os
import re
from pathlib import Path

import numpy as np
import pandas as pd
import rasterio
from rasterio.transform import xy
from rasterio.warp import transform as coord_transform


ROOT = Path(__file__).resolve().parents[1]
ASCII_ROOT = Path(os.environ.get("NETC_ASCII_ROOT", ROOT))
XR_ROOT = ASCII_ROOT if ASCII_ROOT.exists() else ROOT
OUT_DIR = ROOT / "data_processed" / "model_inputs"
CHECK_DIR = ROOT / "outputs" / "checks"
PROJ_DATA = ROOT / ".python_packages" / "rasterio" / "proj_data"
if PROJ_DATA.exists():
    os.environ.setdefault("PROJ_LIB", str(PROJ_DATA))
    os.environ.setdefault("PROJ_DATA", str(PROJ_DATA))

YEARS = range(2001, 2025)
SAMPLES_PER_YEAR = 5000
RANDOM_SEED = 20260428
TARGET_CRS = "EPSG:6933"


def find_one(pattern: str, root: Path) -> Path:
    matches = sorted(root.glob(pattern))
    if len(matches) != 1:
        raise FileNotFoundError(f"Expected one match for {pattern}, found {len(matches)}")
    return matches[0]


def read_raster(path: Path) -> np.ndarray:
    with rasterio.open(path) as src:
        arr = src.read(1).astype("float32")
        nodata = src.nodata
    if nodata is not None:
        arr = np.where(arr == nodata, np.nan, arr)
    arr = np.where(np.isfinite(arr), arr, np.nan)
    return arr


def sample_array(path: Path, rows: np.ndarray, cols: np.ndarray) -> np.ndarray:
    arr = read_raster(path)
    return arr[rows, cols]


def annual_vi_paths(year: int) -> dict[str, Path]:
    base = ROOT / "data_processed" / "remote_sensing" / "grassland_masked" / "mod13a3_vi" / "main" / "main_lc_type1_grass"
    out = {}
    for variable in ["ndvi", "evi"]:
        for metric in ["annual_mean", "growing_mean", "growing_max"]:
            out[f"{variable}_{metric}"] = find_one(
                f"mod13a3_{variable}_{metric}_{year}_main_lc_type1_grass_grassland.tif",
                base,
            )
    return out


def annual_npp_path(year: int) -> Path:
    base = ROOT / "data_processed" / "remote_sensing" / "grassland_masked" / "mod17_npp" / "valid_range" / "main_lc_type1_grass"
    return find_one(f"mod17a3hgf_npp_valid_range_{year}_main_lc_type1_grass_grassland.tif", base)


def annual_grass_fraction_path(year: int) -> Path:
    base = ROOT / "data_interim" / "landcover" / "mcd12q1_grassland_1km_epsg6933" / "main_lc_type1_grass" / "fraction"
    return find_one(f"mcd12q1_main_lc_type1_grass_fraction_{year}_epsg6933_1km.tif", base)


def static_soil_paths() -> dict[str, Path]:
    base = ROOT / "data_processed" / "soil" / "soilgrids_depth_aggregates_1km_epsg6933"
    return {
        "soc_0_30cm_mean": find_one("soc/soc_0_30cm_mean_epsg6933_1km.tif", base),
        "bdod_0_30cm_mean": find_one("bdod/bdod_0_30cm_mean_epsg6933_1km.tif", base),
        "phh2o_0_30cm_mean": find_one("phh2o/phh2o_0_30cm_mean_epsg6933_1km.tif", base),
        "sand_0_30cm_mean": find_one("sand/sand_0_30cm_mean_epsg6933_1km.tif", base),
        "silt_0_30cm_mean": find_one("silt/silt_0_30cm_mean_epsg6933_1km.tif", base),
        "clay_0_30cm_mean": find_one("clay/clay_0_30cm_mean_epsg6933_1km.tif", base),
        "ocs_direct_0_30cm_mean": find_one("ocs_direct/ocs_direct_0_30cm_mean_epsg6933_1km.tif", base),
        "scs_derived_0_30cm_mean": find_one("scs_derived/scs_soc_bdod_derived_0_30cm_mean_epsg6933_1km.tif", base),
        "scs_derived_0_100cm_mean": find_one("scs_derived/scs_soc_bdod_derived_0_100cm_mean_epsg6933_1km.tif", base),
    }


def load_climate_table() -> pd.DataFrame:
    import xarray as xr

    nc = XR_ROOT / "data_processed" / "climate" / "era5_land_annual_growing_season_climate_2001_2024_nw_bbox.nc"
    ds = xr.open_dataset(nc)
    variables = [
        "precip_mm_year",
        "precip_mm_growing_season",
        "t2m_degC_year_mean",
        "t2m_degC_growing_season_mean",
        "ssrd_MJ_m2_year",
        "ssrd_MJ_m2_growing_season",
        "swvl1_m3_m3_year_mean",
        "swvl1_m3_m3_growing_season_mean",
        "monthly_precip_max_mm",
        "monthly_t2m_max_degC",
        "monthly_t2m_min_degC",
    ]
    frames = []
    for var in variables:
        arr = ds[var].to_dataframe(name=var).reset_index()
        frames.append(arr[["year", "latitude", "longitude", var]])
    out = frames[0]
    for frame in frames[1:]:
        out = out.merge(frame, on=["year", "latitude", "longitude"], how="left")
    ds.close()
    return out


def nearest_climate_values(climate: pd.DataFrame, year: int, lat: np.ndarray, lon: np.ndarray) -> pd.DataFrame:
    part = climate[climate["year"] == year].copy()
    lats = np.sort(part["latitude"].unique())
    lons = np.sort(part["longitude"].unique())
    lat_idx = np.abs(lats[:, None] - lat[None, :]).argmin(axis=0)
    lon_idx = np.abs(lons[:, None] - lon[None, :]).argmin(axis=0)
    key = pd.DataFrame({"latitude": lats[lat_idx], "longitude": lons[lon_idx]})
    values = key.merge(part.drop(columns=["year"]), on=["latitude", "longitude"], how="left")
    return values.drop(columns=["latitude", "longitude"])


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(RANDOM_SEED)
    climate = load_climate_table()
    soil_paths = static_soil_paths()
    rows_all = []
    summary_rows = []

    for year in YEARS:
        npp_path = annual_npp_path(year)
        npp = read_raster(npp_path)
        valid = np.where(np.isfinite(npp) & (npp > 0))
        available = len(valid[0])
        n = min(SAMPLES_PER_YEAR, available)
        picked = rng.choice(available, size=n, replace=False)
        rr = valid[0][picked]
        cc = valid[1][picked]
        with rasterio.open(npp_path) as src:
            xs, ys = xy(src.transform, rr, cc, offset="center")
            template_shape = (src.height, src.width)
        lon, lat = coord_transform(TARGET_CRS, "EPSG:4326", list(xs), list(ys))
        lon = np.asarray(lon, dtype="float64")
        lat = np.asarray(lat, dtype="float64")

        df = pd.DataFrame(
            {
                "sample_id": [f"{year}_{i:05d}" for i in range(n)],
                "year": year,
                "row": rr.astype(int),
                "col": cc.astype(int),
                "x_epsg6933_m": np.asarray(xs, dtype="float64"),
                "y_epsg6933_m": np.asarray(ys, dtype="float64"),
                "lon": lon,
                "lat": lat,
                "npp_kgC_m2_yr": npp[rr, cc],
            }
        )
        for name, path in annual_vi_paths(year).items():
            df[name] = sample_array(path, rr, cc)
        df["grass_fraction"] = sample_array(annual_grass_fraction_path(year), rr, cc)
        for name, path in soil_paths.items():
            df[name] = sample_array(path, rr, cc)
        df = pd.concat([df.reset_index(drop=True), nearest_climate_values(climate, year, lat, lon).reset_index(drop=True)], axis=1)

        before = len(df)
        covariates = [c for c in df.columns if c not in {"sample_id", "year", "row", "col", "x_epsg6933_m", "y_epsg6933_m", "lon", "lat"}]
        df = df.dropna(subset=covariates)
        rows_all.append(df)
        summary_rows.append(
            {
                "year": year,
                "valid_npp_pixels": int(available),
                "sampled_pixels": int(n),
                "rows_after_covariate_dropna": int(len(df)),
                "dropna_fraction": float(1.0 - len(df) / before),
            }
        )

    sample = pd.concat(rows_all, ignore_index=True)
    summary = pd.DataFrame(summary_rows)
    sample_path = OUT_DIR / "phase4_npp_model_sample_2001_2024.csv"
    summary_path = CHECK_DIR / "phase4_npp_model_sample_summary.csv"
    sample.to_csv(sample_path, index=False, encoding="utf-8-sig")
    summary.to_csv(summary_path, index=False, encoding="utf-8-sig")

    lines = [
        "# Phase 4 NPP model sample",
        "",
        "This table is the first model-ready H1 entry point. It uses MOD17 NPP as the target and joins MOD13A3 NDVI/EVI, ERA5-Land climate, MCD12Q1 grassland fraction, and SoilGrids covariates at sampled grassland pixels.",
        "",
        f"- Rows: {len(sample):,}",
        f"- Years: {sample['year'].min()}-{sample['year'].max()}",
        f"- Requested sample size: {SAMPLES_PER_YEAR:,} pixels per year",
        "- Climate extraction: nearest ERA5-Land 0.1 degree cell to each 1 km pixel center",
        "- Intended use: RF/XGBoost/VPM-style productivity modeling and residual diagnostics; not a NetC result by itself",
        "",
        "Guardrail: this sample can test whether H1 is more than a trend-table artifact, but it still represents only the carbon-gain side. Net climate benefit requires Phase 5 grazing soil carbon loss and Phase 6 livestock CH4/N2O emissions.",
    ]
    (CHECK_DIR / "phase4_npp_model_sample_readme.md").write_text("\n".join(lines) + "\n", encoding="utf-8")

    print(sample_path)
    print(summary_path)


if __name__ == "__main__":
    main()
