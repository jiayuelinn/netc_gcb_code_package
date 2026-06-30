from __future__ import annotations

import tempfile
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr


ROOT = Path(__file__).resolve().parents[1]
ASCII_ROOT = Path(os.environ.get("NETC_ASCII_ROOT", ROOT))
READ_ROOT = ASCII_ROOT if ASCII_ROOT.exists() else ROOT
RAW_ROOT = READ_ROOT / "data_raw" / "cmip6" / "cds"
OUT_DIR = ROOT / "data_interim" / "cmip6"
CHECK_DIR = ROOT / "outputs" / "checks"

import os
SCENARIOS = ["ssp126", "ssp245", "ssp370", "ssp585"]
SNAPSHOT_YEARS = [2030, 2050, 2070, 2100]
GROWING_MONTHS = {4, 5, 6, 7, 8, 9, 10}

CORE_VARIABLES = {
    "near_surface_air_temperature": {
        "cmip_var": "tas",
        "metrics": ["t2m_degC_year_mean", "t2m_degC_growing_season_mean"],
        "kind": "temperature_mean",
    },
    "daily_maximum_near_surface_air_temperature": {
        "cmip_var": "tasmax",
        "metrics": ["monthly_t2m_max_degC"],
        "kind": "temperature_max",
    },
    "daily_minimum_near_surface_air_temperature": {
        "cmip_var": "tasmin",
        "metrics": ["monthly_t2m_min_degC"],
        "kind": "temperature_min",
    },
    "precipitation": {
        "cmip_var": "pr",
        "metrics": ["precip_mm_year", "precip_mm_growing_season", "monthly_precip_max_mm"],
        "kind": "precip_flux",
    },
    "surface_downwelling_shortwave_radiation": {
        "cmip_var": "rsds",
        "metrics": ["ssrd_MJ_m2_year", "ssrd_MJ_m2_growing_season"],
        "kind": "radiation_flux",
    },
}


def weighted_spatial_mean(da: xr.DataArray) -> xr.DataArray:
    lat_name = "lat" if "lat" in da.coords else "latitude"
    lon_name = "lon" if "lon" in da.coords else "longitude"
    weights = np.cos(np.deg2rad(da[lat_name]))
    return da.weighted(weights).mean(dim=(lat_name, lon_name), skipna=True)


def display_path(path: Path) -> str:
    for root in [ROOT, READ_ROOT]:
        try:
            return str(path.relative_to(root))
        except ValueError:
            continue
    return str(path)


def zip_to_dataset(zip_path: Path, tmpdir: Path) -> xr.Dataset:
    with zipfile.ZipFile(zip_path) as zf:
        nc_names = [name for name in zf.namelist() if name.endswith(".nc")]
        if len(nc_names) != 1:
            raise ValueError(f"Expected one NetCDF in {zip_path}, found {len(nc_names)}")
        zf.extract(nc_names[0], tmpdir)
        return xr.open_dataset(tmpdir / nc_names[0], decode_times=True)


def days_in_month_index(time_index: pd.DatetimeIndex) -> np.ndarray:
    return time_index.days_in_month.to_numpy(dtype="float64")


def aggregate_monthly(monthly: pd.DataFrame, kind: str) -> pd.DataFrame:
    rows = []
    for year, part in monthly.groupby("year"):
        growing = part[part["month"].isin(GROWING_MONTHS)]
        row = {"year": int(year)}
        if kind == "temperature_mean":
            row["t2m_degC_year_mean"] = float(part["value"].mean())
            row["t2m_degC_growing_season_mean"] = float(growing["value"].mean())
        elif kind == "temperature_max":
            row["monthly_t2m_max_degC"] = float(part["value"].max())
        elif kind == "temperature_min":
            row["monthly_t2m_min_degC"] = float(part["value"].min())
        elif kind == "precip_flux":
            row["precip_mm_year"] = float(part["monthly_total"].sum())
            row["precip_mm_growing_season"] = float(growing["monthly_total"].sum())
            row["monthly_precip_max_mm"] = float(part["monthly_total"].max())
        elif kind == "radiation_flux":
            row["ssrd_MJ_m2_year"] = float(part["monthly_total"].sum())
            row["ssrd_MJ_m2_growing_season"] = float(growing["monthly_total"].sum())
        rows.append(row)
    return pd.DataFrame(rows)


def process_zip(zip_path: Path, variable_dir: str, scenario: str, model: str) -> pd.DataFrame:
    spec = CORE_VARIABLES[variable_dir]
    with tempfile.TemporaryDirectory() as td:
        ds = zip_to_dataset(zip_path, Path(td))
        cmip_var = spec["cmip_var"]
        if cmip_var not in ds:
            raise KeyError(f"{cmip_var} missing in {zip_path}")
        da = weighted_spatial_mean(ds[cmip_var])
        values = da.to_numpy().astype("float64")
        times = pd.DatetimeIndex([pd.Timestamp(str(t)) for t in da["time"].to_numpy()])
        ds.close()

    monthly = pd.DataFrame({"year": times.year, "month": times.month, "value": values})
    kind = spec["kind"]
    if kind.startswith("temperature"):
        monthly["value"] = monthly["value"] - 273.15
    elif kind == "precip_flux":
        monthly["monthly_total"] = monthly["value"] * days_in_month_index(times) * 86400.0
    elif kind == "radiation_flux":
        monthly["monthly_total"] = monthly["value"] * days_in_month_index(times) * 86400.0 / 1_000_000.0

    out = aggregate_monthly(monthly, kind)
    out.insert(0, "model", model)
    out.insert(0, "target_ssp", scenario)
    out.insert(2, "source_variable", variable_dir)
    return out


def merge_variable_tables(variable_tables: list[pd.DataFrame]) -> pd.DataFrame:
    if not variable_tables:
        return pd.DataFrame()
    stacked = pd.concat(variable_tables, ignore_index=True)
    metric_cols = [
        c
        for c in stacked.columns
        if c not in {"target_ssp", "model", "source_variable", "year"}
    ]

    def first_non_null(series: pd.Series) -> float:
        values = series.dropna()
        if values.empty:
            return np.nan
        return float(values.iloc[0])

    merged = (
        stacked.groupby(["target_ssp", "model", "year"], as_index=False)[metric_cols]
        .agg(first_non_null)
        .sort_values(["target_ssp", "model", "year"])
        .reset_index(drop=True)
    )
    return merged


def era5_reference_summary() -> pd.DataFrame:
    nc = READ_ROOT / "data_processed" / "climate" / "era5_land_annual_growing_season_climate_2001_2024_nw_bbox.nc"
    ds = xr.open_dataset(nc)
    metric_vars = [
        "precip_mm_year",
        "precip_mm_growing_season",
        "t2m_degC_year_mean",
        "t2m_degC_growing_season_mean",
        "ssrd_MJ_m2_year",
        "ssrd_MJ_m2_growing_season",
        "monthly_precip_max_mm",
        "monthly_t2m_max_degC",
        "monthly_t2m_min_degC",
    ]
    rows = []
    for var in metric_vars:
        if var not in ds:
            continue
        da = weighted_spatial_mean(ds[var])
        values = da.to_numpy().astype("float64")
        rows.append(
            {
                "metric": var,
                "era5_2001_2024_mean": float(np.nanmean(values)),
                "era5_2001_2024_sd": float(np.nanstd(values, ddof=1)),
            }
        )
    ds.close()
    return pd.DataFrame(rows)


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    CHECK_DIR.mkdir(parents=True, exist_ok=True)

    variable_tables = []
    file_rows = []
    for scenario in SCENARIOS:
        for variable_dir in CORE_VARIABLES:
            base = RAW_ROOT / scenario / variable_dir
            for model_dir in sorted(base.iterdir()) if base.exists() else []:
                if not model_dir.is_dir():
                    continue
                model = model_dir.name
                zips = sorted(model_dir.glob("*.zip"))
                if not zips:
                    continue
                model_parts = []
                for zip_path in zips:
                    try:
                        part = process_zip(zip_path, variable_dir, scenario, model)
                        model_parts.append(part)
                        file_rows.append(
                            {
                                "target_ssp": scenario,
                                "model": model,
                                "source_variable": variable_dir,
                                "zip_file": display_path(zip_path),
                                "status": "ok",
                            }
                        )
                    except Exception as exc:  # noqa: BLE001
                        file_rows.append(
                            {
                                "target_ssp": scenario,
                                "model": model,
                                "source_variable": variable_dir,
                                "zip_file": display_path(zip_path),
                                "status": "failed",
                                "error": repr(exc),
                            }
                        )
                if model_parts:
                    variable_tables.append(pd.concat(model_parts, ignore_index=True))

    annual = merge_variable_tables(variable_tables)
    metric_cols = [c for c in annual.columns if c not in {"target_ssp", "model", "year"}]
    annual_path = OUT_DIR / "phase8_cmip6_future_climate_annual_model_metrics_2030_2100.csv"
    annual.to_csv(annual_path, index=False, encoding="utf-8-sig")

    snapshots = annual[annual["year"].isin(SNAPSHOT_YEARS)].copy()
    snapshot_path = OUT_DIR / "phase8_cmip6_future_climate_snapshot_model_metrics.csv"
    snapshots.to_csv(snapshot_path, index=False, encoding="utf-8-sig")

    ensemble_rows = []
    for (ssp, year), group in annual.groupby(["target_ssp", "year"]):
        row = {"target_ssp": ssp, "year": int(year), "gcm_count": int(group["model"].nunique())}
        for metric in metric_cols:
            row[f"{metric}_mean"] = float(group[metric].mean())
            row[f"{metric}_sd"] = float(group[metric].std(ddof=1))
            row[f"{metric}_p05"] = float(group[metric].quantile(0.05))
            row[f"{metric}_p95"] = float(group[metric].quantile(0.95))
        ensemble_rows.append(row)
    ensemble = pd.DataFrame(ensemble_rows).sort_values(["target_ssp", "year"])
    ensemble_path = OUT_DIR / "phase8_cmip6_future_climate_annual_ensemble_summary.csv"
    ensemble.to_csv(ensemble_path, index=False, encoding="utf-8-sig")

    ensemble_snapshots = ensemble[ensemble["year"].isin(SNAPSHOT_YEARS)].copy()
    ensemble_snapshot_path = CHECK_DIR / "phase8_cmip6_future_climate_snapshot_ensemble_summary.csv"
    ensemble_snapshots.to_csv(ensemble_snapshot_path, index=False, encoding="utf-8-sig")

    era5_ref = era5_reference_summary()
    ref_path = CHECK_DIR / "phase8_cmip6_era5_reference_climatology_2001_2024.csv"
    era5_ref.to_csv(ref_path, index=False, encoding="utf-8-sig")

    inventory = pd.DataFrame(file_rows)
    inventory_path = CHECK_DIR / "phase8_cmip6_future_climate_processing_inventory.csv"
    inventory.to_csv(inventory_path, index=False, encoding="utf-8-sig")

    lines = [
        "# Phase 8.1 CMIP6 future climate processing",
        "",
        "## Status",
        "",
        "CMIP6 future climate files were read from downloaded CDS zip bundles, converted to project climate covariate units, aggregated to annual and growing-season metrics, and summarized across the GCM ensemble.",
        "",
        "Superseded status note: this early raw-CMIP6 processing report was followed by historical-CMIP6 download and model-specific ERA5-Land delta mapping. Current future screening should be described as delta-mapped CMIP6 input; stronger gridded quantile mapping remains optional.",
        "",
        "## Outputs",
        "",
        f"- Annual model metrics: `{annual_path.relative_to(ROOT)}`",
        f"- Snapshot model metrics: `{snapshot_path.relative_to(ROOT)}`",
        f"- Annual ensemble summary: `{ensemble_path.relative_to(ROOT)}`",
        f"- Snapshot ensemble summary: `{ensemble_snapshot_path.relative_to(ROOT)}`",
        f"- ERA5 reference climatology: `{ref_path.relative_to(ROOT)}`",
        "",
        "## Guardrail",
        "",
        "These climate covariates unlock the next H1/H4 modeling step, but they do not by themselves prove future carbon gain or net climate benefit. Future NPP/fBNPP/Delta Cgrass still must be modeled and then compared with grazing SOC loss and livestock CH4/N2O emissions.",
    ]
    report_path = CHECK_DIR / "phase8_cmip6_future_climate_processing_report.md"
    report_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    print(annual_path)
    print(ensemble_snapshot_path)
    print(report_path)


if __name__ == "__main__":
    main()
