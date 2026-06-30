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
HISTORICAL_EXPERIMENT = "historical"
HISTORICAL_YEARS = list(range(2001, 2015))
SCENARIOS = ["ssp126", "ssp245", "ssp370", "ssp585"]
SNAPSHOT_YEARS = [2030, 2050, 2070, 2100]
GROWING_MONTHS = {4, 5, 6, 7, 8, 9, 10}

CORE_VARIABLES = {
    "near_surface_air_temperature": {
        "cmip_var": "tas",
        "kind": "temperature_mean",
    },
    "daily_maximum_near_surface_air_temperature": {
        "cmip_var": "tasmax",
        "kind": "temperature_max",
    },
    "daily_minimum_near_surface_air_temperature": {
        "cmip_var": "tasmin",
        "kind": "temperature_min",
    },
    "precipitation": {
        "cmip_var": "pr",
        "kind": "precip_flux",
    },
    "surface_downwelling_shortwave_radiation": {
        "cmip_var": "rsds",
        "kind": "radiation_flux",
    },
}

ADDITIVE_METRICS = {
    "t2m_degC_year_mean",
    "t2m_degC_growing_season_mean",
    "monthly_t2m_max_degC",
    "monthly_t2m_min_degC",
}

MULTIPLICATIVE_METRICS = {
    "precip_mm_year",
    "precip_mm_growing_season",
    "monthly_precip_max_mm",
    "ssrd_MJ_m2_year",
    "ssrd_MJ_m2_growing_season",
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


def process_zip(zip_path: Path, variable_dir: str, model: str) -> pd.DataFrame:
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
    out.insert(1, "source_variable", variable_dir)
    return out


def merge_variable_tables(variable_tables: list[pd.DataFrame]) -> pd.DataFrame:
    if not variable_tables:
        return pd.DataFrame()
    stacked = pd.concat(variable_tables, ignore_index=True)
    metric_cols = [c for c in stacked.columns if c not in {"model", "source_variable", "year"}]

    def first_non_null(series: pd.Series) -> float:
        values = series.dropna()
        if values.empty:
            return np.nan
        return float(values.iloc[0])

    return (
        stacked.groupby(["model", "year"], as_index=False)[metric_cols]
        .agg(first_non_null)
        .sort_values(["model", "year"])
        .reset_index(drop=True)
    )


def era5_reference_by_year() -> pd.DataFrame:
    nc = READ_ROOT / "data_processed" / "climate" / "era5_land_annual_growing_season_climate_2001_2024_nw_bbox.nc"
    ds = xr.open_dataset(nc)
    rows = []
    for year in HISTORICAL_YEARS:
        row = {"year": year}
        for metric in ADDITIVE_METRICS | MULTIPLICATIVE_METRICS:
            if metric not in ds:
                continue
            da = weighted_spatial_mean(ds[metric].sel(year=year))
            row[metric] = float(da.to_numpy())
        rows.append(row)
    ds.close()
    return pd.DataFrame(rows)


def process_historical_zips() -> tuple[pd.DataFrame, pd.DataFrame]:
    variable_tables = []
    file_rows = []
    for variable_dir in CORE_VARIABLES:
        base = RAW_ROOT / HISTORICAL_EXPERIMENT / variable_dir
        for model_dir in sorted(base.iterdir()) if base.exists() else []:
            if not model_dir.is_dir():
                continue
            model = model_dir.name
            model_parts = []
            for zip_path in sorted(model_dir.glob("*.zip")):
                try:
                    part = process_zip(zip_path, variable_dir, model)
                    part = part[part["year"].isin(HISTORICAL_YEARS)].copy()
                    model_parts.append(part)
                    file_rows.append(
                        {
                            "model": model,
                            "source_variable": variable_dir,
                            "zip_file": display_path(zip_path),
                            "status": "ok",
                            "rows": len(part),
                        }
                    )
                except Exception as exc:  # noqa: BLE001
                    file_rows.append(
                        {
                            "model": model,
                            "source_variable": variable_dir,
                            "zip_file": display_path(zip_path),
                            "status": "failed",
                            "rows": 0,
                            "error": repr(exc),
                        }
                    )
            if model_parts:
                variable_tables.append(pd.concat(model_parts, ignore_index=True))
    return merge_variable_tables(variable_tables), pd.DataFrame(file_rows)


def build_delta_table(historical: pd.DataFrame, era5: pd.DataFrame) -> pd.DataFrame:
    if historical.empty:
        return pd.DataFrame()
    metric_cols = [c for c in historical.columns if c not in {"model", "year"}]
    era5_means = era5[metric_cols].mean(numeric_only=True)
    rows = []
    for model, group in historical.groupby("model"):
        row = {"model": model, "historical_year_start": min(HISTORICAL_YEARS), "historical_year_end": max(HISTORICAL_YEARS)}
        for metric in metric_cols:
            model_mean = float(group[metric].mean())
            era_mean = float(era5_means[metric])
            row[f"{metric}_cmip_historical_mean"] = model_mean
            row[f"{metric}_era5_mean"] = era_mean
            if metric in ADDITIVE_METRICS:
                row[f"{metric}_delta_add"] = era_mean - model_mean
                row[f"{metric}_ratio_mult"] = np.nan
            elif metric in MULTIPLICATIVE_METRICS:
                row[f"{metric}_delta_add"] = np.nan
                row[f"{metric}_ratio_mult"] = era_mean / model_mean if model_mean > 0 else np.nan
        rows.append(row)
    return pd.DataFrame(rows).sort_values("model")


def apply_delta_correction(future: pd.DataFrame, deltas: pd.DataFrame) -> pd.DataFrame:
    corrected = future.copy()
    delta_by_model = deltas.set_index("model")
    for idx, row in corrected.iterrows():
        model = row["model"]
        if model not in delta_by_model.index:
            continue
        drow = delta_by_model.loc[model]
        for metric in ADDITIVE_METRICS:
            if metric in corrected.columns and f"{metric}_delta_add" in drow:
                corrected.at[idx, metric] = row[metric] + drow[f"{metric}_delta_add"]
        for metric in MULTIPLICATIVE_METRICS:
            if metric in corrected.columns and f"{metric}_ratio_mult" in drow:
                ratio = drow[f"{metric}_ratio_mult"]
                if pd.notna(ratio):
                    corrected.at[idx, metric] = row[metric] * ratio
    corrected["bias_correction_method"] = "historical_delta_mapping_era5_2001_2014"
    return corrected


def ensemble_summary(annual: pd.DataFrame) -> pd.DataFrame:
    metric_cols = [
        c
        for c in annual.columns
        if c not in {"target_ssp", "model", "year", "bias_correction_method"}
    ]
    rows = []
    for (ssp, year), group in annual.groupby(["target_ssp", "year"]):
        row = {"target_ssp": ssp, "year": int(year), "gcm_count": int(group["model"].nunique())}
        for metric in metric_cols:
            row[f"{metric}_mean"] = float(group[metric].mean())
            row[f"{metric}_sd"] = float(group[metric].std(ddof=1))
            row[f"{metric}_p05"] = float(group[metric].quantile(0.05))
            row[f"{metric}_p95"] = float(group[metric].quantile(0.95))
        rows.append(row)
    return pd.DataFrame(rows).sort_values(["target_ssp", "year"])


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    CHECK_DIR.mkdir(parents=True, exist_ok=True)

    historical, inventory = process_historical_zips()
    historical_path = OUT_DIR / "phase8_cmip6_historical_climate_annual_model_metrics_2001_2014.csv"
    historical.to_csv(historical_path, index=False, encoding="utf-8-sig")

    inventory_path = CHECK_DIR / "phase8_cmip6_historical_climate_processing_inventory.csv"
    inventory.to_csv(inventory_path, index=False, encoding="utf-8-sig")

    era5 = era5_reference_by_year()
    era5_path = CHECK_DIR / "phase8_era5_reference_climatology_for_cmip6_bias_correction_2001_2014.csv"
    era5.to_csv(era5_path, index=False, encoding="utf-8-sig")

    future_path = OUT_DIR / "phase8_cmip6_future_climate_annual_model_metrics_2030_2100.csv"
    deltas_path = CHECK_DIR / "phase8_cmip6_historical_delta_mapping_parameters_2001_2014.csv"
    corrected_path = OUT_DIR / "phase8_cmip6_future_climate_annual_model_metrics_delta_corrected_2030_2100.csv"
    corrected_snapshot_path = OUT_DIR / "phase8_cmip6_future_climate_snapshot_model_metrics_delta_corrected.csv"
    ensemble_path = OUT_DIR / "phase8_cmip6_future_climate_annual_ensemble_summary_delta_corrected.csv"
    ensemble_snapshot_path = CHECK_DIR / "phase8_cmip6_future_climate_snapshot_ensemble_summary_delta_corrected.csv"

    status = "blocked_no_historical_files" if historical.empty else "ok"
    deltas = pd.DataFrame()
    if not historical.empty and future_path.exists():
        future = pd.read_csv(future_path)
        deltas = build_delta_table(historical, era5)
        deltas.to_csv(deltas_path, index=False, encoding="utf-8-sig")
        corrected = apply_delta_correction(future, deltas)
        corrected.to_csv(corrected_path, index=False, encoding="utf-8-sig")
        corrected[corrected["year"].isin(SNAPSHOT_YEARS)].to_csv(
            corrected_snapshot_path, index=False, encoding="utf-8-sig"
        )
        ensemble = ensemble_summary(corrected)
        ensemble.to_csv(ensemble_path, index=False, encoding="utf-8-sig")
        ensemble[ensemble["year"].isin(SNAPSHOT_YEARS)].to_csv(
            ensemble_snapshot_path, index=False, encoding="utf-8-sig"
        )

    lines = [
        "# Phase 8 CMIP6 Historical Bias Correction",
        "",
        f"Status: `{status}`",
        "",
        "This script reads matching `historical` CMIP6 monthly CDS zip files for 2001-2014, aggregates them with the same area-weighted annual/growing-season metrics as the future CMIP6 pipeline, and applies model-specific delta mapping against ERA5-Land over the available historical overlap.",
        "",
        "## Outputs",
        "",
        f"- Historical annual model metrics: `{historical_path.relative_to(ROOT)}`",
        f"- Historical processing inventory: `{inventory_path.relative_to(ROOT)}`",
        f"- ERA5 correction reference: `{era5_path.relative_to(ROOT)}`",
    ]
    if status == "ok":
        lines.extend(
            [
                f"- Delta parameters: `{deltas_path.relative_to(ROOT)}`",
                f"- Delta-corrected future annual model metrics: `{corrected_path.relative_to(ROOT)}`",
                f"- Delta-corrected future snapshot model metrics: `{corrected_snapshot_path.relative_to(ROOT)}`",
                f"- Delta-corrected future ensemble summary: `{ensemble_path.relative_to(ROOT)}`",
                f"- Delta-corrected future snapshot ensemble summary: `{ensemble_snapshot_path.relative_to(ROOT)}`",
                "",
                "## Guardrail",
                "",
                "This is model-specific delta mapping, not full gridded quantile mapping. Quantile mapping would require retaining monthly gridded historical and reference distributions and should be treated as a later refinement if reviewers require distributional correction.",
            ]
        )
    else:
        lines.extend(
            [
                "",
                "## Blocker",
                "",
                "No local historical CMIP6 zip files were found under `data_raw/cmip6/cds/historical/`. Download matching historical runs first, then rerun this script.",
            ]
        )
    report_path = CHECK_DIR / "phase8_cmip6_historical_bias_correction_report.md"
    report_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    print(report_path)


if __name__ == "__main__":
    main()
