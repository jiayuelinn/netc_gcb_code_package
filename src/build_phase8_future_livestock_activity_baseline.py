from __future__ import annotations

import csv
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

for base in map(Path, sys.path):
    candidate = base / "rasterio" / "proj_data"
    if (candidate / "proj.db").exists():
        os.environ.setdefault("PROJ_LIB", str(candidate))
        os.environ.setdefault("PROJ_DATA", str(candidate))
        break

import rasterio
from rasterio.crs import CRS
from rasterio.enums import Resampling
from rasterio.warp import reproject


ROOT = Path(__file__).resolve().parents[1]
TEMPLATE = ROOT / "data_interim" / "spatial_base" / "study_area_mask_1km_epsg6933.tif"
POP_ZIP_DIR = ROOT / "data_raw" / "population" / "worldpop_futurepop_ssp_1km_v0_2"
POP_OUT_DIR = ROOT / "data_interim" / "population" / "worldpop_futurepop_ssp_1km_epsg6933"
CHECK_DIR = ROOT / "outputs" / "checks"

FUTURE_COVARIATE_BRIDGE = CHECK_DIR / "phase8_future_livestock_activity_covariate_bridge.csv"
HISTORICAL_GRAZING = CHECK_DIR / "phase5_historical_grazing_intensity_and_loss_summary_2001_2024.csv"
HISTORICAL_STATS = ROOT / "data_processed" / "livestock" / "livestock_statistics_province_2001_2024_interim.csv"
IAM_SCALERS = ROOT / "data_interim" / "iam" / "iam_livestock_pressure_scalers_selected_2030_2100.csv"

TARGET_CRS = CRS.from_epsg(6933)
NODATA = -9999.0
FUTURE_YEARS = list(range(2030, 2101))

SCENARIOS = {
    "ssp126": {"demographic_ssp": "SSP1", "zip": "FuturePop_SSP1_1km_v0_2.zip"},
    "ssp245": {"demographic_ssp": "SSP2", "zip": "FuturePop_SSP2_1km_v0_2.zip"},
    "ssp370": {"demographic_ssp": "SSP3", "zip": "FuturePop_SSP3_1km_v0_2.zip"},
    "ssp585": {"demographic_ssp": "SSP5", "zip": "FuturePop_SSP5_1km_v0_2.zip"},
}


def template_meta() -> tuple[dict, np.ndarray]:
    with rasterio.open(TEMPLATE) as src:
        profile = src.profile.copy()
        mask = src.read(1) == 1
    profile.update(crs=TARGET_CRS)
    return profile, mask


def write_raster(path: Path, arr: np.ndarray, profile: dict) -> None:
    out_profile = profile.copy()
    out_profile.update(
        driver="GTiff",
        count=1,
        dtype="float32",
        nodata=NODATA,
        compress="deflate",
        tiled=True,
        blockxsize=256,
        blockysize=256,
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    with rasterio.open(path, "w", **out_profile) as dst:
        dst.write(np.where(np.isfinite(arr), arr, NODATA).astype("float32"), 1)


def population_uri(target_ssp: str, year: int) -> str:
    meta = SCENARIOS[target_ssp]
    demographic_ssp = meta["demographic_ssp"]
    zip_path = (POP_ZIP_DIR / meta["zip"]).resolve().as_posix()
    member = f"FuturePop_{demographic_ssp}_1km_v0_2/FuturePop_{demographic_ssp}_{year}_1km_v0_2.tif"
    return f"/vsizip/{zip_path}/{member}"


def available_population_years(target_ssp: str) -> list[int]:
    # FuturePop v0.2 is distributed at five-year steps. These tabular
    # covariates are interpolated to annual rows downstream.
    return list(range(2030, 2101, 5))


def reproject_population(target_ssp: str, year: int, profile: dict, mask: np.ndarray) -> dict:
    uri = population_uri(target_ssp, year)
    dst = np.full((profile["height"], profile["width"]), NODATA, dtype="float32")
    with rasterio.open(uri) as src:
        reproject(
            source=rasterio.band(src, 1),
            destination=dst,
            src_transform=src.transform,
            src_crs=CRS.from_epsg(4326),
            src_nodata=src.nodata,
            dst_transform=profile["transform"],
            dst_crs=TARGET_CRS,
            dst_nodata=NODATA,
            resampling=Resampling.average,
        )

    arr = np.where(mask & np.isfinite(dst) & (dst != NODATA), dst, np.nan).astype("float32")
    out_path = POP_OUT_DIR / f"future_population_{target_ssp}_{year}_epsg6933_1km_proxy.tif"
    write_raster(out_path, arr, profile)

    valid = np.isfinite(arr)
    return {
        "target_ssp": target_ssp,
        "year": year,
        "demographic_ssp": SCENARIOS[target_ssp]["demographic_ssp"],
        "aligned_population_proxy": str(out_path.relative_to(ROOT)),
        "population_proxy_sum": float(np.nansum(arr)),
        "population_proxy_mean": float(np.nanmean(arr)),
        "population_proxy_p50": float(np.nanpercentile(arr, 50)),
        "population_proxy_p95": float(np.nanpercentile(arr, 95)),
        "valid_pixels": int(valid.sum()),
    }


def build_population_covariates() -> pd.DataFrame:
    profile, mask = template_meta()
    rows = []
    for target_ssp in SCENARIOS:
        for year in available_population_years(target_ssp):
            rows.append(reproject_population(target_ssp, year, profile, mask))
    return pd.DataFrame(rows)


def annualize_numeric_by_ssp(df: pd.DataFrame, years: list[int], path_columns: set[str] | None = None) -> pd.DataFrame:
    path_columns = path_columns or set()
    annual_rows: list[dict[str, object]] = []
    for ssp, subset in df.groupby("target_ssp", sort=True):
        subset = subset.copy()
        subset["year"] = pd.to_numeric(subset["year"], errors="coerce")
        subset = subset.dropna(subset=["year"]).sort_values("year")
        source_years = subset["year"].to_numpy(dtype=float)
        for year in years:
            exact = subset[subset["year"].eq(year)]
            if not exact.empty:
                row = exact.iloc[0].to_dict()
                row["annualization_status"] = "exact_source_year"
                row["source_year_for_paths"] = year
                annual_rows.append(row)
                continue
            nearest_idx = int(np.argmin(np.abs(source_years - year)))
            nearest = subset.iloc[nearest_idx]
            row: dict[str, object] = {"target_ssp": ssp, "year": year}
            for col in subset.columns:
                if col in {"target_ssp", "year"}:
                    continue
                vals = pd.to_numeric(subset[col], errors="coerce")
                if col in path_columns:
                    row[col] = nearest[col]
                elif vals.notna().sum() >= 2:
                    row[col] = float(np.interp(year, source_years, vals.to_numpy(dtype=float)))
                elif vals.notna().sum() == 1:
                    row[col] = float(vals.dropna().iloc[0])
                else:
                    row[col] = nearest[col]
            row["annualization_status"] = "linear_interpolated_numeric_nearest_path"
            row["source_year_for_paths"] = int(nearest["year"])
            annual_rows.append(row)
    return pd.DataFrame(annual_rows).sort_values(["target_ssp", "year"]).reset_index(drop=True)


def historical_baseline_relation() -> tuple[pd.DataFrame, pd.DataFrame]:
    hist = pd.read_csv(HISTORICAL_GRAZING)
    hist = hist[
        [
            "year",
            "grass_area_km2",
            "mean_intensity_su_km2",
            "median_intensity_su_km2",
            "total_sheep_units",
        ]
    ].copy()
    for col in hist.columns:
        if col != "year":
            hist[col] = pd.to_numeric(hist[col], errors="coerce")

    stats = pd.read_csv(HISTORICAL_STATS)
    husbandry = (
        stats[stats["variable"] == "husbandry_gross_output_100m_cny"]
        .assign(value=lambda d: pd.to_numeric(d["value"], errors="coerce"))
        .groupby("year", as_index=False)["value"]
        .sum()
        .rename(columns={"value": "husbandry_gross_output_100m_cny_sum"})
    )
    hist = hist.merge(husbandry, on="year", how="left")
    hist["sheep_units_per_grass_km2_total"] = hist["total_sheep_units"] / hist["grass_area_km2"]
    hist["ln_total_sheep_units"] = np.log(hist["total_sheep_units"])
    hist["ln_grass_area_km2"] = np.log(hist["grass_area_km2"])
    hist["ln_husbandry_output"] = np.log(hist["husbandry_gross_output_100m_cny_sum"])

    rows = []

    def add_regression(name: str, data: pd.DataFrame, xcols: list[str]) -> None:
        d = data.dropna(subset=["ln_total_sheep_units", *xcols]).copy()
        if len(d) < len(xcols) + 3:
            rows.append(
                {
                    "model": name,
                    "n_years": len(d),
                    "status": "not_enough_years",
                    "note": "Insufficient historical covariate coverage for a stable relation.",
                }
            )
            return
        y = d["ln_total_sheep_units"].to_numpy(dtype=float)
        x = np.column_stack([np.ones(len(d)), *[d[c].to_numpy(dtype=float) for c in xcols]])
        coef, *_ = np.linalg.lstsq(x, y, rcond=None)
        pred = x @ coef
        ss_res = float(np.sum((y - pred) ** 2))
        ss_tot = float(np.sum((y - y.mean()) ** 2))
        rows.append(
            {
                "model": name,
                "n_years": len(d),
                "status": "fit_for_diagnostic_only",
                "r2": 1.0 - ss_res / ss_tot if ss_tot else np.nan,
                "intercept": coef[0],
                **{f"coef_{col}": coef[i + 1] for i, col in enumerate(xcols)},
                "note": "Diagnostic relation only; not used as a causal livestock projection because historical gridded population/GDP covariates are absent.",
            }
        )

    add_regression("log_sheep_units_vs_grass_area_2001_2024", hist, ["ln_grass_area_km2"])
    add_regression(
        "log_sheep_units_vs_grass_area_husbandry_output_2010_2024",
        hist,
        ["ln_grass_area_km2", "ln_husbandry_output"],
    )

    baseline_2020 = hist.loc[hist["year"] == 2020].iloc[0]
    baseline_2024 = hist.loc[hist["year"] == 2024].iloc[0]
    years_span = int(baseline_2024["year"] - baseline_2020["year"])
    rows.append(
        {
            "model": "baseline_anchor",
            "status": "usable",
            "baseline_year_for_iam_scaler": 2020,
            "baseline_2020_sheep_units": baseline_2020["total_sheep_units"],
            "baseline_2020_grass_area_km2": baseline_2020["grass_area_km2"],
            "latest_observed_year": 2024,
            "latest_2024_sheep_units": baseline_2024["total_sheep_units"],
            "latest_2024_grass_area_km2": baseline_2024["grass_area_km2"],
            "observed_2020_2024_sheep_unit_cagr": (baseline_2024["total_sheep_units"] / baseline_2020["total_sheep_units"]) ** (1 / years_span) - 1,
            "note": "Use 2020 anchor for IAM scaler consistency; keep 2024 as latest observed diagnostic.",
        }
    )
    return hist, pd.DataFrame(rows)


def future_livestock_envelope(augmented_bridge: pd.DataFrame, hist: pd.DataFrame) -> pd.DataFrame:
    iam = pd.read_csv(IAM_SCALERS)
    iam["year"] = pd.to_numeric(iam["year"], errors="coerce").astype("Int64")
    iam["scaler_vs_2020"] = pd.to_numeric(iam["scaler_vs_2020"], errors="coerce")
    iam_snap = iam[iam["year"].isin(FUTURE_YEARS)].dropna(subset=["scaler_vs_2020"]).copy()
    grouped = (
        iam_snap.groupby(["target_ssp", "year"], as_index=False)
        .agg(
            iam_member_count=("scaler_vs_2020", "size"),
            scaler_mean=("scaler_vs_2020", "mean"),
            scaler_p05=("scaler_vs_2020", lambda x: np.percentile(x, 5)),
            scaler_p50=("scaler_vs_2020", "median"),
            scaler_p95=("scaler_vs_2020", lambda x: np.percentile(x, 95)),
            scaler_role_set=("scaler_role", lambda x: "|".join(sorted(set(map(str, x))))),
            model_family_count=("model_family", lambda x: len(set(map(str, x)))),
        )
    )

    baseline_2020 = float(hist.loc[hist["year"] == 2020, "total_sheep_units"].iloc[0])
    latest_2024 = float(hist.loc[hist["year"] == 2024, "total_sheep_units"].iloc[0])

    out = augmented_bridge.merge(grouped, on=["target_ssp", "year"], how="left")
    for col in ["grassland_area_km2", "urban_replacement_area_km2", "population_proxy_sum", "gdp_proxy_sum"]:
        out[col] = pd.to_numeric(out[col], errors="coerce")

    for q in ["p05", "p50", "p95", "mean"]:
        out[f"future_sheep_units_{q}_iam2020_anchor"] = baseline_2020 * out[f"scaler_{q}"]
        out[f"future_grazing_intensity_su_per_grass_km2_{q}"] = (
            out[f"future_sheep_units_{q}_iam2020_anchor"] / out["grassland_area_km2"]
        )

    out["baseline_2020_sheep_units"] = baseline_2020
    out["latest_2024_sheep_units"] = latest_2024
    out["population_proxy_vs_ssp2030"] = out["population_proxy_sum"] / out.groupby("target_ssp")["population_proxy_sum"].transform("first")
    out["gdp_proxy_vs_ssp2030"] = out["gdp_proxy_sum"] / out.groupby("target_ssp")["gdp_proxy_sum"].transform("first")
    out["grass_area_vs_ssp2030"] = out["grassland_area_km2"] / out.groupby("target_ssp")["grassland_area_km2"].transform("first")
    out["urban_area_vs_ssp2030"] = out["urban_replacement_area_km2"] / out.groupby("target_ssp")["urban_replacement_area_km2"].transform("first")
    out["projection_status"] = "self_built_scenario_input_not_observation"
    return out


def write_report(pop: pd.DataFrame, relation: pd.DataFrame, envelope: pd.DataFrame) -> None:
    lines = [
        "# Phase 8.4 future livestock activity baseline",
        "",
        "## Status",
        "",
        "This step completes the first baseline input layer for future livestock activity scenarios. It does not claim an observed future livestock trajectory.",
        "",
        "## Method boundary",
        "",
        "- 2020 historical sheep-unit total is used as the IAM-compatible baseline anchor.",
        "- IAM livestock pressure scalers provide the demand/activity path and uncertainty members.",
        "- Future population, GDP, grassland area and urban replacement area are local covariates for diagnostics and later spatial allocation.",
        "- Historical regressions are diagnostic only because matching 2001-2024 gridded population/GDP covariates are not yet available.",
        "",
        "## Population covariates",
        "",
        f"- Population snapshot rasters generated: {len(pop)}",
    ]
    for _, row in pop.iterrows():
        lines.append(
            f"- {row['target_ssp']} {int(row['year'])}: population proxy sum {row['population_proxy_sum']:.0f}, mean {row['population_proxy_mean']:.2f}"
        )

    lines.extend(["", "## IAM livestock envelope", ""])
    for _, row in envelope.iterrows():
        lines.append(
            f"- {row['target_ssp']} {int(row['year'])}: scaler p50 {row['scaler_p50']:.3f}, "
            f"sheep units p50 {row['future_sheep_units_p50_iam2020_anchor'] / 1e6:.1f} million, "
            f"intensity p50 {row['future_grazing_intensity_su_per_grass_km2_p50']:.1f} SU/km2."
        )

    lines.extend(["", "## Diagnostic relation note", ""])
    for _, row in relation.iterrows():
        if row.get("model") == "baseline_anchor":
            lines.append(
                f"- Baseline anchor: 2020 {row['baseline_2020_sheep_units'] / 1e6:.1f} million sheep units; "
                f"latest 2024 {row['latest_2024_sheep_units'] / 1e6:.1f} million."
            )
        elif row.get("status") == "fit_for_diagnostic_only":
            lines.append(f"- {row['model']}: n={int(row['n_years'])}, R2={row['r2']:.3f}, diagnostic only.")

    path = CHECK_DIR / "phase8_future_livestock_activity_baseline_report.md"
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    CHECK_DIR.mkdir(parents=True, exist_ok=True)
    pop = build_population_covariates()
    pop_path = CHECK_DIR / "phase8_future_population_covariate_summary.csv"
    pop.to_csv(pop_path, index=False, encoding="utf-8-sig")

    bridge = pd.read_csv(FUTURE_COVARIATE_BRIDGE)
    bridge["year"] = pd.to_numeric(bridge["year"], errors="coerce").astype(int)
    bridge_annual = annualize_numeric_by_ssp(
        bridge,
        FUTURE_YEARS,
        path_columns={"grassland_binary", "urban_binary_sedac_replacement", "aligned_gdp_proxy"},
    )
    pop_annual = annualize_numeric_by_ssp(
        pop,
        FUTURE_YEARS,
        path_columns={"aligned_population_proxy"},
    )
    augmented = bridge_annual.merge(pop_annual, on=["target_ssp", "year"], how="left", suffixes=("", "_population"))
    augmented_path = CHECK_DIR / "phase8_future_livestock_activity_covariate_bridge_with_population.csv"
    augmented.to_csv(augmented_path, index=False, encoding="utf-8-sig")

    hist, relation = historical_baseline_relation()
    hist_path = CHECK_DIR / "phase8_historical_livestock_baseline_relation.csv"
    relation_path = CHECK_DIR / "phase8_historical_livestock_relation_diagnostics.csv"
    hist.to_csv(hist_path, index=False, encoding="utf-8-sig")
    relation.to_csv(relation_path, index=False, encoding="utf-8-sig")

    envelope = future_livestock_envelope(augmented, hist)
    envelope_path = CHECK_DIR / "phase8_future_livestock_activity_envelope_2030_2100_snapshots.csv"
    envelope.to_csv(envelope_path, index=False, encoding="utf-8-sig")

    write_report(pop, relation, envelope)
    print(pop_path)
    print(augmented_path)
    print(hist_path)
    print(envelope_path)
    print(CHECK_DIR / "phase8_future_livestock_activity_baseline_report.md")


if __name__ == "__main__":
    main()
