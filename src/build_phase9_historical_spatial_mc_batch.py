"""Batch runner for Phase 9 historical raster Monte Carlo.

The per-layer worker is intentionally narrow and resumable. This batch wrapper
runs missing year-depth combinations and combines their summaries.
"""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import rasterio


ROOT = Path(__file__).resolve().parents[1]
WORKER = ROOT / "scripts/build_phase9_historical_2024_topsoil_spatial_mc.py"
CHECK_DIR = ROOT / "outputs/checks"
OUT_DIR = ROOT / "data_processed/netc/historical_uncertainty_mc"
GRASS_DIR = (
    ROOT
    / "data_interim/landcover/mcd12q1_grassland_1km_epsg6933/main_lc_type1_grass/fraction"
)

YEARS = range(2001, 2025)
DEPTHS = ["topsoil_0_30cm", "one_meter_0_100cm"]
COMBINED_SUMMARY = CHECK_DIR / "phase9_historical_spatial_mc_summary_2001_2024.csv"
REPORT = CHECK_DIR / "phase9_historical_spatial_mc_report_2001_2024.md"


def expected_outputs(year: int, depth: str) -> list[Path]:
    return [
        OUT_DIR / f"netc_balance_{depth}_{year}_mc_q05_kgCO2e_m2.tif",
        OUT_DIR / f"netc_balance_{depth}_{year}_mc_q50_kgCO2e_m2.tif",
        OUT_DIR / f"netc_balance_{depth}_{year}_mc_q95_kgCO2e_m2.tif",
        OUT_DIR / f"netc_deficit_probability_{depth}_{year}_mc.tif",
        CHECK_DIR / f"phase9_historical_{year}_{depth}_spatial_mc_summary.csv",
    ]


def is_complete(year: int, depth: str) -> bool:
    paths = expected_outputs(year, depth)
    if not all(path.exists() and path.stat().st_size > 0 for path in paths):
        return False
    try:
        summary = pd.read_csv(paths[-1], usecols=["year", "soil_depth"])
    except Exception:
        return False
    if summary.empty:
        return False
    first = summary.iloc[0]
    return int(first["year"]) == year and str(first["soil_depth"]) == depth


def rasters_complete(year: int, depth: str) -> bool:
    return all(path.exists() and path.stat().st_size > 0 for path in expected_outputs(year, depth)[:-1])


def run_worker(year: int, depth: str) -> None:
    env = os.environ.copy()
    env["PHASE9_YEAR"] = str(year)
    env["PHASE9_DEPTH"] = depth
    print(f"Running spatial MC: year={year}, depth={depth}", flush=True)
    subprocess.run([sys.executable, str(WORKER)], cwd=ROOT, env=env, check=True)


def clean(arr: np.ndarray, nodata: float | int | None) -> np.ndarray:
    out = arr.astype("float64", copy=False)
    if nodata is not None:
        out = np.where(out == nodata, np.nan, out)
    return np.where(np.isfinite(out), out, np.nan)


def rebuild_summary_from_rasters(year: int, depth: str) -> pd.DataFrame:
    prob_path = OUT_DIR / f"netc_deficit_probability_{depth}_{year}_mc.tif"
    q05_path = OUT_DIR / f"netc_balance_{depth}_{year}_mc_q05_kgCO2e_m2.tif"
    q50_path = OUT_DIR / f"netc_balance_{depth}_{year}_mc_q50_kgCO2e_m2.tif"
    q95_path = OUT_DIR / f"netc_balance_{depth}_{year}_mc_q95_kgCO2e_m2.tif"
    grass_path = GRASS_DIR / f"mcd12q1_main_lc_type1_grass_fraction_{year}_epsg6933_1km.tif"

    with rasterio.open(prob_path) as prob_src, rasterio.open(grass_path) as grass_src:
        prob = clean(prob_src.read(1), prob_src.nodata)
        grass = clean(grass_src.read(1), grass_src.nodata)
        pixel_area_m2 = abs(prob_src.transform.a * prob_src.transform.e)

    valid = np.isfinite(prob) & np.isfinite(grass) & (grass > 0)
    area = grass[valid] * pixel_area_m2
    prob_v = prob[valid]
    valid_area_m2 = float(np.sum(area))

    summary = pd.DataFrame(
        [
            {
                "year": year,
                "soil_depth": depth,
                "runs": 1000,
                "valid_grass_area_km2": valid_area_m2 / 1e6,
                "area_weighted_deficit_probability": float(np.sum(prob_v * area) / valid_area_m2),
                "certain_deficit_area_probability_ge_0_95_km2": float(np.sum(area[prob_v >= 0.95]) / 1e6),
                "likely_deficit_area_probability_ge_0_50_km2": float(np.sum(area[prob_v >= 0.50]) / 1e6),
                "possible_surplus_area_probability_lt_0_50_km2": float(np.sum(area[prob_v < 0.50]) / 1e6),
                "q05_raster": str(q05_path.relative_to(ROOT)),
                "q50_raster": str(q50_path.relative_to(ROOT)),
                "q95_raster": str(q95_path.relative_to(ROOT)),
                "deficit_probability_raster": str(prob_path.relative_to(ROOT)),
                "status": "historical_spatial_mc_rebuilt_summary_from_existing_rasters",
            }
        ]
    )
    summary_path = CHECK_DIR / f"phase9_historical_{year}_{depth}_spatial_mc_summary.csv"
    summary.to_csv(summary_path, index=False, encoding="utf-8-sig")
    return summary


def combine_summaries() -> pd.DataFrame:
    rows = []
    for year in YEARS:
        for depth in DEPTHS:
            path = CHECK_DIR / f"phase9_historical_{year}_{depth}_spatial_mc_summary.csv"
            if path.exists():
                rows.append(pd.read_csv(path))
                continue
            raster_set = expected_outputs(year, depth)[:-1]
            if all(p.exists() and p.stat().st_size > 0 for p in raster_set):
                rows.append(rebuild_summary_from_rasters(year, depth))
    if not rows:
        raise RuntimeError("No Phase 9 historical spatial MC summaries found.")
    combined = pd.concat(rows, ignore_index=True).sort_values(["year", "soil_depth"])
    combined.to_csv(COMBINED_SUMMARY, index=False, encoding="utf-8-sig")
    return combined


def write_report(summary: pd.DataFrame, executed: list[tuple[int, str]]) -> None:
    top = summary[summary["soil_depth"].eq("topsoil_0_30cm")]
    meter = summary[summary["soil_depth"].eq("one_meter_0_100cm")]

    lines = [
        "# Phase 9 historical spatial Monte Carlo summary",
        "",
        "This report combines raster Monte Carlo outputs for historical NetC probability and 5-95% interval maps.",
        "",
        "Scope:",
        "- Years: 2001-2024",
        "- Soil depths: topsoil_0_30cm and one_meter_0_100cm",
        "- Runs per year-depth combination: 1,000",
        "",
        "Outputs:",
        f"- Combined summary: `{COMBINED_SUMMARY.relative_to(ROOT)}`",
        f"- Raster directory: `{OUT_DIR.relative_to(ROOT)}`",
        "",
        "Key results:",
        f"- Completed combinations in combined summary: {len(summary)} of {len(YEARS) * len(DEPTHS)}.",
        f"- Newly executed combinations in this batch: {len(executed)}.",
        f"- Topsoil area-weighted deficit probability range: {top['area_weighted_deficit_probability'].min():.3f}-{top['area_weighted_deficit_probability'].max():.3f}.",
        f"- 0-100 cm area-weighted deficit probability range: {meter['area_weighted_deficit_probability'].min():.3f}-{meter['area_weighted_deficit_probability'].max():.3f}.",
        "",
        "Boundary:",
        "This completes historical spatial MC screening under working priors. Future SSP probability maps still need a separate spatial MC because H1, H2, and H3 components come from Phase 8 future proxy layers and activity envelopes.",
    ]
    REPORT.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    CHECK_DIR.mkdir(parents=True, exist_ok=True)
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    executed: list[tuple[int, str]] = []
    for year in YEARS:
        for depth in DEPTHS:
            if is_complete(year, depth):
                print(f"Skipping complete spatial MC: year={year}, depth={depth}", flush=True)
                continue
            if rasters_complete(year, depth):
                print(f"Rebuilding summary from existing rasters: year={year}, depth={depth}", flush=True)
                rebuild_summary_from_rasters(year, depth)
                continue
            run_worker(year, depth)
            executed.append((year, depth))

    summary = combine_summaries()
    write_report(summary, executed)

    print(f"Wrote combined summary: {COMBINED_SUMMARY}")
    print(f"Wrote report: {REPORT}")


if __name__ == "__main__":
    main()
