from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
IN_PATH = ROOT / "data_raw" / "iam" / "ar6_public_selected_priority_variables_regions.csv"
OUT_DIR = ROOT / "data_interim" / "iam"
CHECK_DIR = ROOT / "outputs" / "checks"
OUT_PATH = OUT_DIR / "iam_ar6_selected_priority_annual_2030_2100.csv"
SUMMARY_PATH = CHECK_DIR / "iam_ar6_selected_priority_annual_summary.csv"
COVERAGE_PATH = CHECK_DIR / "iam_ar6_selected_priority_annual_coverage_gaps.csv"

TARGET_YEARS = np.arange(2030, 2101)
GROUP_COLS = [
    "target_ssp",
    "mapping_tier",
    "model_family",
    "model",
    "scenario",
    "region",
    "variable",
    "unit",
]
META_COLS = ["Category", "Ssp_family", "warming_2100"]


def previous_year(years: np.ndarray, year: int) -> int | None:
    candidates = years[years <= year]
    return int(candidates.max()) if len(candidates) else None


def next_year(years: np.ndarray, year: int) -> int | None:
    candidates = years[years >= year]
    return int(candidates.min()) if len(candidates) else None


def interpolate_group(keys: tuple, group: pd.DataFrame) -> pd.DataFrame:
    group = group.copy()
    group["year"] = pd.to_numeric(group["year"], errors="coerce")
    group["value"] = pd.to_numeric(group["value"], errors="coerce")
    group = group.dropna(subset=["year", "value"])
    if group.empty:
        return pd.DataFrame()

    # Duplicate year records can occur after target-SSP mapping joins. Average
    # only exact duplicates within the same IAM variable series.
    source = group.groupby("year", as_index=False)["value"].mean().sort_values("year")
    source_years = source["year"].astype(int).to_numpy()
    source_values = source["value"].astype(float).to_numpy()
    original_years = set(source_years.tolist())

    min_year = int(source_years.min())
    max_year = int(source_years.max())

    rows = []
    key_data = dict(zip(GROUP_COLS, keys))
    meta = {
        col: group[col].dropna().iloc[0] if col in group.columns and group[col].notna().any() else ""
        for col in META_COLS
    }
    for year in TARGET_YEARS:
        inside = min_year <= year <= max_year
        is_original = year in original_years
        if inside:
            value = float(np.interp(year, source_years, source_values))
            method = "original" if is_original else "linear_interpolation"
        else:
            value = np.nan
            method = "outside_source_range"
        prev_y = previous_year(source_years, int(year))
        next_y = next_year(source_years, int(year))
        rows.append(
            {
                **key_data,
                **meta,
                "year": int(year),
                "value": value,
                "is_original_iam_year": bool(is_original),
                "is_interpolated": bool(inside and not is_original),
                "interpolation_method": method,
                "source_min_year": min_year,
                "source_max_year": max_year,
                "source_year_previous": prev_y,
                "source_year_next": next_y,
                "outside_source_range": bool(not inside),
            }
        )
    return pd.DataFrame(rows)


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    CHECK_DIR.mkdir(parents=True, exist_ok=True)

    data = pd.read_csv(IN_PATH)
    data = data.dropna(subset=["target_ssp", "mapping_tier", "model", "scenario", "region", "variable"])

    annual_parts = []
    for keys, group in data.groupby(GROUP_COLS, dropna=False, sort=False):
        annual = interpolate_group(keys, group)
        if not annual.empty:
            annual_parts.append(annual)

    annual = pd.concat(annual_parts, ignore_index=True)
    annual.to_csv(OUT_PATH, index=False, encoding="utf-8-sig")

    summary = (
        annual.groupby(["target_ssp", "mapping_tier", "model_family", "region", "variable"])
        .agg(
            n_models=("model", "nunique"),
            n_scenarios=("scenario", "nunique"),
            n_rows=("value", "size"),
            n_original_year_rows=("is_original_iam_year", "sum"),
            n_interpolated_rows=("is_interpolated", "sum"),
            n_outside_source_range=("outside_source_range", "sum"),
            min_year=("year", "min"),
            max_year=("year", "max"),
        )
        .reset_index()
    )
    summary.to_csv(SUMMARY_PATH, index=False, encoding="utf-8-sig")

    gaps = annual[annual["outside_source_range"]].copy()
    gap_summary = (
        gaps.groupby(["target_ssp", "mapping_tier", "model_family", "model", "scenario", "region", "variable", "unit"])
        .agg(
            n_gap_years=("year", "nunique"),
            min_gap_year=("year", "min"),
            max_gap_year=("year", "max"),
            source_min_year=("source_min_year", "min"),
            source_max_year=("source_max_year", "max"),
        )
        .reset_index()
        if not gaps.empty
        else pd.DataFrame(
            columns=[
                "target_ssp",
                "mapping_tier",
                "model_family",
                "model",
                "scenario",
                "region",
                "variable",
                "unit",
                "n_gap_years",
                "min_gap_year",
                "max_gap_year",
                "source_min_year",
                "source_max_year",
            ]
        )
    )
    gap_summary.to_csv(COVERAGE_PATH, index=False, encoding="utf-8-sig")

    print(f"annual rows: {len(annual)}")
    print(f"groups: {len(annual_parts)}")
    print(f"outside source range rows: {int(annual['outside_source_range'].sum())}")
    print(annual["interpolation_method"].value_counts().to_string())


if __name__ == "__main__":
    main()
