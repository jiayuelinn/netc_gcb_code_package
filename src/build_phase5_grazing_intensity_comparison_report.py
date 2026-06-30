from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import rasterio


ROOT = Path(__file__).resolve().parents[1]
ALLOC_SUMMARY = ROOT / "outputs" / "checks" / "phase5_livestock_intensity_2020_allocation_summary.csv"
THRESHOLDS = ROOT / "data_processed" / "livestock" / "grazing_intensity_thresholds_2020.csv"
INTENSITY_RASTER = ROOT / "data_processed" / "livestock" / "grazing_intensity_sheep_unit_per_grassland_km2_2020.tif"
CLASS_RASTER = ROOT / "data_processed" / "livestock" / "grazing_intensity_class_light_moderate_heavy_2020.tif"
OUT_DIR = ROOT / "outputs" / "checks"


def raster_stats(path: Path) -> dict[str, float]:
    with rasterio.open(path) as src:
        arr = src.read(1).astype("float64")
        nodata = src.nodata
    valid = np.isfinite(arr)
    if nodata is not None:
        valid &= arr != nodata
    valid &= arr > 0
    values = arr[valid]
    return {
        "valid_pixels": int(values.size),
        "mean": float(np.nanmean(values)),
        "median": float(np.nanmedian(values)),
        "p05": float(np.nanpercentile(values, 5)),
        "p25": float(np.nanpercentile(values, 25)),
        "p75": float(np.nanpercentile(values, 75)),
        "p95": float(np.nanpercentile(values, 95)),
        "max": float(np.nanmax(values)),
    }


def class_distribution(path: Path) -> pd.DataFrame:
    with rasterio.open(path) as src:
        arr = src.read(1)
    values, counts = np.unique(arr[arr > 0], return_counts=True)
    names = {1: "light", 2: "moderate", 3: "heavy"}
    total = counts.sum()
    return pd.DataFrame(
        {
            "class_id": values.astype(int),
            "class_name": [names.get(int(v), "unknown") for v in values],
            "pixels": counts.astype(int),
            "share": counts / total,
        }
    )


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    allocation = pd.read_csv(ALLOC_SUMMARY)
    thresholds = pd.read_csv(THRESHOLDS)
    intensity = raster_stats(INTENSITY_RASTER)
    classes = class_distribution(CLASS_RASTER)

    allocation["expected_study_heads_by_glw_share"] = (
        allocation["province_heads"] * allocation["study_area_share_by_glw"]
    )
    allocation["allocation_error_heads"] = (
        allocation["allocated_heads_to_study_grassland"] - allocation["expected_study_heads_by_glw_share"]
    )
    allocation["allocation_error_fraction"] = allocation["allocation_error_heads"] / allocation[
        "expected_study_heads_by_glw_share"
    ].replace(0, np.nan)

    animal_compare = (
        allocation.groupby("animal")
        .agg(
            province_heads=("province_heads", "sum"),
            expected_study_heads=("expected_study_heads_by_glw_share", "sum"),
            allocated_heads=("allocated_heads_to_study_grassland", "sum"),
            allocated_sheep_units=("allocated_sheep_units", "sum"),
            mean_study_area_share_by_glw=("study_area_share_by_glw", "mean"),
            max_abs_allocation_error_fraction=("allocation_error_fraction", lambda x: float(np.nanmax(np.abs(x)))),
        )
        .reset_index()
    )
    province_compare = (
        allocation.groupby("province_name")
        .agg(
            province_heads=("province_heads", "sum"),
            expected_study_heads=("expected_study_heads_by_glw_share", "sum"),
            allocated_heads=("allocated_heads_to_study_grassland", "sum"),
            allocated_sheep_units=("allocated_sheep_units", "sum"),
            mean_study_area_share_by_glw=("study_area_share_by_glw", "mean"),
            max_abs_allocation_error_fraction=("allocation_error_fraction", lambda x: float(np.nanmax(np.abs(x)))),
        )
        .reset_index()
    )

    animal_compare.to_csv(OUT_DIR / "phase5_grazing_intensity_comparison_by_animal.csv", index=False, encoding="utf-8-sig")
    province_compare.to_csv(
        OUT_DIR / "phase5_grazing_intensity_comparison_by_province.csv",
        index=False,
        encoding="utf-8-sig",
    )
    classes.to_csv(OUT_DIR / "phase5_grazing_intensity_class_distribution_2020.csv", index=False, encoding="utf-8-sig")

    max_error = float(np.nanmax(np.abs(allocation["allocation_error_fraction"])))
    lines = [
        "# Phase 5.1 grazing intensity comparison",
        "",
        "This compares the 2020 grazing-intensity layer with currently available reference information: provincial livestock inventory totals and GLW4 spatial weights. No independent local literature threshold table has been ingested yet, so literature-threshold comparison remains a sensitivity gap.",
        "",
        "## Inventory And GLW Consistency",
        "",
        f"- Allocation rows checked: {len(allocation)}",
        f"- Maximum absolute allocation error after GLW study-area share scaling: {max_error:.3e}",
        f"- Mean GLW study-area share across province-animal rows: {allocation['study_area_share_by_glw'].mean():.4f}",
        f"- Minimum GLW study-area share: {allocation['study_area_share_by_glw'].min():.4f}",
        f"- Maximum GLW study-area share: {allocation['study_area_share_by_glw'].max():.4f}",
        "",
        "## Intensity Distribution QC",
        "",
        f"- Valid pixels: {intensity['valid_pixels']:,}",
        f"- Mean: {intensity['mean']:.3f} sheep unit km-2 grassland",
        f"- Median: {intensity['median']:.3f} sheep unit km-2 grassland",
        f"- P05-P95: {intensity['p05']:.3f}-{intensity['p95']:.3f} sheep unit km-2 grassland",
        f"- Maximum: {intensity['max']:.3f} sheep unit km-2 grassland",
        "",
        "## Light/Moderate/Heavy Class Check",
        "",
    ]
    for _, row in thresholds.iterrows():
        lines.append(
            f"- {row['class_name']}: {float(row['min_su_km2']):.3f}-{float(row['max_su_km2']):.3f} sheep unit km-2; {int(row['pixels']):,} pixels"
        )
    lines.extend(
        [
            "",
            "## Literature Comparison Status",
            "",
            "- Current threshold classes are data-driven terciles, not literature-calibrated thresholds.",
            "- Ren et al. is already assigned to the later SOC response-model step; it should be used to connect grazing class/intensity to SOC loss, not to claim that the tercile thresholds are universal management thresholds.",
            "- Final H2 inference should add a sensitivity branch with literature or management-standard thresholds once exact values are extracted.",
            "",
            "## Outputs",
            "",
            "- `outputs/checks/phase5_grazing_intensity_comparison_by_animal.csv`",
            "- `outputs/checks/phase5_grazing_intensity_comparison_by_province.csv`",
            "- `outputs/checks/phase5_grazing_intensity_class_distribution_2020.csv`",
            "",
            "## Guardrail",
            "",
            "The comparison supports using the 2020 layer as a baseline grazing-pressure surface. It does not prove SOC loss or net climate loss; those require the Phase 5.2/5.3 soil-carbon baseline and grazing-response model.",
        ]
    )
    (OUT_DIR / "phase5_grazing_intensity_comparison_report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(OUT_DIR / "phase5_grazing_intensity_comparison_report.md")


if __name__ == "__main__":
    main()
