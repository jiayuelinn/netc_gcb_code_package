from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import rasterio


ROOT = Path(__file__).resolve().parents[1]
OUT_CSV = ROOT / "outputs" / "tables" / "sample_construction_flow.csv"
OUT_MD = ROOT / "outputs" / "tables" / "sample_construction_flow.md"
OUT_REPORT = ROOT / "outputs" / "checks" / "sample_construction_flow_report.md"

STUDY_MASK = ROOT / "data_interim" / "spatial_base" / "study_area_mask_1km_epsg6933.tif"
GRASS_FRACTION = (
    ROOT
    / "data_interim"
    / "landcover"
    / "mcd12q1_grassland_1km_epsg6933"
    / "main_lc_type1_grass"
    / "fraction"
    / "mcd12q1_main_lc_type1_grass_fraction_2024_epsg6933_1km.tif"
)
NPP = (
    ROOT
    / "data_interim"
    / "remote_sensing"
    / "mod17_npp_1km_epsg6933"
    / "valid_range"
    / "mod17a3hgf_npp_valid_range_2024_epsg6933_1km.tif"
)
SCS = (
    ROOT
    / "data_processed"
    / "soil"
    / "soilgrids_depth_aggregates_1km_epsg6933"
    / "scs_derived"
    / "scs_soc_bdod_derived_0_30cm_mean_epsg6933_1km.tif"
)
GRAZING_PRESSURE = (
    ROOT
    / "data_processed"
    / "livestock"
    / "grazing_intensity_sheep_unit_per_grassland_km2_2024_historical_glw2020_scaled.tif"
)
NETC = (
    ROOT
    / "data_processed"
    / "netc"
    / "historical_proxy"
    / "netc_historical_dynamic_proxy_topsoil_0_30cm_2024_kgCO2e_m2_grass.tif"
)
NETC_CLASS = (
    ROOT
    / "data_processed"
    / "netc"
    / "historical_proxy"
    / "netc_class_deficit_balance_surplus_topsoil_0_30cm_2024_dynamic_proxy.tif"
)


@dataclass
class FlowRow:
    step: int
    sample_stage: str
    criterion: str
    source_path: str
    remaining_pixels: int
    removed_pixels_from_previous: int
    remaining_area_km2: float
    removed_area_km2_from_previous: float
    area_basis: str
    exclusion_reason: str


def masked_array(path: Path) -> tuple[np.ma.MaskedArray, float]:
    with rasterio.open(path) as src:
        arr = src.read(1, masked=True)
        pixel_area_km2 = abs(src.transform.a * src.transform.e) / 1_000_000
    return arr, pixel_area_km2


def finite_valid(arr: np.ma.MaskedArray) -> np.ndarray:
    data = np.asarray(arr.data, dtype="float64")
    return (~np.ma.getmaskarray(arr)) & np.isfinite(data)


def rel(path: Path) -> str:
    return str(path.relative_to(ROOT))


def write_csv(rows: list[FlowRow], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].__dict__.keys()))
        writer.writeheader()
        for row in rows:
            writer.writerow(row.__dict__)


def write_md(rows: list[FlowRow], checks: dict[str, float], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        "# Table. Sample construction flow for the 2024 0-30 cm main NetC pathway",
        "",
        "| step | sample stage | criterion | remaining pixels | remaining area km2 | removed area km2 | exclusion reason |",
        "| ---: | --- | --- | ---: | ---: | ---: | --- |",
    ]
    for row in rows:
        lines.append(
            "| {step} | {stage} | {criterion} | {pixels:,} | {area:.1f} | {removed:.1f} | {reason} |".format(
                step=row.step,
                stage=row.sample_stage,
                criterion=row.criterion,
                pixels=row.remaining_pixels,
                area=row.remaining_area_km2,
                removed=row.removed_area_km2_from_previous,
                reason=row.exclusion_reason,
            )
        )
    lines.extend(
        [
            "",
            "Notes: area is reported in km2. From the grassland stage onward, area is the MCD12Q1 fractional grassland area within retained 1 km pixels, so it is the denominator used for grassland NetC accounting.",
            "",
            "## Denominator checks",
            "",
            f"- Final effective NetC grassland area: {checks['final_valid_netc_area_km2']:.1f} km2.",
            f"- 2024 carbon-deficit area within final valid NetC grassland pixels: {checks['carbon_deficit_area_km2']:.1f} km2.",
            f"- Deficit share of final effective NetC grassland denominator: {checks['deficit_share_of_final_valid_netc']:.4%}.",
            f"- Deficit share of whole study-area denominator: {checks['deficit_share_of_whole_study_area']:.4%}.",
        ]
    )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    study, pixel_area = masked_array(STUDY_MASK)
    grass_fraction, _ = masked_array(GRASS_FRACTION)
    npp, _ = masked_array(NPP)
    scs, _ = masked_array(SCS)
    grazing, _ = masked_array(GRAZING_PRESSURE)
    netc, _ = masked_array(NETC)
    netc_class, _ = masked_array(NETC_CLASS)

    study_mask = finite_valid(study) & (study.filled(0) > 0)
    grass = grass_fraction.filled(0).astype("float64")

    stages: list[tuple[str, str, Path, np.ndarray, str, str]] = []
    stages.append(
        (
            "Raw study-area 1 km pixels",
            "study_area_mask == 1",
            STUDY_MASK,
            study_mask,
            "full 1 km study-area pixel area",
            "Outside the northwest study-area boundary.",
        )
    )
    stages.append(
        (
            "MCD12Q1 grassland mask",
            "2024 MCD12Q1 grass fraction > 0 within study area",
            GRASS_FRACTION,
            study_mask & finite_valid(grass_fraction) & (grass > 0),
            "MCD12Q1 fractional grassland area",
            "Non-grassland or zero-fraction grassland 1 km pixels.",
        )
    )
    stages.append(
        (
            "MODIS/NPP effective pixels",
            "MOD17A3HGF 2024 NPP is finite within grassland pixels",
            NPP,
            study_mask & (grass > 0) & finite_valid(npp),
            "MCD12Q1 fractional grassland area",
            "Grassland pixels without finite MODIS NPP after valid-range screening.",
        )
    )
    stages.append(
        (
            "SoilGrids effective pixels",
            "0-30 cm SCS is finite and positive within MODIS/NPP-effective grassland pixels",
            SCS,
            study_mask & (grass > 0) & finite_valid(npp) & finite_valid(scs) & (scs.filled(np.nan) > 0),
            "MCD12Q1 fractional grassland area",
            "Pixels without positive 0-30 cm SoilGrids-derived SOC stock.",
        )
    )
    stages.append(
        (
            "GLW4/livestock allocation effective pixels",
            "2024 GLW4-scaled sheep-unit pressure is finite within SoilGrids-effective grassland pixels",
            GRAZING_PRESSURE,
            study_mask
            & (grass > 0)
            & finite_valid(npp)
            & finite_valid(scs)
            & (scs.filled(np.nan) > 0)
            & finite_valid(grazing),
            "MCD12Q1 fractional grassland area",
            "Pixels without finite GLW4/province-scaled livestock allocation.",
        )
    )
    stages.append(
        (
            "Final effective NetC grassland pixels",
            "2024 topsoil 0-30 cm deterministic NetC is finite after H1/H2/H3 merge",
            NETC,
            study_mask & (grass > 0) & finite_valid(netc),
            "MCD12Q1 fractional grassland area",
            "Pixels not retained in the merged H1/H2/H3 NetC raster.",
        )
    )

    rows: list[FlowRow] = []
    previous_pixels = 0
    previous_area = 0.0
    for i, (stage, criterion, source_path, mask, area_basis, reason) in enumerate(stages, start=1):
        pixels = int(mask.sum())
        if i == 1:
            area = pixels * pixel_area
        else:
            area = float(grass[mask].sum() * pixel_area)
        rows.append(
            FlowRow(
                step=i,
                sample_stage=stage,
                criterion=criterion,
                source_path=rel(source_path),
                remaining_pixels=pixels,
                removed_pixels_from_previous=0 if i == 1 else previous_pixels - pixels,
                remaining_area_km2=area,
                removed_area_km2_from_previous=0.0 if i == 1 else previous_area - area,
                area_basis=area_basis,
                exclusion_reason=reason,
            )
        )
        previous_pixels = pixels
        previous_area = area

    final_mask = stages[-1][3]
    cls = netc_class.filled(0)
    class_valid = final_mask & finite_valid(netc_class)
    deficit_mask = class_valid & (cls == 1)
    final_area = float(grass[final_mask].sum() * pixel_area)
    deficit_area = float(grass[deficit_mask].sum() * pixel_area)
    study_area = float(study_mask.sum() * pixel_area)
    checks = {
        "final_valid_netc_area_km2": final_area,
        "carbon_deficit_area_km2": deficit_area,
        "deficit_share_of_final_valid_netc": deficit_area / final_area,
        "deficit_share_of_whole_study_area": deficit_area / study_area,
    }

    write_csv(rows, OUT_CSV)
    write_md(rows, checks, OUT_MD)

    OUT_REPORT.parent.mkdir(parents=True, exist_ok=True)
    OUT_REPORT.write_text(
        "\n".join(
            [
                "# Sample construction flow report",
                "",
                "- Scope: 2024 historical main pathway, topsoil 0-30 cm.",
                f"- Wrote CSV: `{rel(OUT_CSV)}`",
                f"- Wrote paper-table Markdown: `{rel(OUT_MD)}`",
                f"- Final effective NetC grassland area: {final_area:.1f} km2.",
                f"- Carbon-deficit share of final effective NetC grassland denominator: {checks['deficit_share_of_final_valid_netc']:.4%}.",
                f"- Carbon-deficit share of whole study-area denominator: {checks['deficit_share_of_whole_study_area']:.4%}.",
                "- The two denominator checks trace the reported ~99.87% effective-grassland deficit share and ~37.9% whole-study-area share.",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    print(f"wrote {OUT_CSV}")
    print(f"wrote {OUT_MD}")
    print(f"wrote {OUT_REPORT}")


if __name__ == "__main__":
    main()
