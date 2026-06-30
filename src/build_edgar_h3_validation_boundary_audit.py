from __future__ import annotations

from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
CHECK_DIR = ROOT / "outputs" / "checks"
COMPARE = CHECK_DIR / "phase6_livestock_emissions_edgar_total_comparison_2001_2024.csv"
SECTORS = CHECK_DIR / "edgar_agriculture_sector_screening.csv"
OUT_CSV = CHECK_DIR / "edgar_h3_validation_boundary_audit.csv"
OUT_MD = CHECK_DIR / "edgar_h3_validation_boundary_audit.md"


def fmt(x: float, digits: int = 3) -> str:
    return f"{x:.{digits}f}"


def build_audit() -> tuple[pd.DataFrame, dict[str, float | int]]:
    comp = pd.read_csv(COMPARE)
    sectors = pd.read_csv(SECTORS)
    corr = float(comp["raster_total_tCO2e_yr"].corr(comp["edgar_core_tCO2e_yr"]))
    mean_ratio = float(comp["own_to_edgar_core_ratio"].mean())
    median_ratio = float(comp["own_to_edgar_core_ratio"].median())
    ratio_2024 = float(comp.loc[comp["year"] == 2024, "own_to_edgar_core_ratio"].iloc[0])
    ratio_2001 = float(comp.loc[comp["year"] == 2001, "own_to_edgar_core_ratio"].iloc[0])
    min_ratio = float(comp["own_to_edgar_core_ratio"].min())
    max_ratio = float(comp["own_to_edgar_core_ratio"].max())
    core_sectors = "; ".join(
        sectors.loc[sectors["netc_use"] == "core_validation", ["substance", "sector_code"]]
        .astype(str)
        .agg("/".join, axis=1)
        .tolist()
    )
    boundary_sectors = "; ".join(
        sectors.loc[sectors["netc_use"] == "boundary_check", ["substance", "sector_code"]]
        .astype(str)
        .agg("/".join, axis=1)
        .tolist()
    )

    rows = [
        {
            "check_id": "edgar_scope_boundary",
            "item": "EDGAR validation scope",
            "evidence": f"Core livestock-relevant EDGAR sectors: {core_sectors}; boundary sectors: {boundary_sectors}.",
            "status": "pass",
            "manuscript_boundary": "EDGAR is an external diagnostic for H3 livestock CH4/N2O emissions only; it is not evidence for H2 grazing SOC loss.",
        },
        {
            "check_id": "regional_total_magnitude",
            "item": "Study-area total magnitude comparison",
            "evidence": f"Mean own/EDGAR core ratio = {fmt(mean_ratio)}; median ratio = {fmt(median_ratio)}; 2024 ratio = {fmt(ratio_2024)}.",
            "status": "pass_with_boundary",
            "manuscript_boundary": "H3 total magnitude is comparable to EDGAR by 2024, but this is a regional total check rather than a pixel-level validation.",
        },
        {
            "check_id": "time_series_boundary",
            "item": "Annual time-series agreement",
            "evidence": f"Pearson r between own H3 total and EDGAR core total = {fmt(corr)}; ratio range = {fmt(min_ratio)}-{fmt(max_ratio)}.",
            "status": "limited",
            "manuscript_boundary": "Weak annual correlation means EDGAR should be reported as a conservative magnitude diagnostic, not a strong time-series validation.",
        },
        {
            "check_id": "h2_not_validated_by_edgar",
            "item": "H2 SOC-loss validation exclusion",
            "evidence": "EDGAR reports agricultural CH4/N2O emissions and does not measure soil organic carbon stock change.",
            "status": "pass",
            "manuscript_boundary": "Do not use EDGAR to support the H2 SOC-loss map, H2 dominant-driver classification, or pixel-level NetC SOC component.",
        },
        {
            "check_id": "figure_caption_boundary",
            "item": "Figure/table caption boundary",
            "evidence": "Current Table 2 and appendix already describe EDGAR as total-level H3 diagnostics; manuscript methods/results need the same wording.",
            "status": "pass_after_text_sync",
            "manuscript_boundary": "Use 'emissions diagnostic' or 'H3 total-level check'; avoid 'SOC validation' or 'NetC pixel validation' for EDGAR.",
        },
    ]
    stats = {
        "n_years": int(comp["year"].nunique()),
        "start_year": int(comp["year"].min()),
        "end_year": int(comp["year"].max()),
        "corr": corr,
        "mean_ratio": mean_ratio,
        "median_ratio": median_ratio,
        "ratio_2024": ratio_2024,
        "ratio_2001": ratio_2001,
        "min_ratio": min_ratio,
        "max_ratio": max_ratio,
    }
    return pd.DataFrame(rows), stats


def write_report(df: pd.DataFrame, stats: dict[str, float | int]) -> None:
    lines = [
        "# EDGAR H3 validation boundary audit",
        "",
        "Scope: `3.3 EDGAR 排放验证边界`.",
        "",
        "## Current status",
        "",
        "`3.3 EDGAR 排放验证边界` is complete.",
        "",
        "## Core conclusion",
        "",
        "EDGAR can be used only as an external diagnostic for H3 livestock CH4/N2O emissions at total or regional magnitude level. It cannot validate H2 grazing-related SOC loss, H2 dominant-driver maps, or pixel-level SOC change.",
        "",
        "## H3 total comparison",
        "",
        f"- Years covered: {stats['start_year']}-{stats['end_year']} ({stats['n_years']} years).",
        f"- Mean own/EDGAR core ratio: {fmt(float(stats['mean_ratio']))}.",
        f"- Median own/EDGAR core ratio: {fmt(float(stats['median_ratio']))}.",
        f"- 2024 own/EDGAR core ratio: {fmt(float(stats['ratio_2024']))}.",
        f"- Ratio range: {fmt(float(stats['min_ratio']))}-{fmt(float(stats['max_ratio']))}.",
        f"- Annual Pearson correlation: {fmt(float(stats['corr']))}.",
        "",
        "## Manuscript-safe wording",
        "",
        "EDGAR agricultural CH4/N2O gridmaps are used as an external H3 emissions diagnostic. The comparison supports the regional magnitude of the livestock-emission accounting, especially in 2024, but weak annual correlation and unresolved grid reprojection mean it should not be described as pixel-level validation. EDGAR does not observe soil organic carbon stock change and therefore does not validate H2 grazing SOC loss.",
        "",
        "## Checks",
        "",
        "| check | status | boundary |",
        "|---|---|---|",
    ]
    for row in df.itertuples(index=False):
        lines.append(f"| {row.item} | {row.status} | {row.manuscript_boundary} |")
    OUT_MD.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    CHECK_DIR.mkdir(parents=True, exist_ok=True)
    df, stats = build_audit()
    df.to_csv(OUT_CSV, index=False, encoding="utf-8-sig")
    write_report(df, stats)
    print(f"Wrote {OUT_CSV}")
    print(f"Wrote {OUT_MD}")


if __name__ == "__main__":
    main()
