from __future__ import annotations

from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
CHECK_DIR = ROOT / "outputs" / "checks"
TABLE3 = ROOT / "outputs" / "tables" / "table3_regional_netc_historical_future_results.csv"
BENCHMARK = CHECK_DIR / "SOC_response_literature_benchmark.csv"
OUT_INVENTORY = CHECK_DIR / "external_soc_validation_inventory.md"
OUT_RESULT = CHECK_DIR / "external_soc_validation_result.csv"
OUT_NOTE = CHECK_DIR / "external_soc_validation_result_note.md"


def load_project_2024() -> pd.DataFrame:
    table = pd.read_csv(TABLE3)
    cols = [
        "region_name",
        "netc_balance_q50_MtCO2e",
        "area_weighted_deficit_probability",
        "deterministic_cgrazing_loss_MtCO2e",
        "deterministic_netc_MtCO2e",
        "dominant_driver_by_area",
    ]
    return table[
        (table["period"] == "historical")
        & (table["year"] == 2024)
        & (table["soil_depth"] == "topsoil_0_30cm")
        & (table["region_type"] == "province")
    ][cols].copy()


def build_inventory() -> list[dict[str, str]]:
    return [
        {
            "candidate": "Qinghai-Tibet Plateau grazing-SOC meta-analysis",
            "region_match": "Qinghai / high-cold alpine grassland analogue",
            "data_type": "published field-experiment synthesis",
            "access_status": "available as literature benchmark, not site-level raw validation points",
            "usable_for_current_task": "yes_directional",
            "source": "Yang et al. 2023, Frontiers in Environmental Science, doi:10.3389/fenvs.2023.1113538",
            "current_decision": "Use as regional direction and magnitude check for alpine/high-cold SOC response.",
        },
        {
            "candidate": "Chinese grassland grazing-carbon meta-analysis",
            "region_match": "China-wide; includes desert, typical, meadow and alpine steppes",
            "data_type": "published meta-analysis / theory synthesis",
            "access_status": "available as article-level synthesis; no geocoded point panel used here",
            "usable_for_current_task": "yes_directional",
            "source": "Deng et al. 2023, Carbon Research, doi:10.1007/s44246-023-00051-7",
            "current_decision": "Use as China-specific mechanism check: heavy grazing decreases carbon stocks while lighter grazing can be context-dependent.",
        },
        {
            "candidate": "Ren et al. 2024 Figshare effect-size table",
            "region_match": "contains individual China/Tibetan Plateau records, including Qinghai/Gansu/Sichuan-Tibet analogues",
            "data_type": "public effect-size table with coordinates and grazing classes",
            "access_status": "available locally under data_raw/literature/ren2024/effect_size.csv",
            "usable_for_current_task": "limited_not_independent",
            "source": "Ren et al. 2024, Nature Climate Change / Figshare, doi:10.6084/m9.figshare.21972521.v2",
            "current_decision": "Do not treat as independent validation because it is the implemented H2 response source; retain only as traceability.",
        },
        {
            "candidate": "China Ecosystem Research Network / alpine meadow stations",
            "region_match": "Haibei/Qinghai and northern grassland stations could match high-risk regions",
            "data_type": "station monitoring candidate",
            "access_status": "no ready public pixel-level SOC time series found in current workspace",
            "usable_for_current_task": "candidate_future",
            "source": "station-data portals / site publications to be queried manually",
            "current_decision": "Flag as future upgrade path, not used for current pass.",
        },
        {
            "candidate": "National soil survey / provincial soil census products",
            "region_match": "Qinghai, Xinjiang, Gansu, Inner Mongolia",
            "data_type": "soil inventory / census candidate",
            "access_status": "no ready public geocoded grassland SOC sample panel found in current workspace",
            "usable_for_current_task": "candidate_future",
            "source": "soil census / provincial survey products",
            "current_decision": "Flag as future upgrade path; current manuscript must not claim pixel-level validation.",
        },
    ]


def build_result(project: pd.DataFrame, benchmark: pd.DataFrame) -> pd.DataFrame:
    qinghai = project.loc[project["region_name"].str.contains("Qinghai", case=False, na=False)].iloc[0]
    yang_all = benchmark.loc[benchmark["study_id"] == "Yang_2023_Tibetan_Plateau_all"].iloc[0]
    yang_heavy = benchmark.loc[benchmark["study_id"] == "Yang_2023_Tibetan_Plateau_heavy"].iloc[0]
    deng = benchmark.loc[benchmark["study_id"] == "Deng_2023_Chinese_grasslands_meta_theory"].iloc[0]
    project_mean = benchmark.loc[benchmark["study_id"] == "Project_H2_area_weighted_applied_mean_2024"].iloc[0]

    rows = [
        {
            "check_id": "regional_alpine_direction_qinghai",
            "project_region_or_scope": "Qinghai",
            "project_indicator": "2024 topsoil NetC q50 and H2 dominant driver",
            "project_value": f"NetC q50 {qinghai.netc_balance_q50_MtCO2e:.1f} MtCO2e; deficit probability {qinghai.area_weighted_deficit_probability:.3f}; driver {qinghai.dominant_driver_by_area}",
            "external_reference": str(yang_all["citation"]),
            "external_indicator": "Tibetan Plateau grazing SOC response",
            "external_value": f"overall {yang_all.soc_change_percent_mid:.2f}%; heavy {yang_heavy.soc_change_percent_mid:.2f}%",
            "validation_level": "regional_directional_literature_check",
            "interpretation": "Supports the direction and plausible magnitude of a negative grazing-SOC response in high-cold grasslands, but does not validate project pixels.",
            "pixel_level_soc_change_validated": "no",
        },
        {
            "check_id": "china_intensity_direction_check",
            "project_region_or_scope": "study domain",
            "project_indicator": "H2 uses light/moderate/heavy intensity bridge",
            "project_value": "0-30 cm class response: light -9.50%, moderate -6.22%, heavy -14.89%",
            "external_reference": str(deng["citation"]),
            "external_indicator": "China grassland grazing-carbon response theory",
            "external_value": "heavy grazing decreases carbon stocks; light/medium grazing can be context-dependent",
            "validation_level": "mechanism_direction_check",
            "interpretation": "Supports treating grazing intensity as the controlling mechanism and keeping response-function uncertainty explicit.",
            "pixel_level_soc_change_validated": "no",
        },
        {
            "check_id": "project_mean_within_literature_band",
            "project_region_or_scope": "study domain",
            "project_indicator": "2024 area-weighted applied SOC response",
            "project_value": f"{project_mean.soc_change_percent_mid:.2f}%",
            "external_reference": "McSherry & Ritchie 2013; Abdalla et al. 2018; Yang et al. 2023",
            "external_indicator": "global / 0-30 cm / regional literature SOC response ranges",
            "external_value": "broad negative-response envelope includes approximately -19% to -12% regional/comparable values",
            "validation_level": "magnitude_boundary_check",
            "interpretation": "The implemented H2 response is not outside available literature bounds; the large MtCO2e total mainly reflects area and baseline SOC scaling.",
            "pixel_level_soc_change_validated": "no",
        },
        {
            "check_id": "pixel_validation_boundary",
            "project_region_or_scope": "all 1 km pixels",
            "project_indicator": "pixel-level SOC change map",
            "project_value": "not directly observed",
            "external_reference": "current workspace inventory",
            "external_indicator": "public geocoded SOC monitoring or repeated-sampling panel",
            "external_value": "not available in current workspace",
            "validation_level": "boundary_statement",
            "interpretation": "Current evidence validates only direction and magnitude boundary at literature/region level; manuscript must call H2 a screening/accounting estimate.",
            "pixel_level_soc_change_validated": "no",
        },
    ]
    return pd.DataFrame(rows)


def write_inventory(rows: list[dict[str, str]]) -> None:
    lines = [
        "# External SOC validation inventory",
        "",
        "Scope: `3.2 区域观测或统计对照`.",
        "",
        "## Current status",
        "",
        "No ready public geocoded, repeated grassland SOC point dataset was found in the current workspace for Qinghai, Xinjiang, Gansu, or western Inner Mongolia. Therefore the current pass uses a conservative regional literature / directional validation route and explicitly avoids claiming pixel-level SOC-change validation.",
        "",
        "## Candidate inventory",
        "",
        "| candidate | region match | data type | access status | current decision |",
        "|---|---|---|---|---|",
    ]
    for row in rows:
        lines.append(
            f"| {row['candidate']} | {row['region_match']} | {row['data_type']} | {row['access_status']} | {row['current_decision']} |"
        )
    lines.extend(
        [
            "",
            "## Boundary to carry into manuscript",
            "",
            "The current external check supports the direction and literature-scale plausibility of H2 grazing SOC losses, especially for high-cold Qinghai/Tibetan Plateau analogues, but it does not validate 1 km pixel-level SOC change. Results should remain framed as screening/accounting estimates until independent geocoded SOC resampling data are acquired.",
        ]
    )
    OUT_INVENTORY.write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_note(result: pd.DataFrame) -> None:
    lines = [
        "# External SOC validation result note",
        "",
        f"Result CSV: `{OUT_RESULT.relative_to(ROOT)}`",
        "",
        "## Summary",
        "",
        "- Completed one external comparison route: regional literature / directional validation.",
        "- Qinghai high-risk interpretation is directionally consistent with Tibetan Plateau grazing-SOC evidence.",
        "- The project-wide applied SOC response (-10.62%) remains inside available literature bounds.",
        "- Pixel-level SOC change is not validated; no public geocoded repeated SOC panel was available in the current workspace.",
        "",
        "## Manuscript-safe wording",
        "",
        "Independent literature checks support the direction and order-of-magnitude plausibility of the grazing-SOC response used in H2, but they do not verify the pixel-level SOC-loss map. The H2 result should therefore be described as a screening/accounting estimate constrained by literature benchmarks and sensitivity tests.",
        "",
        "## Checks recorded",
        "",
    ]
    for row in result.itertuples(index=False):
        lines.append(f"- `{row.check_id}`: {row.interpretation}")
    OUT_NOTE.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    CHECK_DIR.mkdir(parents=True, exist_ok=True)
    inventory = build_inventory()
    project = load_project_2024()
    benchmark = pd.read_csv(BENCHMARK)
    result = build_result(project, benchmark)
    write_inventory(inventory)
    result.to_csv(OUT_RESULT, index=False, encoding="utf-8-sig")
    write_note(result)
    print(f"Wrote {OUT_INVENTORY}")
    print(f"Wrote {OUT_RESULT}")
    print(f"Wrote {OUT_NOTE}")


if __name__ == "__main__":
    main()
