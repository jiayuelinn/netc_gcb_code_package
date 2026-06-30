from __future__ import annotations

import csv
from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "outputs" / "checks"
CSV_OUT = OUT_DIR / "manuscript_number_traceability.csv"
REPORT_OUT = OUT_DIR / "manuscript_number_traceability_report.md"


def as_float(value) -> float:
    return float(value)


def check_value(item: dict) -> dict:
    source = ROOT / item["source_path"]
    if not source.exists():
        item.update(actual_value="", difference="", status="missing_source")
        return item

    df = pd.read_csv(source)
    for col, val in item.get("filters", {}).items():
        df = df[df[col].astype(str) == str(val)]
    if df.empty:
        item.update(actual_value="", difference="", status="missing_row")
        return item

    actual = as_float(df.iloc[0][item["column"]])
    expected = as_float(item["expected_value"])
    difference = actual - expected
    tolerance = as_float(item["tolerance"])
    item.update(
        actual_value=actual,
        difference=difference,
        status="pass" if abs(difference) <= tolerance else "check",
    )
    return item


def build_checks() -> list[dict]:
    return [
        {
            "manuscript_number": "2024 deterministic NetC = -4626.4 MtCO2e yr-1",
            "expected_value": -4626.4,
            "tolerance": 0.1,
            "source_path": "outputs/checks/phase10_figure3_historical_component_decomposition_timeseries.csv",
            "filters": {"year": 2024, "depth": "topsoil_0_30cm"},
            "column": "netc_MtCO2e",
            "rounding": "1 decimal",
            "location": "Results 3.2/3.3",
        },
        {
            "manuscript_number": "2024 H2 loss = 4997.6 MtCO2e yr-1",
            "expected_value": 4997.6,
            "tolerance": 0.1,
            "source_path": "outputs/checks/phase10_figure3_historical_component_decomposition_timeseries.csv",
            "filters": {"year": 2024, "depth": "topsoil_0_30cm"},
            "column": "h2_grazing_loss_MtCO2e",
            "rounding": "1 decimal",
            "location": "Results 3.2",
        },
        {
            "manuscript_number": "2024 H3 emissions = 113.8 MtCO2e yr-1",
            "expected_value": 113.8,
            "tolerance": 0.1,
            "source_path": "outputs/checks/phase10_figure3_historical_component_decomposition_timeseries.csv",
            "filters": {"year": 2024, "depth": "topsoil_0_30cm"},
            "column": "h3_livestock_MtCO2e",
            "rounding": "1 decimal",
            "location": "Results 3.2",
        },
        {
            "manuscript_number": "2024 deficit share of effective NetC grassland = 99.87%",
            "expected_value": 99.8704,
            "tolerance": 0.01,
            "source_path": "outputs/tables/sample_construction_flow.csv",
            "filters": {"step": 6},
            "column": "remaining_area_km2",
            "rounding": "computed from sample flow",
            "location": "Results 3.3",
            "computed": "deficit_area_km2 / final_effective_area_km2 * 100",
        },
        {
            "manuscript_number": "2024 deficit share of whole study area = 37.9%",
            "expected_value": 37.8786,
            "tolerance": 0.05,
            "source_path": "outputs/tables/sample_construction_flow.csv",
            "filters": {"step": 1},
            "column": "remaining_area_km2",
            "rounding": "computed from sample flow",
            "location": "Results 3.3",
            "computed": "deficit_area_km2 / whole_study_area_km2 * 100",
        },
        {
            "manuscript_number": "2024 MC NetC median = -4711.3 MtCO2e yr-1",
            "expected_value": -4711.3,
            "tolerance": 0.1,
            "source_path": "outputs/uncertainty/total_netc_monte_carlo/phase9_historical_total_netc_mc_summary.csv",
            "filters": {"year": 2024, "soil_depth": "topsoil_0_30cm"},
            "column": "netc_balance_q50_MtCO2e",
            "rounding": "1 decimal",
            "location": "Abstract/Results 3.5",
        },
        {
            "manuscript_number": "2024 MC deficit probability = 1.000",
            "expected_value": 1.0,
            "tolerance": 0.0005,
            "source_path": "outputs/uncertainty/total_netc_monte_carlo/phase9_historical_total_netc_mc_summary.csv",
            "filters": {"year": 2024, "soil_depth": "topsoil_0_30cm"},
            "column": "deficit_probability",
            "rounding": "3 decimals",
            "location": "Abstract/Results 3.5",
        },
        {
            "manuscript_number": "Inner Mongolia west 2024 province NetC median = -1370.4 MtCO2e yr-1",
            "expected_value": -1370.4,
            "tolerance": 0.1,
            "source_path": "outputs/tables/table3_regional_netc_historical_future_results.csv",
            "filters": {"period": "historical", "year": 2024, "soil_depth": "topsoil_0_30cm", "region_name": "Inner Mongolia west"},
            "column": "netc_balance_q50_MtCO2e",
            "rounding": "1 decimal",
            "location": "Results 3.3/Table 3",
        },
        {
            "manuscript_number": "Gansu 2024 province NetC median = -611.8 MtCO2e yr-1",
            "expected_value": -611.8,
            "tolerance": 0.1,
            "source_path": "outputs/tables/table3_regional_netc_historical_future_results.csv",
            "filters": {"period": "historical", "year": 2024, "soil_depth": "topsoil_0_30cm", "region_name": "Gansu"},
            "column": "netc_balance_q50_MtCO2e",
            "rounding": "1 decimal",
            "location": "Results 3.3/Table 3",
        },
        {
            "manuscript_number": "Qinghai 2024 province NetC median = -1724.3 MtCO2e yr-1",
            "expected_value": -1724.3,
            "tolerance": 0.1,
            "source_path": "outputs/tables/table3_regional_netc_historical_future_results.csv",
            "filters": {"period": "historical", "year": 2024, "soil_depth": "topsoil_0_30cm", "region_name": "Qinghai"},
            "column": "netc_balance_q50_MtCO2e",
            "rounding": "1 decimal",
            "location": "Results 3.3/Table 3",
        },
        {
            "manuscript_number": "Xinjiang 2024 province NetC median = -1174.5 MtCO2e yr-1",
            "expected_value": -1174.5,
            "tolerance": 0.1,
            "source_path": "outputs/tables/table3_regional_netc_historical_future_results.csv",
            "filters": {"period": "historical", "year": 2024, "soil_depth": "topsoil_0_30cm", "region_name": "Xinjiang"},
            "column": "netc_balance_q50_MtCO2e",
            "rounding": "1 decimal",
            "location": "Results 3.3/Table 3",
        },
        {
            "manuscript_number": "SSP126 2100 NetC median = -3714.1 MtCO2e yr-1",
            "expected_value": -3714.1,
            "tolerance": 0.1,
            "source_path": "outputs/checks/phase10_figure5_future_ssp_netc_trajectories_summary.csv",
            "filters": {"target_ssp": "ssp126", "year": 2100.0, "soil_depth": "topsoil_0_30cm", "summary_type": "total_mc_netc_balance"},
            "column": "netc_balance_q50_MtCO2e",
            "rounding": "1 decimal",
            "location": "Results 3.4",
        },
        {
            "manuscript_number": "SSP245 2100 NetC median = -4736.7 MtCO2e yr-1",
            "expected_value": -4736.7,
            "tolerance": 0.1,
            "source_path": "outputs/checks/phase10_figure5_future_ssp_netc_trajectories_summary.csv",
            "filters": {"target_ssp": "ssp245", "year": 2100.0, "soil_depth": "topsoil_0_30cm", "summary_type": "total_mc_netc_balance"},
            "column": "netc_balance_q50_MtCO2e",
            "rounding": "1 decimal",
            "location": "Results 3.4",
        },
        {
            "manuscript_number": "SSP370 2100 NetC median = -8593.3 MtCO2e yr-1",
            "expected_value": -8593.3,
            "tolerance": 0.1,
            "source_path": "outputs/checks/phase10_figure5_future_ssp_netc_trajectories_summary.csv",
            "filters": {"target_ssp": "ssp370", "year": 2100.0, "soil_depth": "topsoil_0_30cm", "summary_type": "total_mc_netc_balance"},
            "column": "netc_balance_q50_MtCO2e",
            "rounding": "1 decimal",
            "location": "Results 3.4",
        },
        {
            "manuscript_number": "SSP585 2100 NetC median = -5894.4 MtCO2e yr-1",
            "expected_value": -5894.4,
            "tolerance": 0.1,
            "source_path": "outputs/checks/phase10_figure5_future_ssp_netc_trajectories_summary.csv",
            "filters": {"target_ssp": "ssp585", "year": 2100.0, "soil_depth": "topsoil_0_30cm", "summary_type": "total_mc_netc_balance"},
            "column": "netc_balance_q50_MtCO2e",
            "rounding": "1 decimal",
            "location": "Results 3.4",
        },
    ]


def compute_derived(rows: list[dict]) -> None:
    sample = pd.read_csv(ROOT / "outputs/tables/sample_construction_flow.csv")
    deficit_area = 1_476_730.2
    final_area = float(sample.loc[sample["step"] == 6, "remaining_area_km2"].iloc[0])
    whole_area = float(sample.loc[sample["step"] == 1, "remaining_area_km2"].iloc[0])
    derived = {
        "2024 deficit share of effective NetC grassland = 99.87%": deficit_area / final_area * 100,
        "2024 deficit share of whole study area = 37.9%": deficit_area / whole_area * 100,
    }
    for row in rows:
        if row.get("manuscript_number") in derived:
            actual = derived[row["manuscript_number"]]
            expected = float(row["expected_value"])
            row["actual_value"] = actual
            row["difference"] = actual - expected
            row["status"] = "pass" if abs(actual - expected) <= float(row["tolerance"]) else "check"


def main() -> int:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    rows = [check_value(item.copy()) for item in build_checks()]
    compute_derived(rows)

    fieldnames = [
        "manuscript_number",
        "expected_value",
        "actual_value",
        "difference",
        "tolerance",
        "status",
        "source_path",
        "filters",
        "column",
        "rounding",
        "location",
        "computed",
    ]
    with CSV_OUT.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)

    pass_count = sum(1 for r in rows if r["status"] == "pass")
    check_count = sum(1 for r in rows if r["status"] != "pass")
    report = [
        "# Manuscript number traceability report",
        "",
        f"Rows checked: {len(rows)}",
        f"Passed: {pass_count}",
        f"Needs attention: {check_count}",
        "",
        "## Scope",
        "",
        "Checked 2024 NetC, H2 loss, H3 emissions, deficit area shares, province-level NetC, and 2100 SSP NetC medians against source CSV outputs.",
        "",
        "## Files",
        "",
        f"- `{CSV_OUT.relative_to(ROOT)}`",
    ]
    if check_count:
        report.extend(["", "## Rows needing attention", ""])
        for row in rows:
            if row["status"] != "pass":
                report.append(f"- {row['manuscript_number']}: {row['status']}")
    REPORT_OUT.write_text("\n".join(report) + "\n", encoding="utf-8")
    print(f"Wrote {CSV_OUT}")
    print(f"Wrote {REPORT_OUT}")
    return 0 if check_count == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
