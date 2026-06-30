from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
ASCII_ROOT = Path(os.environ.get("NETC_ASCII_ROOT", ROOT))
READ_ROOT = ASCII_ROOT if ASCII_ROOT.exists() else ROOT
OUT_DIR = ROOT / "data_processed" / "emissions"
CHECK_DIR = ROOT / "outputs" / "checks"

import os
GWP100 = {
    "AR6_GWP100": {
        "CH4": 27.2,
        "N2O": 273.0,
    },
    "AR5_GWP100": {
        "CH4": 28.0,
        "N2O": 265.0,
    },
    "AR4_GWP100": {
        "CH4": 25.0,
        "N2O": 298.0,
    },
}

ANIMAL_MAP = {
    "cattle_end_head_10k": "beef_cattle",
    "sheep_end_head_10k": "sheep",
    "goat_end_head_10k": "goat",
}


def build_main_factor_table() -> pd.DataFrame:
    ef = pd.read_csv(READ_ROOT / "data_processed" / "emission_factors" / "livestock_emission_factors_interim.csv")
    ef = ef[(ef["analysis_scope"] == "main") & (ef["animal"].isin(ANIMAL_MAP.values()))].copy()
    grouped = ef.groupby(["animal", "process", "gas", "unit"], dropna=False)["emission_factor"].agg(
        ef_mean="mean",
        ef_min="min",
        ef_max="max",
        ef_sd="std",
        n_factor_rows="size",
    ).reset_index()
    grouped["ef_sd"] = grouped["ef_sd"].fillna(0.0)
    grouped["factor_aggregation_rule"] = "mean across available main feeding-system/stage rows"
    return grouped


def inventory_panel() -> pd.DataFrame:
    inv = pd.read_csv(READ_ROOT / "data_processed" / "livestock" / "livestock_inventory_province_2001_2024_interim.csv")
    inv = inv[inv["variable"].isin(ANIMAL_MAP)].copy()
    inv["animal"] = inv["variable"].map(ANIMAL_MAP)
    inv["heads"] = inv["value"].astype(float) * 10000.0
    return inv[["province_code", "province_name", "year", "animal", "variable", "heads", "source"]]


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    CHECK_DIR.mkdir(parents=True, exist_ok=True)
    factors = build_main_factor_table()
    inv = inventory_panel()
    calc = inv.merge(factors, on="animal", how="left", validate="many_to_many")
    if calc["ef_mean"].isna().any():
        missing = calc[calc["ef_mean"].isna()][["animal", "variable"]].drop_duplicates()
        raise ValueError(f"Missing emission factors: {missing.to_dict(orient='records')}")

    calc["emission_kg_gas_yr"] = calc["heads"] * calc["ef_mean"]
    calc["emission_t_gas_yr"] = calc["emission_kg_gas_yr"] / 1000.0
    calc["gwp100_ar6"] = calc["gas"].map(GWP100["AR6_GWP100"])
    calc["emission_tCO2e_yr"] = calc["emission_t_gas_yr"] * calc["gwp100_ar6"]
    calc["gwp100_ar5"] = calc["gas"].map(GWP100["AR5_GWP100"])
    calc["emission_tCO2e_yr_ar5"] = calc["emission_t_gas_yr"] * calc["gwp100_ar5"]
    calc["gwp100_ar4"] = calc["gas"].map(GWP100["AR4_GWP100"])
    calc["emission_tCO2e_yr_ar4"] = calc["emission_t_gas_yr"] * calc["gwp100_ar4"]
    calc["uncertainty_proxy_low_t_gas_yr"] = calc["heads"] * calc["ef_min"] / 1000.0
    calc["uncertainty_proxy_high_t_gas_yr"] = calc["heads"] * calc["ef_max"] / 1000.0
    calc["uncertainty_proxy_low_tCO2e_yr"] = calc["uncertainty_proxy_low_t_gas_yr"] * calc["gwp100_ar6"]
    calc["uncertainty_proxy_high_tCO2e_yr"] = calc["uncertainty_proxy_high_t_gas_yr"] * calc["gwp100_ar6"]

    calc_path = OUT_DIR / "livestock_emissions_province_2001_2024_main_ar6.csv"
    factor_path = OUT_DIR / "livestock_emission_factor_main_aggregated.csv"
    calc.to_csv(calc_path, index=False, encoding="utf-8-sig")
    factors.to_csv(factor_path, index=False, encoding="utf-8-sig")

    summary = calc.groupby(["year", "province_code", "province_name", "gas"], as_index=False).agg(
        emission_t_gas_yr=("emission_t_gas_yr", "sum"),
        emission_tCO2e_yr=("emission_tCO2e_yr", "sum"),
    )
    summary_total = calc.groupby(["year", "gas"], as_index=False).agg(
        emission_t_gas_yr=("emission_t_gas_yr", "sum"),
        emission_tCO2e_yr=("emission_tCO2e_yr", "sum"),
    )
    gwp_sensitivity = calc.groupby(["year", "gas"], as_index=False).agg(
        emission_t_gas_yr=("emission_t_gas_yr", "sum"),
        emission_tCO2e_yr_ar6=("emission_tCO2e_yr", "sum"),
        emission_tCO2e_yr_ar5=("emission_tCO2e_yr_ar5", "sum"),
        emission_tCO2e_yr_ar4=("emission_tCO2e_yr_ar4", "sum"),
    )
    gwp_total = calc.groupby(["year"], as_index=False).agg(
        emission_tCO2e_yr_ar6=("emission_tCO2e_yr", "sum"),
        emission_tCO2e_yr_ar5=("emission_tCO2e_yr_ar5", "sum"),
        emission_tCO2e_yr_ar4=("emission_tCO2e_yr_ar4", "sum"),
    )
    summary.to_csv(OUT_DIR / "livestock_emissions_province_summary_2001_2024_main_ar6.csv", index=False, encoding="utf-8-sig")
    summary_total.to_csv(CHECK_DIR / "phase6_livestock_emissions_total_summary_2001_2024.csv", index=False, encoding="utf-8-sig")
    gwp_sensitivity.to_csv(OUT_DIR / "livestock_emissions_gwp_sensitivity_2001_2024.csv", index=False, encoding="utf-8-sig")
    gwp_total.to_csv(CHECK_DIR / "phase6_livestock_emissions_gwp_sensitivity_total_2001_2024.csv", index=False, encoding="utf-8-sig")

    latest = summary_total[summary_total["year"] == summary_total["year"].max()]
    lines = [
        "# Phase 6 livestock emissions accounting framework",
        "",
        "This builds the tabular H3 calculation chain before spatialization: livestock heads by province and year are joined to animal-process-gas emission factors, converted to t gas yr-1, then to tCO2e yr-1 with AR6 GWP100.",
        "",
        "## Scope",
        "",
        "- Main animals: beef cattle proxy for cattle inventory, sheep, goats",
        "- Processes: enteric fermentation CH4; manure management CH4; manure management direct and indirect N2O",
        "- Factor rule: mean across available main feeding-system/stage rows where detailed herd structure is not yet available",
        f"- Main GWP100: AR6 CH4={GWP100['AR6_GWP100']['CH4']}, N2O={GWP100['AR6_GWP100']['N2O']}",
        "- Sensitivity GWP100: AR5 and AR4 are also written for downstream uncertainty checks",
        "",
        "## Outputs",
        "",
        "- `data_processed/emissions/livestock_emissions_province_2001_2024_main_ar6.csv`",
        "- `data_processed/emissions/livestock_emission_factor_main_aggregated.csv`",
        "- `data_processed/emissions/livestock_emissions_province_summary_2001_2024_main_ar6.csv`",
        "- `data_processed/emissions/livestock_emissions_gwp_sensitivity_2001_2024.csv`",
        "",
        "## Latest-year total by gas",
        "",
        "| year | gas | t gas yr-1 | tCO2e yr-1 |",
        "|---:|---|---:|---:|",
    ]
    for _, row in latest.iterrows():
        lines.append(f"| {int(row['year'])} | {row['gas']} | {row['emission_t_gas_yr']:.6g} | {row['emission_tCO2e_yr']:.6g} |")
    latest_gwp = gwp_total[gwp_total["year"] == gwp_total["year"].max()].iloc[0]
    lines.extend(
        [
            "",
            "## Latest-year GWP sensitivity",
            "",
            "| year | AR6 tCO2e yr-1 | AR5 tCO2e yr-1 | AR4 tCO2e yr-1 |",
            "|---:|---:|---:|---:|",
            f"| {int(latest_gwp['year'])} | {latest_gwp['emission_tCO2e_yr_ar6']:.6g} | {latest_gwp['emission_tCO2e_yr_ar5']:.6g} | {latest_gwp['emission_tCO2e_yr_ar4']:.6g} |",
        ]
    )
    lines.extend(
        [
            "",
            "## Guardrail",
            "",
            "This is not yet a spatial emission product and does not yet distinguish dairy/beef herd structure or manure-management shares by province. Those are explicit uncertainty and sensitivity slots, not hidden assumptions.",
        ]
    )
    (CHECK_DIR / "phase6_livestock_emissions_accounting_framework.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(calc_path)
    print(CHECK_DIR / "phase6_livestock_emissions_accounting_framework.md")


if __name__ == "__main__":
    main()
