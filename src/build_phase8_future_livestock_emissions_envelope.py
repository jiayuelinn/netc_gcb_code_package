from __future__ import annotations

from pathlib import Path

import pandas as pd
import yaml


ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "config_future_livestock_activity.yml"
HIST_EMISSIONS = ROOT / "data_processed" / "emissions" / "livestock_emissions_province_2001_2024_main_ar6.csv"
ACTIVITY_ENVELOPE = ROOT / "outputs" / "checks" / "phase8_future_livestock_activity_envelope_2030_2100_snapshots.csv"
OUT_DIR = ROOT / "outputs" / "checks"

GWP = {"CH4": 27.2, "N2O": 273.0}


def load_config() -> dict:
    with CONFIG.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def multiplier_key(process: str, gas: str) -> str:
    if process == "enteric_fermentation" and gas == "CH4":
        return "enteric_ch4"
    if process == "manure_management" and gas == "CH4":
        return "manure_ch4"
    if process.startswith("manure_management") and gas == "N2O":
        return "manure_n2o"
    raise ValueError(f"Unsupported process/gas pair: {process}/{gas}")


def interpolated_multiplier(mults: dict, key: str, year: int) -> float:
    table = mults[key]
    if year in table:
        return float(table[year])
    if str(year) in table:
        return float(table[str(year)])
    years = sorted(int(y) for y in table.keys())
    values = [float(table[y]) if y in table else float(table[str(y)]) for y in years]
    return float(pd.Series(values, index=years).reindex(range(min(years), max(years) + 1)).interpolate().loc[year])


def main() -> None:
    cfg = load_config()
    baseline_year = int(cfg["emission_intensity"]["baseline_year"])
    baseline_su = float(cfg["baseline"]["baseline_2020_sheep_units"])

    hist = pd.read_csv(HIST_EMISSIONS)
    hist["year"] = pd.to_numeric(hist["year"], errors="coerce").astype(int)
    for col in ["emission_t_gas_yr", "emission_tCO2e_yr"]:
        hist[col] = pd.to_numeric(hist[col], errors="coerce")

    baseline = (
        hist[hist["year"] == baseline_year]
        .groupby(["process", "gas"], as_index=False)
        .agg(
            baseline_t_gas_yr=("emission_t_gas_yr", "sum"),
            baseline_tCO2e_yr=("emission_tCO2e_yr", "sum"),
        )
    )
    baseline["process_multiplier_key"] = baseline.apply(
        lambda r: multiplier_key(str(r["process"]), str(r["gas"])), axis=1
    )

    envelope = pd.read_csv(ACTIVITY_ENVELOPE)
    rows = []
    for _, e in envelope.iterrows():
        target_ssp = str(e["target_ssp"])
        year = int(e["year"])
        mults = cfg["emission_intensity"]["target_year_multipliers"][target_ssp]
        for quantile in ["p05", "p50", "p95", "mean"]:
            su = float(e[f"future_sheep_units_{quantile}_iam2020_anchor"])
            activity_scaler = su / baseline_su
            for _, b in baseline.iterrows():
                key = str(b["process_multiplier_key"])
                ef_mult = interpolated_multiplier(mults, key, year)
                t_gas = float(b["baseline_t_gas_yr"]) * activity_scaler * ef_mult
                gas = str(b["gas"])
                rows.append(
                    {
                        "target_ssp": target_ssp,
                        "year": year,
                        "quantile": quantile,
                        "process": b["process"],
                        "gas": gas,
                        "baseline_year": baseline_year,
                        "baseline_sheep_units": baseline_su,
                        "future_sheep_units": su,
                        "activity_scaler_vs_2020": activity_scaler,
                        "emission_factor_multiplier_vs_2020": ef_mult,
                        "future_emission_t_gas_yr": t_gas,
                        "future_emission_tCO2e_yr": t_gas * GWP[gas],
                        "status": "self_built_scenario_input_not_observation",
                    }
                )

    detail = pd.DataFrame(rows)
    total = (
        detail.groupby(["target_ssp", "year", "quantile", "gas"], as_index=False)
        .agg(
            future_emission_t_gas_yr=("future_emission_t_gas_yr", "sum"),
            future_emission_tCO2e_yr=("future_emission_tCO2e_yr", "sum"),
            future_sheep_units=("future_sheep_units", "first"),
            activity_scaler_vs_2020=("activity_scaler_vs_2020", "first"),
        )
    )
    total_all_gas = (
        total.groupby(["target_ssp", "year", "quantile"], as_index=False)
        .agg(
            future_emission_tCO2e_yr=("future_emission_tCO2e_yr", "sum"),
            future_sheep_units=("future_sheep_units", "first"),
            activity_scaler_vs_2020=("activity_scaler_vs_2020", "first"),
        )
    )

    detail_path = OUT_DIR / "phase8_future_livestock_emissions_envelope_by_process_2030_2100_snapshots.csv"
    gas_path = OUT_DIR / "phase8_future_livestock_emissions_envelope_by_gas_2030_2100_snapshots.csv"
    total_path = OUT_DIR / "phase8_future_livestock_emissions_envelope_total_2030_2100_snapshots.csv"
    detail.to_csv(detail_path, index=False, encoding="utf-8-sig")
    total.to_csv(gas_path, index=False, encoding="utf-8-sig")
    total_all_gas.to_csv(total_path, index=False, encoding="utf-8-sig")

    p50 = total_all_gas[total_all_gas["quantile"] == "p50"].copy()
    lines = [
        "# Phase 8.4 future livestock emissions envelope",
        "",
        "This is a self-built scenario input, not an observed future emissions product.",
        "",
        "## Method",
        "",
        "- Baseline process/gas emissions use the 2020 Phase 6 activity-data accounting chain.",
        "- Future activity scales with IAM sheep-unit envelope from Phase 8.4.",
        "- Emission-factor multipliers come from `config_future_livestock_activity.yml`.",
        "- Animal structure is held at the Phase 6 aggregate baseline until herd-structure scenarios are added.",
        "",
        "## P50 total CO2e",
        "",
    ]
    for _, row in p50.iterrows():
        lines.append(
            f"- {row['target_ssp']} {int(row['year'])}: {row['future_emission_tCO2e_yr'] / 1e6:.1f} MtCO2e/yr"
        )
    report = OUT_DIR / "phase8_future_livestock_emissions_envelope_report.md"
    report.write_text("\n".join(lines) + "\n", encoding="utf-8")

    print(detail_path)
    print(gas_path)
    print(total_path)
    print(report)


if __name__ == "__main__":
    main()
