from pathlib import Path

import pandas as pd
import yaml


ROOT = Path(__file__).resolve().parents[1]
TABLE_DIR = ROOT / "outputs" / "tables"
CHECK_DIR = ROOT / "outputs" / "checks"
CSV_OUT = TABLE_DIR / "supplementary_table_uncertainty_parameters_sources.csv"
MD_OUT = TABLE_DIR / "supplementary_table_uncertainty_parameters_sources.md"
REPORT = CHECK_DIR / "phase10_supplementary_table_uncertainty_parameters_report.md"

CONFIG = ROOT / "uncertainty_config.yml"
ASSUMPTIONS = ROOT / "outputs" / "uncertainty" / "total_netc_monte_carlo" / "phase9_total_netc_monte_carlo_assumptions.csv"


def compact(value) -> str:
    if value is None:
        return ""
    if isinstance(value, dict):
        return "; ".join(f"{k}={compact(v)}" for k, v in value.items())
    if isinstance(value, list):
        return ", ".join(compact(v) for v in value)
    return str(value)


def row(module, parameter, role, distribution, value_or_range, source, used_in_mc, status, boundary):
    return {
        "module": module,
        "parameter": parameter,
        "role_in_netc": role,
        "distribution_or_rule": distribution,
        "value_or_range": value_or_range,
        "source": source,
        "used_in_current_mc": used_in_mc,
        "status": status,
        "mainline_boundary": boundary,
    }


def rows_from_config(cfg: dict) -> list[dict[str, str]]:
    p = cfg["parameters"]
    rows = []
    gcm = p["gcm_ensemble"]
    rows.append(
        row(
            "H4/H5",
            "GCM ensemble membership",
            gcm["role"],
            gcm["sampling_rule"],
            compact(gcm["ensemble_sizes"]),
            gcm["inventory"],
            "partly; future MC uses uncertainty multiplier, not explicit per-GCM raster draws",
            gcm["status"],
            "SSP370 has a 7-GCM ensemble; all others have 8 members.",
        )
    )
    bc = p["cmip6_bias_correction"]
    rows.append(
        row(
            "H4/H5",
            "CMIP6 bias correction",
            bc["role"],
            bc["distribution"],
            f"mean={bc['mean_multiplier']}; sd={bc['sd_multiplier']}",
            "uncertainty_config.yml",
            "no",
            bc["status"],
            "Historical CMIP6 runs have been downloaded and model-specific ERA5-Land delta mapping is implemented; stronger gridded quantile mapping remains optional.",
        )
    )
    fbnpp = p["fbnpp"]
    rows.append(
        row(
            "H1",
            "fixed fBNPP fraction",
            fbnpp["role"],
            fbnpp["fixed_fraction"]["distribution"],
            compact({k: v for k, v in fbnpp["fixed_fraction"].items() if k != "distribution"}),
            fbnpp["config_file"],
            "indirectly through H1 multiplier and deterministic sensitivity",
            "working prior",
            "Does not by itself prove net benefit; it only scales the H1 gain term.",
        )
    )
    rows.append(
        row(
            "H1",
            "dynamic fBNPP-precipitation relationship",
            fbnpp["role"],
            fbnpp["dynamic_relationship"]["distribution"],
            compact({k: v for k, v in fbnpp["dynamic_relationship"].items() if k != "distribution"}),
            fbnpp["config_file"],
            "indirectly through H1 multiplier and deterministic dynamic/fixed comparison",
            fbnpp["dynamic_relationship"]["status"],
            "Table S4 coefficients are entered; only intercept-slope covariance is optional if joint parameter draws are implemented.",
        )
    )
    veg = p["vegetation_carbon_conversion"]
    rows.append(
        row(
            "H1",
            "vegetation stock turnover",
            veg["role"],
            "triangular placeholders",
            compact(veg["vegetation_stock_turnover"]),
            veg["config_file"],
            "indirectly through H1 working multiplier",
            veg["vegetation_stock_turnover"]["status"],
            "Current core route uses NPP stock proxy, not final biomass residence-time inference.",
        )
    )
    npp = p["npp_model"]
    rows.append(
        row(
            "H1",
            "NPP model residual error",
            npp["role"],
            npp["distribution"],
            compact(npp["spatial_cv_100km_mean"]),
            npp["metrics_source"],
            "yes; represented by H1 positive-sink multipliers",
            npp["status"],
            "High historical skill supports H1 input, while future-compatible model skill is lower.",
        )
    )
    soil = p["soilgrids_soc_bd"]
    rows.append(
        row(
            "H2",
            "Soil carbon stock and bulk density",
            soil["role"],
            soil["sampling_rule"],
            f"depths={compact(soil['depths'])}; grassland mean kgC m-2={compact(soil['grassland_weighted_mean_kgC_m2'])}",
            soil["scs_summary"],
            "yes; folded into H2 grazing-loss multiplier and depth sensitivity",
            soil["status"],
            "0-30 cm and 0-100 cm are kept separate because depth changes the loss magnitude.",
        )
    )
    grazing = p["grazing_response"]
    rows.append(
        row(
            "H2",
            "Grazing response to SOC loss",
            grazing["role"],
            grazing["distribution"],
            grazing["response_variable"],
            grazing["config_file"],
            "yes; triangular low=0.70, mode=1.00, high=1.40 in current MC",
            grazing["status"],
            "This is the dominant sensitivity source and the key calibration need.",
        )
    )
    ef = p["emission_factors"]
    rows.append(
        row(
            "H3",
            "Livestock emission factors",
            ef["role"],
            ef["sampling_rule"],
            compact(ef["processes"]),
            ef["main_factor_table"],
            "yes; triangular low=0.80, mode=1.00, high=1.25 in current MC",
            "working prior",
            "Emission factors affect NetC, but current sensitivity ranks H2 above H3.",
        )
    )
    gwp = p["gwp"]
    rows.append(
        row(
            "H3",
            "GWP100 conversion",
            gwp["role"],
            "AR6 main; AR5/AR4 sensitivity",
            compact({"main": gwp["main"], "sensitivity": gwp["sensitivity"]}),
            "uncertainty_config.yml",
            "yes; deterministic AR4/AR5/AR6 sensitivity and H3 multiplier",
            "implemented",
            "GWP sensitivity does not flip the historical NetC sign under current tests.",
        )
    )
    livestock = p["livestock_activity"]
    rows.append(
        row(
            "H2/H3",
            "Historical livestock inventory uncertainty",
            livestock["role"],
            livestock["historical_inventory"]["distribution"],
            f"sd_multiplier={livestock['historical_inventory']['sd_multiplier']}",
            livestock["historical_inventory"]["source"],
            "partly; historical total MC uses H2/H3 multipliers",
            livestock["historical_inventory"]["status"],
            "Province inventory is complete enough for screening, but city-level split remains later refinement.",
        )
    )
    rows.append(
        row(
            "H2/H3",
            "Future livestock activity envelope",
            livestock["role"],
            livestock["future_scenarios"]["sampling_rule"],
            "P05/P50/P95 by SSP-year from IAM pressure scalers",
            livestock["future_scenarios"]["activity_envelope"],
            "yes",
            livestock["future_scenarios"]["status"],
            "Future livestock activity is a self-built scenario envelope, not observation.",
        )
    )
    land = p["land_use"]
    rows.append(
        row(
            "H4",
            "Future land-use uncertainty",
            land["role"],
            compact(land["scenarios"]),
            "future LULC grassland and urban-pressure alternatives",
            land["source_decision"],
            "partly; current future MC uses processed future LULC, not full fixed/low/high envelope",
            land["status"],
            "Land-use sensitivity envelope remains less complete than H2/H3 uncertainty.",
        )
    )
    return rows


def rows_from_assumptions() -> list[dict[str, str]]:
    if not ASSUMPTIONS.exists():
        return []
    assumptions = pd.read_csv(ASSUMPTIONS)
    rows = []
    for _, r in assumptions.iterrows():
        rows.append(
            row(
                str(r["module"]),
                str(r["parameter"]),
                "active total-level MC assumption",
                str(r["distribution"]),
                str(r["value"]),
                str(r["source"]),
                "yes",
                str(r["status"]),
                "This records the implemented Phase 9 screening prior; final submission should rerun after parameter locking.",
            )
        )
    return rows


def markdown_table(df: pd.DataFrame) -> str:
    cols = [
        "module",
        "parameter",
        "distribution_or_rule",
        "value_or_range",
        "used_in_current_mc",
        "status",
        "mainline_boundary",
    ]
    lines = ["| " + " | ".join(cols) + " |", "| " + " | ".join(["---"] * len(cols)) + " |"]
    for _, r in df.iterrows():
        cells = [str(r[c]).replace("\n", " ").replace("|", "/") for c in cols]
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def main() -> None:
    TABLE_DIR.mkdir(parents=True, exist_ok=True)
    CHECK_DIR.mkdir(parents=True, exist_ok=True)
    cfg = yaml.safe_load(CONFIG.read_text(encoding="utf-8"))
    df = pd.DataFrame(rows_from_config(cfg) + rows_from_assumptions())
    df.insert(0, "table_row", range(1, len(df) + 1))
    df.to_csv(CSV_OUT, index=False, encoding="utf-8-sig")

    md = [
        "# Supplementary Table. Parameter distributions and uncertainty sources",
        "",
        "This table separates conceptual uncertainty sources from the active Phase 9 screening priors. It keeps the main storyline honest: H1 greening/productivity uncertainty, H2 grazing soil-carbon loss, H3 livestock emissions, H4 future scenario uncertainty, and H5 propagation are tracked as separate terms.",
        "",
        markdown_table(df),
        "",
        "Note: entries marked placeholder or working prior should be rerun after emission-factor, livestock-scenario, remaining H1 turnover, and any stronger quantile-mapping decisions. Sun Table S4 fBNPP coefficients and the Ren class-bridge grazing response are already entered.",
    ]
    MD_OUT.write_text("\n".join(md) + "\n", encoding="utf-8")

    active = int((df["used_in_current_mc"].str.lower() == "yes").sum())
    placeholder = int(df["status"].str.contains("placeholder|working prior|pending|not yet", case=False, regex=True).sum())
    report = [
        "# Phase 10 Supplementary Uncertainty Parameter Table Report",
        "",
        f"Rows written: {len(df)}",
        f"Rows directly marked as active in current MC: {active}",
        f"Rows with placeholder/working/pending status: {placeholder}",
        "",
        "Mainline interpretation:",
        "- The active screening priors are sufficient to show that offset risk remains robust in the current workflow.",
        "- The table also makes the limits explicit: Sun Table S4 fBNPP coefficients and the Ren class-bridge grazing response are entered; the main remaining refinements are emission-factor uncertainty, H1 turnover, livestock-scenario assumptions, and any stronger gridded quantile mapping.",
        "",
        "Outputs:",
        f"- `{CSV_OUT.relative_to(ROOT)}`",
        f"- `{MD_OUT.relative_to(ROOT)}`",
    ]
    REPORT.write_text("\n".join(report) + "\n", encoding="utf-8")
    print(CSV_OUT)
    print(MD_OUT)
    print(REPORT)


if __name__ == "__main__":
    main()
