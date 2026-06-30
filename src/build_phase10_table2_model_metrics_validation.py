from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
TABLE_DIR = ROOT / "outputs" / "tables"
CHECK_DIR = ROOT / "outputs" / "checks"

CSV_OUT = TABLE_DIR / "table2_model_metrics_validation_results.csv"
MD_OUT = TABLE_DIR / "table2_model_metrics_validation_results.md"
REPORT = CHECK_DIR / "phase10_table2_model_metrics_validation_report.md"


def fmt(value, digits=3):
    if pd.isna(value):
        return "NA"
    return f"{float(value):.{digits}f}"


def fmt_range(low, high, digits=3):
    return f"{fmt(low, digits)}-{fmt(high, digits)}"


def read_csv(path):
    return pd.read_csv(ROOT / path)


def npp_rf_row():
    metrics = read_csv("outputs/phase4_npp_model/phase4_npp_rf_baseline_metrics.csv")
    cv = metrics[metrics["validation"] == "spatial_cv_100km"]
    return {
        "evidence_chain": "H1 historical productivity",
        "model_or_check": "Historical NPP Random Forest",
        "validation_design": "100 km spatial-block 5-fold CV",
        "sample_or_scope": f"{int(cv['n'].sum()):,} fold test samples; 2001-2024 MOD17 target",
        "primary_metric": f"mean R2 {fmt(cv['r2'].mean())}; RMSE {fmt(cv['rmse'].mean(), 4)} kgC m-2 yr-1; MAE {fmt(cv['mae'].mean(), 4)}",
        "secondary_metric": f"OOB R2 {fmt(cv['oob_r2_train'].mean())}; fold R2 range {fmt_range(cv['r2'].min(), cv['r2'].max())}",
        "mainline_interpretation": "Supports the H1 productivity input, but it only validates production, not net climate benefit.",
        "boundary_or_next_validation": "Residual spatial structure is carried into uncertainty checks; H2/H3 offsets are evaluated separately.",
    }


def npp_residual_row():
    residual = ROOT / "outputs/checks/phase4_npp_rf_residual_spatial_diagnostics.md"
    text = residual.read_text(encoding="utf-8")
    values = {}
    for line in text.splitlines():
        if "Samples:" in line:
            values["samples"] = line.split(":", 1)[1].strip()
        elif "Bias, predicted minus observed:" in line:
            values["bias"] = line.split(":", 1)[1].strip()
        elif line.startswith("- RMSE:"):
            values["rmse"] = line.split(":", 1)[1].strip()
        elif "Moran's I" in line:
            values["moran"] = line.split(":", 1)[1].strip()
    return {
        "evidence_chain": "H1 model diagnostics",
        "model_or_check": "Historical NPP residual spatial diagnostics",
        "validation_design": "100 km block residual audit",
        "sample_or_scope": f"{values.get('samples', 'NA')} samples; 413 spatial blocks",
        "primary_metric": f"bias {values.get('bias', 'NA')}; RMSE {values.get('rmse', 'NA')}",
        "secondary_metric": f"block residual Moran's I {values.get('moran', 'NA')}",
        "mainline_interpretation": "Low mean bias supports the production proxy, while spatial residuals warn against overclaiming local precision.",
        "boundary_or_next_validation": "Residual hotspots should be revisited if they overlap high grazing or emission regions.",
    }


def future_npp_rf_row():
    metrics = read_csv("outputs/phase8_future_npp_model/phase8_future_compatible_npp_rf_metrics.csv")
    cv = metrics[metrics["validation"] == "spatial_cv_100km"]
    return {
        "evidence_chain": "H4 future productivity proxy",
        "model_or_check": "Future-compatible NPP Random Forest",
        "validation_design": "100 km spatial-block 5-fold CV; NDVI/EVI and soil moisture excluded",
        "sample_or_scope": f"{int(cv['n'].sum()):,} fold test samples; covariates extendable to SSP space",
        "primary_metric": f"mean R2 {fmt(cv['r2'].mean())}; RMSE {fmt(cv['rmse'].mean(), 4)} kgC m-2 yr-1; MAE {fmt(cv['mae'].mean(), 4)}",
        "secondary_metric": f"OOB R2 {fmt(cv['oob_r2_train'].mean())}; fold R2 range {fmt_range(cv['r2'].min(), cv['r2'].max())}",
        "mainline_interpretation": "Provides a usable future H1 proxy, but weaker skill than the historical RF keeps future NetC in screening status.",
        "boundary_or_next_validation": "Historical CMIP6 runs are now downloaded and model-specific ERA5-Land delta mapping is implemented; stronger gridded quantile mapping remains an optional refinement.",
    }


def edgar_row():
    comp = read_csv("outputs/checks/phase6_livestock_emissions_edgar_total_comparison_2001_2024.csv")
    corr = comp["raster_total_tCO2e_yr"].corr(comp["edgar_core_tCO2e_yr"])
    mean_ratio = comp["own_to_edgar_core_ratio"].mean()
    ratio_2024 = comp.loc[comp["year"] == 2024, "own_to_edgar_core_ratio"].iloc[0]
    return {
        "evidence_chain": "H3 emissions external check",
        "model_or_check": "Livestock CH4/N2O accounting vs EDGAR core sectors",
        "validation_design": "Study-area annual total and time-series comparison",
        "sample_or_scope": "2001-2024 annual totals; core sectors CH4 ENF, CH4 MNM, N2O MNM",
        "primary_metric": f"mean own/EDGAR ratio {fmt(mean_ratio)}; 2024 ratio {fmt(ratio_2024)}",
        "secondary_metric": f"annual Pearson r {fmt(corr)}",
        "mainline_interpretation": "Total magnitude is comparable by 2024, but weak annual correlation means H3 remains a conservative proxy check.",
        "boundary_or_next_validation": "Pixel-level EDGAR spatial validation still requires reprojection of 0.1 degree gridmaps.",
    }


def emission_mass_balance_row():
    summary = read_csv("outputs/checks/phase6_livestock_emissions_spatial_proxy_summary_2001_2024.csv")
    max_error = summary["mass_balance_error_tCO2e_yr"].abs().max()
    total_2024 = summary.loc[summary["year"] == 2024, "raster_total_tCO2e_yr"].iloc[0] / 1e6
    p95_2024 = summary.loc[summary["year"] == 2024, "p95_kgCO2e_m2_grass"].iloc[0]
    return {
        "evidence_chain": "H3 spatial allocation audit",
        "model_or_check": "Provincial livestock emissions downscaling",
        "validation_design": "Mass conservation against province-year accounting totals",
        "sample_or_scope": "2001-2024 annual 1 km grassland rasters",
        "primary_metric": f"max mass-balance error {max_error:.2e} tCO2e yr-1",
        "secondary_metric": f"2024 total {fmt(total_2024)} MtCO2e yr-1; p95 {fmt(p95_2024)} kgCO2e m-2 yr-1",
        "mainline_interpretation": "Downscaling conserves H3 totals, so offset ratios are not artifacts of raster allocation losses.",
        "boundary_or_next_validation": "Within-province spatial pattern is still based on fixed GLW4 2020 weights.",
    }


def livestock_scenario_row():
    envelope = read_csv("outputs/checks/phase8_future_livestock_activity_envelope_2030_2100_snapshots.csv")
    members = int(envelope["iam_member_count"].max())
    families = int(envelope["model_family_count"].max())
    base = envelope["baseline_2020_sheep_units"].iloc[0] / 1e6
    latest = envelope["latest_2024_sheep_units"].iloc[0] / 1e6
    ssp370_2100 = envelope[(envelope["target_ssp"] == "ssp370") & (envelope["year"] == 2100)].iloc[0]
    return {
        "evidence_chain": "H4 livestock activity scenario",
        "model_or_check": "IAM livestock-pressure envelope",
        "validation_design": "Scenario coverage and historical-anchor diagnostic",
        "sample_or_scope": f"up to {members} IAM members across {families} model families; SSP snapshots 2030/2050/2070/2100",
        "primary_metric": f"2020 anchor {fmt(base, 1)} million sheep units; latest 2024 {fmt(latest, 1)} million",
        "secondary_metric": f"SSP370 2100 p50 intensity {fmt(ssp370_2100['future_grazing_intensity_su_per_grass_km2_p50'], 1)} SU km-2",
        "mainline_interpretation": "Future livestock pressure is explicit scenario input, enabling H2/H3 offsets under SSPs.",
        "boundary_or_next_validation": "This is not observed future data; IAM variable coverage is uneven and must remain in uncertainty framing.",
    }


def robustness_row():
    robust = read_csv("outputs/checks/phase7_robustness_netc_classification_summary_2001_2024.csv")
    alt = robust[
        (robust["fbnpp_scheme"] != "dynamic")
        | (robust["gwp_scheme"] != "ar6")
    ]
    min_agreement = alt["classification_agreement_with_dynamic_ar6_same_depth"].min()
    top_2024 = robust[
        (robust["year"] == 2024)
        & (robust["depth"] == "topsoil_0_30cm")
        & (robust["fbnpp_scheme"] == "dynamic")
        & (robust["gwp_scheme"] == "ar6")
    ].iloc[0]
    return {
        "evidence_chain": "Historical NetC robustness",
        "model_or_check": "fBNPP/GWP/depth sensitivity classification",
        "validation_design": "Variant comparison against dynamic fBNPP + AR6 baseline",
        "sample_or_scope": "2001-2024; 0-30 cm and 0-100 cm; fixed/dynamic fBNPP; AR4/AR5/AR6",
        "primary_metric": f"minimum same-depth class agreement {fmt(min_agreement, 6)}",
        "secondary_metric": f"2024 topsoil baseline deficit share {fmt(top_2024['deficit_share'], 3)}",
        "mainline_interpretation": "Historical carbon-deficit direction is stable under these accounting variants.",
        "boundary_or_next_validation": "Does not replace final parameter distributions; it is a deterministic robustness screen.",
    }


def grazing_threshold_row():
    threshold = read_csv("outputs/checks/phase7_grazing_threshold_sensitivity_summary_2001_2024.csv")
    alt = threshold[threshold["threshold_variant"] != "baseline_tercile_p33_p67"]
    min_agreement = alt["classification_agreement_with_baseline_threshold"].min()
    top_2024 = threshold[
        (threshold["year"] == 2024)
        & (threshold["depth"] == "topsoil_0_30cm")
    ]
    netc_min = top_2024["netc_total_MtCO2e"].min()
    netc_max = top_2024["netc_total_MtCO2e"].max()
    return {
        "evidence_chain": "H2 grazing-threshold robustness",
        "model_or_check": "Stocking-intensity threshold sensitivity",
        "validation_design": "Four threshold schemes for light/moderate/heavy grazing",
        "sample_or_scope": "2001-2024; 0-30 cm and 0-100 cm NetC classifications",
        "primary_metric": f"minimum class agreement {fmt(min_agreement, 3)}",
        "secondary_metric": f"2024 topsoil NetC range {fmt(netc_min, 1)} to {fmt(netc_max, 1)} MtCO2e",
        "mainline_interpretation": "Changing grazing-class thresholds does not remove the broad offset signal.",
        "boundary_or_next_validation": "Final H2 still needs stronger calibration from sheep-unit pressure to biomass-consumption fraction.",
    }


def mask_sensitivity_row():
    mask = read_csv("outputs/checks/phase7_grass_mask_sensitivity_full_h1_summary_2001_2024.csv")
    alt = mask[mask["grass_mask_rule"] != "main_lc_type1_grass"]
    min_agreement = alt["classification_agreement_with_main_mask_on_common_area"].min()
    top_2024 = mask[
        (mask["year"] == 2024)
        & (mask["depth"] == "topsoil_0_30cm")
    ]
    deficit_min = top_2024["deficit_share"].min()
    deficit_max = top_2024["deficit_share"].max()
    return {
        "evidence_chain": "Grassland-mask robustness",
        "model_or_check": "MCD12Q1 four-rule full-H1 mask sensitivity",
        "validation_design": "Regenerate H1, H2, H3, and NetC under main/PFT/intersection/union masks",
        "sample_or_scope": "2001-2024; 0-30 cm and 0-100 cm",
        "primary_metric": f"minimum common-area agreement {fmt(min_agreement, 6)}",
        "secondary_metric": f"2024 topsoil deficit-share range {fmt(deficit_min, 3)}-{fmt(deficit_max, 3)}",
        "mainline_interpretation": "MCD12Q1 internal mask choice does not drive the main carbon-deficit conclusion.",
        "boundary_or_next_validation": "Dynamic World is still only a recent-year validation layer, not a full 2001-2024 replacement.",
    }


def uncertainty_row():
    mc = read_csv("outputs/checks/phase9_total_netc_monte_carlo_summary.csv")
    hist_2024 = mc[
        (mc["period"] == "historical")
        & (mc["year"] == 2024)
        & (mc["soil_depth"] == "topsoil_0_30cm")
    ].iloc[0]
    future_2100 = mc[
        (mc["period"] == "future")
        & (mc["year"] == 2100)
        & (mc["soil_depth"] == "topsoil_0_30cm")
    ]
    min_deficit = future_2100["deficit_probability"].min()
    max_deficit = future_2100["deficit_probability"].max()
    return {
        "evidence_chain": "H5 uncertainty propagation",
        "model_or_check": "Total-level Monte Carlo NetC screening",
        "validation_design": "1,000 draws per historical/future combination",
        "sample_or_scope": "Historical 2001-2024 and SSP snapshots; two soil depths",
        "primary_metric": f"2024 topsoil q50 {fmt(hist_2024['netc_balance_q50_MtCO2e'], 1)} MtCO2e; q05-q95 {fmt(hist_2024['netc_balance_q05_MtCO2e'], 1)} to {fmt(hist_2024['netc_balance_q95_MtCO2e'], 1)}",
        "secondary_metric": f"2100 topsoil SSP deficit probability range {fmt(min_deficit, 3)}-{fmt(max_deficit, 3)}",
        "mainline_interpretation": "The offset conclusion is expressed as interval and probability, not a single deterministic number.",
        "boundary_or_next_validation": "Current closeout uses Sun Table S4 fBNPP and the Ren class-bridge grazing response; rerun after emission-factor uncertainty, remaining H1 turnover, livestock-scenario assumptions, and any stronger quantile-mapping choices are locked.",
    }


def sensitivity_row():
    oat = read_csv("outputs/checks/phase9_oat_sensitivity_summary.csv")
    morris = read_csv("outputs/checks/phase9_morris_sensitivity_summary.csv")
    hist_oat = oat[(oat["period"] == "historical") & (oat["rank_within_period"] == 1)].iloc[0]
    fut_morris = morris[(morris["period"] == "future") & (morris["rank_within_period"] == 1)].iloc[0]
    return {
        "evidence_chain": "H5 sensitivity ranking",
        "model_or_check": "OAT and Morris-style total-balance screening",
        "validation_design": "Parameter perturbation and elementary-effect ranking",
        "sample_or_scope": "Historical H1/H2/H3 and future H1/H2/H3/activity factors",
        "primary_metric": f"historical OAT rank 1 {hist_oat['factor']} ({fmt(hist_oat['mean_abs_max_effect_MtCO2e'], 1)} MtCO2e)",
        "secondary_metric": f"future Morris rank 1 {fut_morris['factor']} (mu* {fmt(fut_morris['morris_mu_star_MtCO2e'], 1)} MtCO2e); sign flips 0",
        "mainline_interpretation": "The most fragile link is grazing pressure to SOC loss, not the existence of greening itself.",
        "boundary_or_next_validation": "This is total-balance screening, not pixel-level Sobol variance decomposition.",
    }


def rows():
    return [
        npp_rf_row(),
        npp_residual_row(),
        future_npp_rf_row(),
        edgar_row(),
        emission_mass_balance_row(),
        livestock_scenario_row(),
        robustness_row(),
        grazing_threshold_row(),
        mask_sensitivity_row(),
        uncertainty_row(),
        sensitivity_row(),
    ]


def markdown_table(df):
    cols = [
        "evidence_chain",
        "model_or_check",
        "validation_design",
        "primary_metric",
        "secondary_metric",
        "boundary_or_next_validation",
    ]
    lines = []
    lines.append("| " + " | ".join(cols) + " |")
    lines.append("| " + " | ".join(["---"] * len(cols)) + " |")
    for _, row in df.iterrows():
        cells = [str(row[col]).replace("\n", " ").replace("|", "/") for col in cols]
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def main():
    TABLE_DIR.mkdir(parents=True, exist_ok=True)
    CHECK_DIR.mkdir(parents=True, exist_ok=True)

    df = pd.DataFrame(rows())
    df.insert(0, "table_row", range(1, len(df) + 1))
    df.to_csv(CSV_OUT, index=False, encoding="utf-8-sig")

    md = [
        "# Table 2. Model metrics and validation results",
        "",
        "This table keeps model skill, external checks, robustness screens, and uncertainty diagnostics separate. It supports the fixed storyline by showing that greening/productivity evidence is only the H1 input, while net climate benefit depends on H2 soil-carbon loss, H3 livestock CH4/N2O emissions, H4 future scenarios, and H5 uncertainty.",
        "",
        markdown_table(df),
        "",
        "Note: rows labelled as screening or working-prior diagnostics should not be described as final calibrated inference. CMIP6 delta mapping is now implemented, while stronger gridded quantile mapping and pixel-level EDGAR spatial validation remain refinements.",
    ]
    MD_OUT.write_text("\n".join(md) + "\n", encoding="utf-8")

    completed_rows = len(df)
    boundary_rows = df["boundary_or_next_validation"].str.contains(
        "incomplete|still|Working|requires|remain|not", case=False, regex=True
    ).sum()
    report = [
        "# Phase 10 Table 2 Model Metrics and Validation Report",
        "",
        f"Rows written: {completed_rows}",
        f"Rows with explicit remaining validation boundary: {boundary_rows}",
        "",
        "Outputs:",
        f"- `{CSV_OUT.relative_to(ROOT)}`",
        f"- `{MD_OUT.relative_to(ROOT)}`",
        "",
        "Mainline interpretation:",
        "- H1 productivity modeling is validated with strong historical spatial CV, but future-compatible skill is lower and remains a proxy.",
        "- H3 accounting conserves totals and is comparable to EDGAR in magnitude by 2024, while EDGAR time-series correlation and spatial validation stay limited.",
        "- Robustness and sensitivity screens preserve the carbon-deficit direction and identify H2 grazing/SOC response as the main fragile link.",
        "",
        "Boundary: Table 2 is a manuscript draft table, not a final validation certificate. It records current screening evidence and names the unresolved validation work needed before final submission language.",
    ]
    REPORT.write_text("\n".join(report) + "\n", encoding="utf-8")

    print(CSV_OUT)
    print(MD_OUT)
    print(REPORT)


if __name__ == "__main__":
    main()
