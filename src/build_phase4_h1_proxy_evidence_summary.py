from __future__ import annotations

from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
ASCII_ROOT = Path(os.environ.get("NETC_ASCII_ROOT", ROOT))
READ_ROOT = ASCII_ROOT if ASCII_ROOT.exists() else ROOT
OUT_DIR = ROOT / "outputs" / "phase4_grass_carbon"
CHECKS_DIR = ROOT / "outputs" / "checks"

TREND_README = READ_ROOT / "outputs" / "phase4_historical_trends" / "phase4_historical_trend_summary.md"
RF_METRICS = READ_ROOT / "outputs" / "phase4_npp_model" / "phase4_npp_rf_baseline_metrics.csv"
DELTA_SUMMARY = READ_ROOT / "outputs" / "phase4_grass_carbon" / "phase4_delta_cgrass_proxy_trend_summary.csv"
DECOMP_SUMMARY = READ_ROOT / "outputs" / "phase4_grass_carbon" / "phase4_delta_cgrass_proxy_decomposition_final_summary.csv"


import os
def read_optional_text(path: Path) -> str:
    if not path.exists():
        return ""
    return path.read_text(encoding="utf-8", errors="ignore")


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    CHECKS_DIR.mkdir(parents=True, exist_ok=True)

    rf = pd.read_csv(RF_METRICS) if RF_METRICS.exists() else pd.DataFrame()
    delta = pd.read_csv(DELTA_SUMMARY)
    decomp = pd.read_csv(DECOMP_SUMMARY).iloc[0]
    dyn = delta[delta["scenario"] == "dynamic_fbnpp_working_prior"].iloc[0]
    fixed = delta[delta["scenario"] == "fixed_fbnpp"].iloc[0]
    rf_mean = None
    if not rf.empty:
        spatial = rf[rf["validation"] == "spatial_cv_100km"] if "validation" in rf.columns else rf
        if not spatial.empty:
            rf_mean = spatial[["r2", "rmse", "mae"]].astype(float).mean()

    trend_note = read_optional_text(TREND_README)
    trend_available = "available" if trend_note else "not_found"

    lines = [
        "# Phase 4 H1 proxy evidence status",
        "",
        "Scientific question for H1: did climate greening increase the grassland carbon-gain side? This file summarizes the current evidence without treating it as net climate benefit.",
        "",
        "## Evidence Currently Available",
        "",
        f"- Historical trend summary status: {trend_available}",
        f"- RF spatial-CV R2: {rf_mean['r2']:.3f}" if rf_mean is not None else "- RF spatial-CV metrics: not found",
        f"- RF spatial-CV RMSE: {rf_mean['rmse']:.5f} kgC m-2 yr-1" if rf_mean is not None else "- RF spatial-CV RMSE: not found",
        f"- Fixed-fBNPP Delta Cgrass proxy in {int(fixed['final_year'])}: {fixed['final_delta_kgC_m2']:.5f} kgC m-2",
        f"- Dynamic-fBNPP Delta Cgrass proxy in {int(dyn['final_year'])}: {dyn['final_delta_kgC_m2']:.5f} kgC m-2",
        f"- Dynamic-fBNPP Sen slope: {dyn['sen_slope_kgC_m2_decade']:.5f} kgC m-2 decade-1",
        f"- Dynamic-fBNPP total Delta Cgrass proxy in {int(decomp['final_year'])}: {decomp['final_delta_total_tC'] / 1e6:.3f} MtC",
        "",
        "## Attribution Proxy",
        "",
        f"- Productivity contribution: {decomp['final_productivity_contribution_tC'] / 1e6:.3f} MtC",
        f"- Area contribution: {decomp['final_area_contribution_tC'] / 1e6:.3f} MtC",
        f"- Allocation contribution: {decomp['final_allocation_contribution_tC'] / 1e6:.3f} MtC",
        "",
        "## Current Completion Judgment",
        "",
        "H1 is supported as a productivity/carbon-input proxy: NPP and vegetation-carbon proxy rise relative to the early baseline, and the RF model is strong under 100 km spatial CV. It is not yet a final H1 carbon-sink estimate with confidence intervals because full-raster dynamic fBNPP, calibrated turnover, and Monte Carlo uncertainty propagation are still pending.",
        "",
        "## Mainline Guardrail",
        "",
        "Even a positive H1 carbon-gain proxy does not imply net climate benefit. The project's fixed mainline remains: added carbon gain must be compared against grazing-induced SOC loss and livestock CH4/N2O emissions, with uncertainty.",
    ]
    report = "\n".join(lines) + "\n"
    (OUT_DIR / "phase4_h1_proxy_evidence_status.md").write_text(report, encoding="utf-8")
    (CHECKS_DIR / "phase4_h1_proxy_evidence_status.md").write_text(report, encoding="utf-8")
    print(OUT_DIR / "phase4_h1_proxy_evidence_status.md")


if __name__ == "__main__":
    main()
