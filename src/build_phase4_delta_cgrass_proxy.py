from __future__ import annotations

from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
ASCII_ROOT = Path(os.environ.get("NETC_ASCII_ROOT", ROOT))
READ_ROOT = ASCII_ROOT if ASCII_ROOT.exists() else ROOT
IN_PATH = READ_ROOT / "outputs" / "phase4_grass_carbon" / "phase4_vegetation_carbon_stock_proxy_year_summary.csv"
OUT_DIR = ROOT / "outputs" / "phase4_grass_carbon"
CHECKS_DIR = ROOT / "outputs" / "checks"

BASELINE_YEARS = [2001, 2002, 2003]


import os
def sen_slope_per_decade(years: np.ndarray, values: np.ndarray) -> float:
    slopes = []
    for i, j in combinations(range(len(years)), 2):
        if years[j] != years[i] and np.isfinite(values[i]) and np.isfinite(values[j]):
            slopes.append((values[j] - values[i]) / (years[j] - years[i]))
    if not slopes:
        return float("nan")
    return float(np.median(slopes) * 10.0)


def build_delta(yearly: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    df = yearly.copy()
    fixed_col = "vegetation_c_fixed_proxy_mean_kgC_m2"
    dynamic_col = "vegetation_c_dynamic_proxy_mean_kgC_m2"
    baseline = df[df["year"].isin(BASELINE_YEARS)]
    if baseline.empty:
        raise ValueError("Baseline years are missing from the vegetation carbon proxy summary.")

    fixed_base = baseline[fixed_col].mean()
    dynamic_base = baseline[dynamic_col].mean()
    df["baseline_years"] = "-".join(str(y) for y in BASELINE_YEARS)
    df["delta_cgrass_fixed_proxy_kgC_m2"] = df[fixed_col] - fixed_base
    df["delta_cgrass_dynamic_proxy_kgC_m2"] = df[dynamic_col] - dynamic_base
    df["annual_change_cgrass_fixed_proxy_kgC_m2_yr"] = df[fixed_col].diff()
    df["annual_change_cgrass_dynamic_proxy_kgC_m2_yr"] = df[dynamic_col].diff()
    df["delta_dynamic_minus_fixed_delta_cgrass_proxy_kgC_m2"] = (
        df["delta_cgrass_dynamic_proxy_kgC_m2"] - df["delta_cgrass_fixed_proxy_kgC_m2"]
    )

    years = df["year"].to_numpy(dtype=float)
    summary = pd.DataFrame(
        [
            {
                "scenario": "fixed_fbnpp",
                "baseline_mean_kgC_m2": fixed_base,
                "final_year": int(df["year"].max()),
                "final_delta_kgC_m2": float(df.loc[df["year"].idxmax(), "delta_cgrass_fixed_proxy_kgC_m2"]),
                "sen_slope_kgC_m2_decade": sen_slope_per_decade(years, df[fixed_col].to_numpy(dtype=float)),
                "mean_annual_change_kgC_m2_yr": float(df["annual_change_cgrass_fixed_proxy_kgC_m2_yr"].mean()),
            },
            {
                "scenario": "dynamic_fbnpp_working_prior",
                "baseline_mean_kgC_m2": dynamic_base,
                "final_year": int(df["year"].max()),
                "final_delta_kgC_m2": float(df.loc[df["year"].idxmax(), "delta_cgrass_dynamic_proxy_kgC_m2"]),
                "sen_slope_kgC_m2_decade": sen_slope_per_decade(years, df[dynamic_col].to_numpy(dtype=float)),
                "mean_annual_change_kgC_m2_yr": float(df["annual_change_cgrass_dynamic_proxy_kgC_m2_yr"].mean()),
            },
        ]
    )
    return df, summary


def write_report(delta: pd.DataFrame, summary: pd.DataFrame) -> None:
    fixed = summary[summary["scenario"] == "fixed_fbnpp"].iloc[0]
    dyn = summary[summary["scenario"] == "dynamic_fbnpp_working_prior"].iloc[0]
    final_year = int(delta["year"].max())
    lines = [
        "# Phase 4.5 Delta Cgrass proxy",
        "",
        "This diagnostic converts the sample-level vegetation-carbon-stock proxy into Delta Cgrass relative to the 2001-2003 baseline. It is a calculation bridge, not the final H1 carbon-sink estimate.",
        "",
        "## Baseline",
        "",
        f"- Baseline years: {', '.join(str(y) for y in BASELINE_YEARS)}",
        f"- Final year evaluated: {final_year}",
        "",
        "## Proxy Results",
        "",
        f"- Fixed-fBNPP baseline vegetation C proxy: {fixed['baseline_mean_kgC_m2']:.5f} kgC m-2",
        f"- Fixed-fBNPP {final_year} Delta Cgrass proxy: {fixed['final_delta_kgC_m2']:.5f} kgC m-2",
        f"- Fixed-fBNPP Sen slope: {fixed['sen_slope_kgC_m2_decade']:.5f} kgC m-2 decade-1",
        f"- Dynamic-fBNPP baseline vegetation C proxy: {dyn['baseline_mean_kgC_m2']:.5f} kgC m-2",
        f"- Dynamic-fBNPP {final_year} Delta Cgrass proxy: {dyn['final_delta_kgC_m2']:.5f} kgC m-2",
        f"- Dynamic-fBNPP Sen slope: {dyn['sen_slope_kgC_m2_decade']:.5f} kgC m-2 decade-1",
        "",
        "## Outputs",
        "",
        "- `outputs/phase4_grass_carbon/phase4_delta_cgrass_proxy_year_summary.csv`",
        "- `outputs/phase4_grass_carbon/phase4_delta_cgrass_proxy_trend_summary.csv`",
        "",
        "## Guardrail",
        "",
        "Delta Cgrass here is still a sample-level H1 proxy. It does not include grazing SOC loss or livestock CH4/N2O emissions, so it cannot be presented as net climate benefit.",
    ]
    report = "\n".join(lines) + "\n"
    (OUT_DIR / "phase4_delta_cgrass_proxy_readme.md").write_text(report, encoding="utf-8")
    (CHECKS_DIR / "phase4_delta_cgrass_proxy_readme.md").write_text(report, encoding="utf-8")


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    CHECKS_DIR.mkdir(parents=True, exist_ok=True)
    yearly = pd.read_csv(IN_PATH)
    delta, summary = build_delta(yearly)
    delta.to_csv(OUT_DIR / "phase4_delta_cgrass_proxy_year_summary.csv", index=False, encoding="utf-8-sig")
    summary.to_csv(OUT_DIR / "phase4_delta_cgrass_proxy_trend_summary.csv", index=False, encoding="utf-8-sig")
    write_report(delta, summary)
    print(OUT_DIR / "phase4_delta_cgrass_proxy_readme.md")


if __name__ == "__main__":
    main()
