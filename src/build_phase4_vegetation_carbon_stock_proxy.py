from __future__ import annotations

from pathlib import Path

import pandas as pd
import yaml


ROOT = Path(__file__).resolve().parents[1]
ASCII_ROOT = Path(os.environ.get("NETC_ASCII_ROOT", ROOT))
READ_ROOT = ASCII_ROOT if ASCII_ROOT.exists() else ROOT
IN_PATH = READ_ROOT / "outputs" / "phase4_grass_carbon" / "phase4_grass_carbon_allocation_sample.csv"
OUT_DIR = ROOT / "outputs" / "phase4_grass_carbon"
CHECKS_DIR = ROOT / "outputs" / "checks"


import os
def load_turnover_modes() -> tuple[float, float]:
    with (ROOT / "config_grass_carbon.yml").open("r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    turnover = cfg["vegetation_stock_turnover"]
    above = float(turnover["aboveground_residence_time_year"]["mode"])
    below = float(turnover["belowground_residence_time_year"]["mode"])
    return above, below


def build_stock_proxy(allocation: pd.DataFrame, above_rt: float, below_rt: float) -> pd.DataFrame:
    out = allocation[
        [
            "sample_id",
            "year",
            "npp_kgC_m2_yr",
            "anpp_fixed_kgC_m2_yr",
            "anpp_dynamic_kgC_m2_yr",
            "bnpp_fixed_kgC_m2_yr",
            "bnpp_dynamic_kgC_m2_yr",
            "fbnpp_fixed",
            "fbnpp_dynamic",
            "grass_fraction",
            "precip_mm_growing_season",
        ]
    ].copy()
    out["aboveground_residence_time_year"] = above_rt
    out["belowground_residence_time_year"] = below_rt
    out["agc_fixed_proxy_kgC_m2"] = out["anpp_fixed_kgC_m2_yr"] * above_rt
    out["agc_dynamic_proxy_kgC_m2"] = out["anpp_dynamic_kgC_m2_yr"] * above_rt
    out["bgc_fixed_proxy_kgC_m2"] = out["bnpp_fixed_kgC_m2_yr"] * below_rt
    out["bgc_dynamic_proxy_kgC_m2"] = out["bnpp_dynamic_kgC_m2_yr"] * below_rt
    out["vegetation_c_fixed_proxy_kgC_m2"] = out["agc_fixed_proxy_kgC_m2"] + out["bgc_fixed_proxy_kgC_m2"]
    out["vegetation_c_dynamic_proxy_kgC_m2"] = out["agc_dynamic_proxy_kgC_m2"] + out["bgc_dynamic_proxy_kgC_m2"]
    out["delta_dynamic_minus_fixed_vegetation_c_proxy_kgC_m2"] = (
        out["vegetation_c_dynamic_proxy_kgC_m2"] - out["vegetation_c_fixed_proxy_kgC_m2"]
    )
    out["stock_proxy_status"] = "sample_level_working_prior_turnover_not_final_stock"
    return out


def summarize(stock: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    yearly = (
        stock.groupby("year")
        .agg(
            n=("sample_id", "size"),
            npp_mean_kgC_m2_yr=("npp_kgC_m2_yr", "mean"),
            vegetation_c_fixed_proxy_mean_kgC_m2=("vegetation_c_fixed_proxy_kgC_m2", "mean"),
            vegetation_c_dynamic_proxy_mean_kgC_m2=("vegetation_c_dynamic_proxy_kgC_m2", "mean"),
            delta_dynamic_minus_fixed_vegetation_c_proxy_mean_kgC_m2=(
                "delta_dynamic_minus_fixed_vegetation_c_proxy_kgC_m2",
                "mean",
            ),
            agc_dynamic_proxy_mean_kgC_m2=("agc_dynamic_proxy_kgC_m2", "mean"),
            bgc_dynamic_proxy_mean_kgC_m2=("bgc_dynamic_proxy_kgC_m2", "mean"),
            fbnpp_dynamic_mean=("fbnpp_dynamic", "mean"),
            precip_gs_mean_mm=("precip_mm_growing_season", "mean"),
        )
        .reset_index()
    )
    overall = pd.DataFrame(
        {
            "metric": [
                "samples",
                "years",
                "vegetation_c_fixed_proxy_mean_kgC_m2",
                "vegetation_c_dynamic_proxy_mean_kgC_m2",
                "delta_dynamic_minus_fixed_vegetation_c_proxy_mean_kgC_m2",
                "agc_dynamic_proxy_mean_kgC_m2",
                "bgc_dynamic_proxy_mean_kgC_m2",
            ],
            "value": [
                len(stock),
                stock["year"].nunique(),
                stock["vegetation_c_fixed_proxy_kgC_m2"].mean(),
                stock["vegetation_c_dynamic_proxy_kgC_m2"].mean(),
                stock["delta_dynamic_minus_fixed_vegetation_c_proxy_kgC_m2"].mean(),
                stock["agc_dynamic_proxy_kgC_m2"].mean(),
                stock["bgc_dynamic_proxy_kgC_m2"].mean(),
            ],
        }
    )
    return yearly, overall


def write_report(overall: pd.DataFrame, above_rt: float, below_rt: float) -> None:
    vals = dict(zip(overall["metric"], overall["value"]))
    lines = [
        "# Phase 4.5 vegetation carbon stock proxy",
        "",
        "This is a sample-level calculation template for annual grassland vegetation carbon stock proxies. It is not the final raster stock estimate.",
        "",
        "## Working-Prior Turnover",
        "",
        f"- Aboveground residence time: {above_rt:.2f} yr",
        f"- Belowground residence time: {below_rt:.2f} yr",
        "",
        "## Overall Proxy Means",
        "",
        f"- Fixed-fBNPP vegetation C proxy: {vals['vegetation_c_fixed_proxy_mean_kgC_m2']:.5f} kgC m-2",
        f"- Dynamic-fBNPP vegetation C proxy: {vals['vegetation_c_dynamic_proxy_mean_kgC_m2']:.5f} kgC m-2",
        f"- Dynamic minus fixed proxy: {vals['delta_dynamic_minus_fixed_vegetation_c_proxy_mean_kgC_m2']:.5f} kgC m-2",
        f"- Dynamic AGC proxy: {vals['agc_dynamic_proxy_mean_kgC_m2']:.5f} kgC m-2",
        f"- Dynamic BGC proxy: {vals['bgc_dynamic_proxy_mean_kgC_m2']:.5f} kgC m-2",
        "",
        "## Guardrail",
        "",
        "This proxy is enough to test the data path from NPP allocation to a stock-like H1 quantity. Final annual vegetation carbon stock still needs full-raster fBNPP, area weighting, and calibrated turnover/residence-time uncertainty.",
    ]
    report = "\n".join(lines) + "\n"
    (OUT_DIR / "phase4_vegetation_carbon_stock_proxy_readme.md").write_text(report, encoding="utf-8")
    (CHECKS_DIR / "phase4_vegetation_carbon_stock_proxy_readme.md").write_text(report, encoding="utf-8")


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    CHECKS_DIR.mkdir(parents=True, exist_ok=True)
    above_rt, below_rt = load_turnover_modes()
    allocation = pd.read_csv(IN_PATH)
    stock = build_stock_proxy(allocation, above_rt, below_rt)
    yearly, overall = summarize(stock)
    stock.to_csv(OUT_DIR / "phase4_vegetation_carbon_stock_proxy_sample.csv", index=False, encoding="utf-8-sig")
    yearly.to_csv(OUT_DIR / "phase4_vegetation_carbon_stock_proxy_year_summary.csv", index=False, encoding="utf-8-sig")
    overall.to_csv(OUT_DIR / "phase4_vegetation_carbon_stock_proxy_overall_summary.csv", index=False, encoding="utf-8-sig")
    write_report(overall, above_rt, below_rt)
    print(OUT_DIR / "phase4_vegetation_carbon_stock_proxy_readme.md")


if __name__ == "__main__":
    main()
