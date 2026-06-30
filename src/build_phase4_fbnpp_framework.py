from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import yaml


ROOT = Path(__file__).resolve().parents[1]
ASCII_ROOT = Path(os.environ.get("NETC_ASCII_ROOT", ROOT))
READ_ROOT = ASCII_ROOT if ASCII_ROOT.exists() else ROOT
OUT_DIR = ROOT / "outputs" / "phase4_fbnpp"


def load_config() -> dict:
    with (ROOT / "config_fbnpp.yml").open("r", encoding="utf-8") as f:
        return yaml.safe_load(f)


import os
def clipped_precip(values: pd.Series, cfg: dict) -> pd.Series:
    bounds = cfg["source"]["precipitation_range_mm_growing_season"]
    return values.clip(lower=float(bounds["min"]), upper=float(bounds["max"]))


def dynamic_fbnpp(precip_gs_mm: pd.Series, cfg: dict) -> pd.Series:
    params = cfg["dynamic_fbnpp"]["working_prior_not_final"]
    raw = float(params["intercept"]) + float(params["slope_per_mm"]) * clipped_precip(precip_gs_mm, cfg)
    unc = cfg["dynamic_fbnpp"]["uncertainty"]
    return raw.clip(lower=float(unc["lower_bound"]), upper=float(unc["upper_bound"]))


def build_sample_comparison(cfg: dict) -> pd.DataFrame:
    sample_path = READ_ROOT / "data_processed" / "model_inputs" / "phase4_npp_model_sample_2001_2024.csv"
    sample = pd.read_csv(sample_path)
    out = sample[
        [
            "sample_id",
            "year",
            "npp_kgC_m2_yr",
            "precip_mm_growing_season",
            "grass_fraction",
            "ndvi_growing_mean",
            "evi_growing_mean",
        ]
    ].copy()
    fixed = float(cfg["fixed_fbnpp"]["value"])
    out["fbnpp_fixed"] = fixed
    out["fbnpp_dynamic"] = dynamic_fbnpp(out["precip_mm_growing_season"], cfg)
    out["bnpp_fixed_kgC_m2_yr"] = out["npp_kgC_m2_yr"] * out["fbnpp_fixed"]
    out["anpp_fixed_kgC_m2_yr"] = out["npp_kgC_m2_yr"] * (1.0 - out["fbnpp_fixed"])
    out["bnpp_dynamic_kgC_m2_yr"] = out["npp_kgC_m2_yr"] * out["fbnpp_dynamic"]
    out["anpp_dynamic_kgC_m2_yr"] = out["npp_kgC_m2_yr"] * (1.0 - out["fbnpp_dynamic"])
    out["delta_dynamic_minus_fixed_fbnpp"] = out["fbnpp_dynamic"] - out["fbnpp_fixed"]
    out["delta_dynamic_minus_fixed_bnpp_kgC_m2_yr"] = out["bnpp_dynamic_kgC_m2_yr"] - out["bnpp_fixed_kgC_m2_yr"]
    return out


def summarize(df: pd.DataFrame, cfg: dict) -> None:
    summary = df.groupby("year").agg(
        n=("sample_id", "size"),
        precip_gs_mean_mm=("precip_mm_growing_season", "mean"),
        fbnpp_fixed_mean=("fbnpp_fixed", "mean"),
        fbnpp_dynamic_mean=("fbnpp_dynamic", "mean"),
        delta_fbnpp_mean=("delta_dynamic_minus_fixed_fbnpp", "mean"),
        delta_bnpp_mean_kgC_m2_yr=("delta_dynamic_minus_fixed_bnpp_kgC_m2_yr", "mean"),
    ).reset_index()
    summary.to_csv(OUT_DIR / "phase4_fixed_vs_dynamic_fbnpp_year_summary.csv", index=False, encoding="utf-8-sig")

    q = df[
        [
            "fbnpp_dynamic",
            "delta_dynamic_minus_fixed_fbnpp",
            "delta_dynamic_minus_fixed_bnpp_kgC_m2_yr",
        ]
    ].quantile([0.05, 0.5, 0.95])
    q_rows = ["| quantile | fbnpp_dynamic | delta_fbnpp | delta_bnpp_kgC_m2_yr |", "|---:|---:|---:|---:|"]
    for idx, row in q.iterrows():
        q_rows.append(
            f"| {idx:.2f} | {row['fbnpp_dynamic']:.6g} | {row['delta_dynamic_minus_fixed_fbnpp']:.6g} | {row['delta_dynamic_minus_fixed_bnpp_kgC_m2_yr']:.6g} |"
        )

    lines = [
        "# Phase 4 dynamic fBNPP framework",
        "",
        "This is a calculation framework for comparing fixed and precipitation-sensitive belowground allocation. It is deliberately run on the Phase 4 NPP sample table first, not full rasters, so the model interface can be checked before heavy computation.",
        "",
        "## Current parameter status",
        "",
        f"- Reference: {cfg['source']['primary_reference']}",
        f"- Evidence status: {cfg['source']['local_evidence_status']}",
        f"- Precipitation range: {cfg['source']['precipitation_range_mm_growing_season']['min']}-{cfg['source']['precipitation_range_mm_growing_season']['max']} mm growing season",
        f"- Fixed fBNPP baseline: {cfg['fixed_fbnpp']['value']}",
        f"- Dynamic working prior: intercept {cfg['dynamic_fbnpp']['working_prior_not_final']['intercept']}, slope {cfg['dynamic_fbnpp']['working_prior_not_final']['slope_per_mm']} per mm",
        "",
        "## Sample comparison quantiles",
        "",
        *q_rows,
        "",
        "## Guardrail",
        "",
        "The current dynamic coefficients are marked as a working prior, not final extracted Sun et al. coefficients. This file makes the pipeline executable and keeps the uncertainty slot explicit; final inference must replace the coefficients after full-text or supplement extraction.",
    ]
    (OUT_DIR / "phase4_fbnpp_framework_summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    cfg = load_config()
    comparison = build_sample_comparison(cfg)
    comparison.to_csv(OUT_DIR / "phase4_fixed_vs_dynamic_fbnpp_sample_comparison.csv", index=False, encoding="utf-8-sig")
    summarize(comparison, cfg)
    print(OUT_DIR / "phase4_fixed_vs_dynamic_fbnpp_sample_comparison.csv")
    print(OUT_DIR / "phase4_fbnpp_framework_summary.md")


if __name__ == "__main__":
    main()
