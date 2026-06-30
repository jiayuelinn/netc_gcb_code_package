from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
ASCII_ROOT = Path(os.environ.get("NETC_ASCII_ROOT", ROOT))
READ_ROOT = ASCII_ROOT if ASCII_ROOT.exists() else ROOT
IN_DIR = READ_ROOT / "outputs" / "phase4_fbnpp"
OUT_DIR = ROOT / "outputs" / "phase4_fbnpp"
CHECKS_DIR = ROOT / "outputs" / "checks"


import os
def classify_hydro_years(year_summary: pd.DataFrame) -> pd.DataFrame:
    out = year_summary.copy()
    out["precip_rank"] = out["precip_gs_mean_mm"].rank(method="first")
    out["hydro_class"] = pd.qcut(
        out["precip_rank"],
        q=3,
        labels=["dry", "normal", "wet"],
    ).astype(str)
    out["precip_anomaly_mm"] = out["precip_gs_mean_mm"] - out["precip_gs_mean_mm"].mean()
    return out.drop(columns=["precip_rank"])


def summarize_samples(sample: pd.DataFrame, years: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    merged = sample.merge(
        years[["year", "hydro_class", "precip_anomaly_mm"]],
        on="year",
        how="left",
        validate="many_to_one",
    )
    if merged["hydro_class"].isna().any():
        raise ValueError("Some sample rows did not receive a hydro_class.")

    class_summary = (
        merged.groupby("hydro_class")
        .agg(
            n=("sample_id", "size"),
            years=("year", "nunique"),
            precip_gs_mean_mm=("precip_mm_growing_season", "mean"),
            npp_mean_kgC_m2_yr=("npp_kgC_m2_yr", "mean"),
            fbnpp_fixed_mean=("fbnpp_fixed", "mean"),
            fbnpp_dynamic_mean=("fbnpp_dynamic", "mean"),
            delta_fbnpp_mean=("delta_dynamic_minus_fixed_fbnpp", "mean"),
            delta_fbnpp_p05=("delta_dynamic_minus_fixed_fbnpp", lambda x: x.quantile(0.05)),
            delta_fbnpp_p95=("delta_dynamic_minus_fixed_fbnpp", lambda x: x.quantile(0.95)),
            bnpp_fixed_mean_kgC_m2_yr=("bnpp_fixed_kgC_m2_yr", "mean"),
            bnpp_dynamic_mean_kgC_m2_yr=("bnpp_dynamic_kgC_m2_yr", "mean"),
            delta_bnpp_mean_kgC_m2_yr=("delta_dynamic_minus_fixed_bnpp_kgC_m2_yr", "mean"),
            delta_bnpp_p05_kgC_m2_yr=("delta_dynamic_minus_fixed_bnpp_kgC_m2_yr", lambda x: x.quantile(0.05)),
            delta_bnpp_p95_kgC_m2_yr=("delta_dynamic_minus_fixed_bnpp_kgC_m2_yr", lambda x: x.quantile(0.95)),
        )
        .reset_index()
    )
    order = pd.CategoricalDtype(["dry", "normal", "wet"], ordered=True)
    class_summary["hydro_class"] = class_summary["hydro_class"].astype(order)
    class_summary = class_summary.sort_values("hydro_class").reset_index(drop=True)

    year_class_summary = (
        merged.groupby(["year", "hydro_class"])
        .agg(
            n=("sample_id", "size"),
            precip_gs_mean_mm=("precip_mm_growing_season", "mean"),
            npp_mean_kgC_m2_yr=("npp_kgC_m2_yr", "mean"),
            fbnpp_dynamic_mean=("fbnpp_dynamic", "mean"),
            delta_fbnpp_mean=("delta_dynamic_minus_fixed_fbnpp", "mean"),
            delta_bnpp_mean_kgC_m2_yr=("delta_dynamic_minus_fixed_bnpp_kgC_m2_yr", "mean"),
        )
        .reset_index()
        .sort_values(["year", "hydro_class"])
    )
    return class_summary, year_class_summary


def fmt_float(value: float, digits: int = 4) -> str:
    if pd.isna(value):
        return "NA"
    return f"{value:.{digits}f}"


def write_report(class_summary: pd.DataFrame, year_summary: pd.DataFrame) -> None:
    dry = class_summary.loc[class_summary["hydro_class"].astype(str) == "dry"].iloc[0]
    wet = class_summary.loc[class_summary["hydro_class"].astype(str) == "wet"].iloc[0]
    contrast = {
        "dynamic_fbnpp_dry_minus_wet": dry["fbnpp_dynamic_mean"] - wet["fbnpp_dynamic_mean"],
        "delta_bnpp_dry_minus_wet": dry["delta_bnpp_mean_kgC_m2_yr"] - wet["delta_bnpp_mean_kgC_m2_yr"],
        "npp_dry_minus_wet": dry["npp_mean_kgC_m2_yr"] - wet["npp_mean_kgC_m2_yr"],
    }

    table = [
        "| hydro class | years | samples | precip mm | NPP kgC m-2 yr-1 | dynamic fBNPP | delta fBNPP | delta BNPP kgC m-2 yr-1 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for _, row in class_summary.iterrows():
        table.append(
            "| "
            + " | ".join(
                [
                    str(row["hydro_class"]),
                    str(int(row["years"])),
                    str(int(row["n"])),
                    fmt_float(row["precip_gs_mean_mm"], 1),
                    fmt_float(row["npp_mean_kgC_m2_yr"], 4),
                    fmt_float(row["fbnpp_dynamic_mean"], 4),
                    fmt_float(row["delta_fbnpp_mean"], 4),
                    fmt_float(row["delta_bnpp_mean_kgC_m2_yr"], 5),
                ]
            )
            + " |"
        )

    dry_years = ", ".join(str(int(v)) for v in year_summary.loc[year_summary["hydro_class"] == "dry", "year"].unique())
    wet_years = ", ".join(str(int(v)) for v in year_summary.loc[year_summary["hydro_class"] == "wet", "year"].unique())

    lines = [
        "# Phase 4 fBNPP dry-wet diagnostics",
        "",
        "This diagnostic uses the Phase 4 NPP sample-level fixed-vs-dynamic fBNPP table. Years are split into dry, normal and wet terciles by sample-mean growing-season precipitation.",
        "",
        "## Hydro-Year Classes",
        "",
        f"- Dry years: {dry_years}",
        f"- Wet years: {wet_years}",
        "",
        "## Class Summary",
        "",
        *table,
        "",
        "## Dry-Wet Contrast",
        "",
        f"- Dynamic fBNPP dry minus wet: {contrast['dynamic_fbnpp_dry_minus_wet']:.4f}",
        f"- Dynamic-minus-fixed BNPP delta dry minus wet: {contrast['delta_bnpp_dry_minus_wet']:.5f} kgC m-2 yr-1",
        f"- NPP dry minus wet: {contrast['npp_dry_minus_wet']:.5f} kgC m-2 yr-1",
        "",
        "## Interpretation Boundary",
        "",
        "Under the current working-prior fBNPP parameters, drier years allocate a larger share of NPP belowground, while wetter years allocate less belowground than the fixed baseline. This changes the distribution of potential belowground carbon input, but it is not a NetC result: any climate-benefit claim still requires grazing-induced SOC loss and livestock CH4/N2O offsets.",
    ]
    report = "\n".join(lines) + "\n"
    (OUT_DIR / "phase4_fbnpp_dry_wet_diagnostics.md").write_text(report, encoding="utf-8")
    (CHECKS_DIR / "phase4_fbnpp_dry_wet_diagnostics.md").write_text(report, encoding="utf-8")


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    CHECKS_DIR.mkdir(parents=True, exist_ok=True)
    sample = pd.read_csv(IN_DIR / "phase4_fixed_vs_dynamic_fbnpp_sample_comparison.csv")
    year_summary = pd.read_csv(IN_DIR / "phase4_fixed_vs_dynamic_fbnpp_year_summary.csv")
    year_classes = classify_hydro_years(year_summary)
    class_summary, year_class_summary = summarize_samples(sample, year_classes)

    year_classes.to_csv(OUT_DIR / "phase4_fbnpp_hydro_year_classes.csv", index=False, encoding="utf-8-sig")
    class_summary.to_csv(OUT_DIR / "phase4_fbnpp_dry_wet_class_summary.csv", index=False, encoding="utf-8-sig")
    year_class_summary.to_csv(OUT_DIR / "phase4_fbnpp_dry_wet_year_summary.csv", index=False, encoding="utf-8-sig")
    write_report(class_summary, year_class_summary)
    print(OUT_DIR / "phase4_fbnpp_dry_wet_diagnostics.md")


if __name__ == "__main__":
    main()
