from __future__ import annotations

from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
ASCII_ROOT = Path(os.environ.get("NETC_ASCII_ROOT", ROOT))
READ_ROOT = ASCII_ROOT if ASCII_ROOT.exists() else ROOT
IN_DIR = READ_ROOT / "outputs" / "phase4_fbnpp"
OUT_DIR = ROOT / "outputs" / "phase4_grass_carbon"
CHECKS_DIR = ROOT / "outputs" / "checks"


import os
def build_allocation_table() -> pd.DataFrame:
    src = pd.read_csv(IN_DIR / "phase4_fixed_vs_dynamic_fbnpp_sample_comparison.csv")
    cols = [
        "sample_id",
        "year",
        "npp_kgC_m2_yr",
        "precip_mm_growing_season",
        "grass_fraction",
        "ndvi_growing_mean",
        "evi_growing_mean",
        "fbnpp_fixed",
        "fbnpp_dynamic",
        "anpp_fixed_kgC_m2_yr",
        "anpp_dynamic_kgC_m2_yr",
        "bnpp_fixed_kgC_m2_yr",
        "bnpp_dynamic_kgC_m2_yr",
        "delta_dynamic_minus_fixed_fbnpp",
        "delta_dynamic_minus_fixed_bnpp_kgC_m2_yr",
    ]
    out = src[cols].copy()
    out["delta_dynamic_minus_fixed_anpp_kgC_m2_yr"] = (
        out["anpp_dynamic_kgC_m2_yr"] - out["anpp_fixed_kgC_m2_yr"]
    )
    out["allocation_source"] = "MOD17_NPP_partitioned_by_fixed_and_dynamic_fBNPP"
    return out


def summarize(allocation: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    yearly = (
        allocation.groupby("year")
        .agg(
            n=("sample_id", "size"),
            npp_mean_kgC_m2_yr=("npp_kgC_m2_yr", "mean"),
            anpp_fixed_mean_kgC_m2_yr=("anpp_fixed_kgC_m2_yr", "mean"),
            anpp_dynamic_mean_kgC_m2_yr=("anpp_dynamic_kgC_m2_yr", "mean"),
            bnpp_fixed_mean_kgC_m2_yr=("bnpp_fixed_kgC_m2_yr", "mean"),
            bnpp_dynamic_mean_kgC_m2_yr=("bnpp_dynamic_kgC_m2_yr", "mean"),
            delta_anpp_dynamic_minus_fixed_mean_kgC_m2_yr=(
                "delta_dynamic_minus_fixed_anpp_kgC_m2_yr",
                "mean",
            ),
            delta_bnpp_dynamic_minus_fixed_mean_kgC_m2_yr=(
                "delta_dynamic_minus_fixed_bnpp_kgC_m2_yr",
                "mean",
            ),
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
                "npp_mean_kgC_m2_yr",
                "anpp_fixed_mean_kgC_m2_yr",
                "anpp_dynamic_mean_kgC_m2_yr",
                "bnpp_fixed_mean_kgC_m2_yr",
                "bnpp_dynamic_mean_kgC_m2_yr",
                "delta_anpp_dynamic_minus_fixed_mean_kgC_m2_yr",
                "delta_bnpp_dynamic_minus_fixed_mean_kgC_m2_yr",
            ],
            "value": [
                len(allocation),
                allocation["year"].nunique(),
                allocation["npp_kgC_m2_yr"].mean(),
                allocation["anpp_fixed_kgC_m2_yr"].mean(),
                allocation["anpp_dynamic_kgC_m2_yr"].mean(),
                allocation["bnpp_fixed_kgC_m2_yr"].mean(),
                allocation["bnpp_dynamic_kgC_m2_yr"].mean(),
                allocation["delta_dynamic_minus_fixed_anpp_kgC_m2_yr"].mean(),
                allocation["delta_dynamic_minus_fixed_bnpp_kgC_m2_yr"].mean(),
            ],
        }
    )
    return yearly, overall


def write_report(yearly: pd.DataFrame, overall: pd.DataFrame) -> None:
    values = dict(zip(overall["metric"], overall["value"]))
    lines = [
        "# Phase 4.5 grass carbon allocation sample table",
        "",
        "This is the first Phase 4.5 bridge from productivity to aboveground and belowground carbon inputs. It uses MOD17 NPP, not GPP, because the downloaded MOD17A3HGF product provides annual NPP only.",
        "",
        "## Formula",
        "",
        "- ANPP = NPP * (1 - fBNPP)",
        "- BNPP = NPP * fBNPP",
        "- Both fixed fBNPP and the current precipitation-sensitive dynamic fBNPP working prior are kept.",
        "",
        "## Overall Sample Means",
        "",
        f"- Samples: {int(values['samples']):,}",
        f"- Years: {int(values['years'])}",
        f"- NPP mean: {values['npp_mean_kgC_m2_yr']:.5f} kgC m-2 yr-1",
        f"- ANPP fixed mean: {values['anpp_fixed_mean_kgC_m2_yr']:.5f} kgC m-2 yr-1",
        f"- ANPP dynamic mean: {values['anpp_dynamic_mean_kgC_m2_yr']:.5f} kgC m-2 yr-1",
        f"- BNPP fixed mean: {values['bnpp_fixed_mean_kgC_m2_yr']:.5f} kgC m-2 yr-1",
        f"- BNPP dynamic mean: {values['bnpp_dynamic_mean_kgC_m2_yr']:.5f} kgC m-2 yr-1",
        "",
        "## Outputs",
        "",
        "- `outputs/phase4_grass_carbon/phase4_grass_carbon_allocation_sample.csv`",
        "- `outputs/phase4_grass_carbon/phase4_grass_carbon_allocation_year_summary.csv`",
        "- `outputs/phase4_grass_carbon/phase4_grass_carbon_allocation_overall_summary.csv`",
        "",
        "## Guardrail",
        "",
        "This table is an H1 carbon-allocation bridge only. It does not estimate vegetation carbon stock turnover, SOC loss or livestock CH4/N2O emissions, so it must not be interpreted as net climate benefit.",
    ]
    report = "\n".join(lines) + "\n"
    (OUT_DIR / "phase4_grass_carbon_allocation_readme.md").write_text(report, encoding="utf-8")
    (CHECKS_DIR / "phase4_grass_carbon_allocation_readme.md").write_text(report, encoding="utf-8")


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    CHECKS_DIR.mkdir(parents=True, exist_ok=True)
    allocation = build_allocation_table()
    yearly, overall = summarize(allocation)
    allocation.to_csv(OUT_DIR / "phase4_grass_carbon_allocation_sample.csv", index=False, encoding="utf-8-sig")
    yearly.to_csv(OUT_DIR / "phase4_grass_carbon_allocation_year_summary.csv", index=False, encoding="utf-8-sig")
    overall.to_csv(OUT_DIR / "phase4_grass_carbon_allocation_overall_summary.csv", index=False, encoding="utf-8-sig")
    write_report(yearly, overall)
    print(OUT_DIR / "phase4_grass_carbon_allocation_readme.md")


if __name__ == "__main__":
    main()
