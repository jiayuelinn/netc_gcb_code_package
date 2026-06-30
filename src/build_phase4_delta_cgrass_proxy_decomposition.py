from __future__ import annotations

from itertools import permutations
from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
ASCII_ROOT = Path(os.environ.get("NETC_ASCII_ROOT", ROOT))
READ_ROOT = ASCII_ROOT if ASCII_ROOT.exists() else ROOT
OUT_DIR = ROOT / "outputs" / "phase4_grass_carbon"
CHECKS_DIR = ROOT / "outputs" / "checks"

import os
ALLOC_YEAR = READ_ROOT / "outputs" / "phase4_grass_carbon" / "phase4_grass_carbon_allocation_year_summary.csv"
AREA_YEAR = (
    READ_ROOT
    / "data_interim"
    / "landcover"
    / "mcd12q1_grassland_1km_epsg6933"
    / "mcd12q1_grassland_area_by_year.csv"
)
BASELINE_YEARS = [2001, 2002, 2003]
AREA_RULE = "main_lc_type1_grass"
ABOVEGROUND_RT_YEAR = 1.0
BELOWGROUND_RT_YEAR = 2.0


def total_c_t(area_km2: float, npp_kgc_m2_yr: float, fbnpp: float) -> float:
    residence = (1.0 - fbnpp) * ABOVEGROUND_RT_YEAR + fbnpp * BELOWGROUND_RT_YEAR
    # kgC m-2 * km2 = 1000 tC
    return area_km2 * npp_kgc_m2_yr * residence * 1000.0


def shapley_decompose(base: dict[str, float], target: dict[str, float]) -> dict[str, float]:
    factors = ["area_km2", "npp_kgC_m2_yr", "fbnpp_dynamic"]
    contrib = {factor: 0.0 for factor in factors}
    for order in permutations(factors):
        current = base.copy()
        prev_total = total_c_t(current["area_km2"], current["npp_kgC_m2_yr"], current["fbnpp_dynamic"])
        for factor in order:
            current[factor] = target[factor]
            next_total = total_c_t(current["area_km2"], current["npp_kgC_m2_yr"], current["fbnpp_dynamic"])
            contrib[factor] += next_total - prev_total
            prev_total = next_total
    scale = 1.0 / 6.0
    return {
        "area_contribution_tC": contrib["area_km2"] * scale,
        "productivity_contribution_tC": contrib["npp_kgC_m2_yr"] * scale,
        "allocation_contribution_tC": contrib["fbnpp_dynamic"] * scale,
    }


def load_inputs() -> pd.DataFrame:
    alloc = pd.read_csv(ALLOC_YEAR)
    area = pd.read_csv(AREA_YEAR)
    area = area[area["rule"] == AREA_RULE][["year", "fraction_area_km2", "binary_area_km2"]].copy()
    merged = alloc.merge(area, on="year", how="left", validate="one_to_one")
    if merged["fraction_area_km2"].isna().any():
        missing = merged.loc[merged["fraction_area_km2"].isna(), "year"].tolist()
        raise ValueError(f"Missing grassland area years: {missing}")
    return merged


def build_decomposition(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    base_df = df[df["year"].isin(BASELINE_YEARS)]
    base = {
        "area_km2": float(base_df["fraction_area_km2"].mean()),
        "npp_kgC_m2_yr": float(base_df["npp_mean_kgC_m2_yr"].mean()),
        "fbnpp_dynamic": float(base_df["fbnpp_dynamic_mean"].mean()),
    }
    base_total = total_c_t(base["area_km2"], base["npp_kgC_m2_yr"], base["fbnpp_dynamic"])

    rows = []
    for _, row in df.sort_values("year").iterrows():
        target = {
            "area_km2": float(row["fraction_area_km2"]),
            "npp_kgC_m2_yr": float(row["npp_mean_kgC_m2_yr"]),
            "fbnpp_dynamic": float(row["fbnpp_dynamic_mean"]),
        }
        target_total = total_c_t(target["area_km2"], target["npp_kgC_m2_yr"], target["fbnpp_dynamic"])
        parts = shapley_decompose(base, target)
        rows.append(
            {
                "year": int(row["year"]),
                "baseline_years": "-".join(str(y) for y in BASELINE_YEARS),
                "area_km2": target["area_km2"],
                "npp_mean_kgC_m2_yr": target["npp_kgC_m2_yr"],
                "fbnpp_dynamic_mean": target["fbnpp_dynamic"],
                "vegetation_c_dynamic_proxy_total_tC": target_total,
                "delta_cgrass_dynamic_proxy_total_tC": target_total - base_total,
                **parts,
            }
        )
    out = pd.DataFrame(rows)
    out["decomposition_residual_tC"] = out["delta_cgrass_dynamic_proxy_total_tC"] - (
        out["area_contribution_tC"]
        + out["productivity_contribution_tC"]
        + out["allocation_contribution_tC"]
    )

    final = out.loc[out["year"].idxmax()]
    summary = pd.DataFrame(
        [
            {
                "baseline_area_km2": base["area_km2"],
                "baseline_npp_kgC_m2_yr": base["npp_kgC_m2_yr"],
                "baseline_fbnpp_dynamic": base["fbnpp_dynamic"],
                "baseline_total_tC": base_total,
                "final_year": int(final["year"]),
                "final_delta_total_tC": final["delta_cgrass_dynamic_proxy_total_tC"],
                "final_area_contribution_tC": final["area_contribution_tC"],
                "final_productivity_contribution_tC": final["productivity_contribution_tC"],
                "final_allocation_contribution_tC": final["allocation_contribution_tC"],
                "final_decomposition_residual_tC": final["decomposition_residual_tC"],
            }
        ]
    )
    return out, summary


def write_report(decomp: pd.DataFrame, summary: pd.DataFrame) -> None:
    s = summary.iloc[0]
    lines = [
        "# Phase 4.5 Delta Cgrass proxy decomposition",
        "",
        "This decomposes the sample-level dynamic-fBNPP Delta Cgrass proxy into grassland area, productivity and allocation terms using Shapley averaging. It is still an H1-side proxy, not a NetC result.",
        "",
        "## Baseline And Final Year",
        "",
        f"- Baseline years: {', '.join(str(y) for y in BASELINE_YEARS)}",
        f"- Final year: {int(s['final_year'])}",
        f"- Baseline total vegetation C proxy: {s['baseline_total_tC'] / 1e6:.3f} MtC",
        f"- Final Delta Cgrass proxy: {s['final_delta_total_tC'] / 1e6:.3f} MtC",
        "",
        "## Final-Year Contributions",
        "",
        f"- Area contribution: {s['final_area_contribution_tC'] / 1e6:.3f} MtC",
        f"- Productivity contribution: {s['final_productivity_contribution_tC'] / 1e6:.3f} MtC",
        f"- Allocation contribution: {s['final_allocation_contribution_tC'] / 1e6:.3f} MtC",
        f"- Decomposition residual: {s['final_decomposition_residual_tC']:.6f} tC",
        "",
        "## Outputs",
        "",
        "- `outputs/phase4_grass_carbon/phase4_delta_cgrass_proxy_decomposition_year_summary.csv`",
        "- `outputs/phase4_grass_carbon/phase4_delta_cgrass_proxy_decomposition_final_summary.csv`",
        "",
        "## Guardrail",
        "",
        "Positive Delta Cgrass proxy means the H1 carbon-gain side strengthened relative to baseline. It says nothing yet about whether grazing SOC loss and livestock CH4/N2O emissions offset that gain.",
    ]
    report = "\n".join(lines) + "\n"
    (OUT_DIR / "phase4_delta_cgrass_proxy_decomposition_readme.md").write_text(report, encoding="utf-8")
    (CHECKS_DIR / "phase4_delta_cgrass_proxy_decomposition_readme.md").write_text(report, encoding="utf-8")


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    CHECKS_DIR.mkdir(parents=True, exist_ok=True)
    data = load_inputs()
    decomp, summary = build_decomposition(data)
    decomp.to_csv(
        OUT_DIR / "phase4_delta_cgrass_proxy_decomposition_year_summary.csv",
        index=False,
        encoding="utf-8-sig",
    )
    summary.to_csv(
        OUT_DIR / "phase4_delta_cgrass_proxy_decomposition_final_summary.csv",
        index=False,
        encoding="utf-8-sig",
    )
    write_report(decomp, summary)
    print(OUT_DIR / "phase4_delta_cgrass_proxy_decomposition_readme.md")


if __name__ == "__main__":
    main()
