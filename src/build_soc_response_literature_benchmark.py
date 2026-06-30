from __future__ import annotations

import math
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import yaml


ROOT = Path(__file__).resolve().parents[1]
OUT_CHECKS = ROOT / "outputs" / "checks"
OUT_FIGS = ROOT / "outputs" / "figures"
OUT_CSV = OUT_CHECKS / "SOC_response_literature_benchmark.csv"
OUT_REPORT = OUT_CHECKS / "SOC_response_literature_benchmark_report.md"
OUT_FIG = OUT_FIGS / "SOC_response_literature_benchmark.png"

RESPONSE_CONFIG = ROOT / "config_grazing_response.yml"
CAP_SENSITIVITY = OUT_CHECKS / "h2_soc_response_cap_sensitivity.csv"


def pct_from_lrr(lrr: float) -> float:
    return 100.0 * (math.exp(lrr) - 1.0)


def base_literature_rows() -> list[dict[str, object]]:
    """Curated benchmark rows from primary or article-indexed sources."""
    return [
        {
            "study_id": "McSherry_Ritchie_2013_global_review",
            "citation": "McSherry, M.E. and Ritchie, M.E. (2013) Effects of grazing on grassland soil carbon: a global review. Global Change Biology.",
            "region": "Global temperate/subtropical studies",
            "grassland_type": "C3, C4 and mixed grasslands",
            "soil_depth": "4-200 cm; depth included as moderator",
            "grazing_intensity": "mixed light/moderate/heavy",
            "soc_change_percent_mid": "",
            "soc_change_percent_low": round(pct_from_lrr(-0.33), 2),
            "soc_change_percent_high": round(pct_from_lrr(0.38), 2),
            "effect_size_or_basis": "reported ln response-ratio effect-size range -0.33 to 0.38, converted here to percent change",
            "sample_size": "47 independent contrasts from 17 studies",
            "source_doi_or_url": "10.1111/gcb.12144",
            "benchmark_role": "global context range",
            "match_to_project": "Shows SOC response can be positive or negative; project H2 loss values sit inside the global negative-response envelope.",
            "notes": "Not a China-specific loss prior; use as heterogeneity guardrail.",
        },
        {
            "study_id": "Abdalla_2018_extensive_grasslands",
            "citation": "Abdalla, M. et al. (2018) Critical review of the impacts of grazing intensity on soil organic carbon storage and other soil quality indicators in extensively managed grasslands. Agriculture, Ecosystems and Environment.",
            "region": "Global extensively managed grasslands",
            "grassland_type": "Managed grasslands by climate zone",
            "soil_depth": "Normalized to 0-30 cm",
            "grazing_intensity": "climate-zone x grazing-intensity groups",
            "soc_change_percent_mid": "",
            "soc_change_percent_low": -19.0,
            "soc_change_percent_high": 16.1,
            "effect_size_or_basis": "reported climate-zone SOC-stock responses: MC -19%; MW +7.6%; DW low +5.8%; DC low-to-medium +16.1%",
            "sample_size": "review/meta-analysis; number varies by climate-intensity group",
            "source_doi_or_url": "10.1016/j.agee.2017.10.023",
            "benchmark_role": "0-30 cm management/climate boundary",
            "match_to_project": "Supports using 0-30 cm as the comparable policy/reporting layer and treating response as context-dependent.",
            "notes": "The negative edge is close to the project's heavy-grazing loss value; positive cases warn against universal loss claims.",
        },
        {
            "study_id": "Yang_2023_Tibetan_Plateau_all",
            "citation": "Yang, H. et al. (2023) Grazing disturbance significantly decreased soil organic carbon contents of alpine grasslands on the Tibetan Plateau. Frontiers in Environmental Science.",
            "region": "Tibetan Plateau",
            "grassland_type": "Alpine grasslands",
            "soil_depth": "not harmonized to project stock layer; SOC content meta-analysis",
            "grazing_intensity": "all grazing",
            "soc_change_percent_mid": -13.93,
            "soc_change_percent_low": "",
            "soc_change_percent_high": "",
            "effect_size_or_basis": "reported overall SOC-content reduction under grazing",
            "sample_size": "66 field-experiment groups",
            "source_doi_or_url": "10.3389/fenvs.2023.1113538",
            "benchmark_role": "regional alpine benchmark",
            "match_to_project": "Very close to the project's heavy-class topsoil loss and above the area-weighted project mean loss.",
            "notes": "Regional ecological analogue for Qinghai/high-cold grassland interpretation.",
        },
        {
            "study_id": "Yang_2023_Tibetan_Plateau_light",
            "citation": "Yang, H. et al. (2023), Frontiers in Environmental Science.",
            "region": "Tibetan Plateau",
            "grassland_type": "Alpine grasslands",
            "soil_depth": "SOC content meta-analysis",
            "grazing_intensity": "light",
            "soc_change_percent_mid": -12.19,
            "soc_change_percent_low": "",
            "soc_change_percent_high": "",
            "effect_size_or_basis": "reported light-grazing SOC reduction; not statistically significant in source",
            "sample_size": "66 field-experiment groups overall",
            "source_doi_or_url": "10.3389/fenvs.2023.1113538",
            "benchmark_role": "regional intensity benchmark",
            "match_to_project": "Slightly more negative than the project's Ren-derived light topsoil class.",
            "notes": "Use cautiously because source notes light-grazing effect was not significant.",
        },
        {
            "study_id": "Yang_2023_Tibetan_Plateau_moderate",
            "citation": "Yang, H. et al. (2023), Frontiers in Environmental Science.",
            "region": "Tibetan Plateau",
            "grassland_type": "Alpine grasslands",
            "soil_depth": "SOC content meta-analysis",
            "grazing_intensity": "moderate",
            "soc_change_percent_mid": -13.06,
            "soc_change_percent_low": "",
            "soc_change_percent_high": "",
            "effect_size_or_basis": "reported moderate-grazing SOC reduction",
            "sample_size": "66 field-experiment groups overall",
            "source_doi_or_url": "10.3389/fenvs.2023.1113538",
            "benchmark_role": "regional intensity benchmark",
            "match_to_project": "More negative than the project's Ren-derived moderate topsoil class.",
            "notes": "Signals that local alpine settings can be more negative than the current moderate-class bridge.",
        },
        {
            "study_id": "Yang_2023_Tibetan_Plateau_heavy",
            "citation": "Yang, H. et al. (2023), Frontiers in Environmental Science.",
            "region": "Tibetan Plateau",
            "grassland_type": "Alpine grasslands",
            "soil_depth": "SOC content meta-analysis",
            "grazing_intensity": "heavy",
            "soc_change_percent_mid": -15.63,
            "soc_change_percent_low": round(pct_from_lrr(-0.33), 2),
            "soc_change_percent_high": round(pct_from_lrr(-0.01), 2),
            "effect_size_or_basis": "reported heavy-grazing reduction plus heavy-grazing lnRR 95% CI -0.33 to -0.01, converted to percent change",
            "sample_size": "66 field-experiment groups overall",
            "source_doi_or_url": "10.3389/fenvs.2023.1113538",
            "benchmark_role": "regional intensity benchmark",
            "match_to_project": "Very close to the project's Ren-derived heavy topsoil class.",
            "notes": "Useful upper-bound check for Qinghai/high-cold grassland language.",
        },
        {
            "study_id": "Ren_2024_global_1m_stock_loss",
            "citation": "Ren, S. et al. (2024) Historical impacts of grazing on carbon stocks and climate mitigation opportunities. Nature Climate Change.",
            "region": "Global",
            "grassland_type": "Grazed ecosystems",
            "soil_depth": "1 m",
            "grazing_intensity": "historical grazing impact",
            "soc_change_percent_mid": "",
            "soc_change_percent_low": "",
            "soc_change_percent_high": "",
            "effect_size_or_basis": "reported 46 +/- 13 PgC loss at 1 m over 60 years",
            "sample_size": "1473 grazing observations in the global synthesis",
            "source_doi_or_url": "10.1038/s41558-024-01957-9",
            "benchmark_role": "global stock-loss evidence",
            "match_to_project": "Supports using Ren as the primary H2 response source, but it is not directly a 0-30 cm percentage benchmark.",
            "notes": "Kept in CSV for traceability; not plotted because no percent response is reported in this row.",
        },
        {
            "study_id": "Deng_2023_Chinese_grasslands_meta_theory",
            "citation": "Deng, L. et al. (2023) Carbon in Chinese grasslands: meta-analysis and theory of grazing effects. Carbon Research.",
            "region": "China",
            "grassland_type": "Desert, typical, meadow and alpine steppes",
            "soil_depth": "0-100 cm compiled soil layers",
            "grazing_intensity": "light/medium/heavy by grassland type",
            "soc_change_percent_mid": "",
            "soc_change_percent_low": "",
            "soc_change_percent_high": "",
            "effect_size_or_basis": "qualitative/meta-theory benchmark: light or medium grazing can maintain/increase stocks in some grassland types; heavy grazing decreases all C stocks",
            "sample_size": "306 studies across China",
            "source_doi_or_url": "10.1007/s44246-023-00051-7",
            "benchmark_role": "China-specific theory and direction check",
            "match_to_project": "Supports treating the H2 response as intensity- and grassland-type-dependent rather than a universal loss coefficient.",
            "notes": "Included because the TODO names Deng et al. 2023; no single SOC percent is plotted from the abstract-level synthesis.",
        },
    ]


def project_rows() -> list[dict[str, object]]:
    with RESPONSE_CONFIG.open("r", encoding="utf-8") as f:
        config = yaml.safe_load(f)

    response = config["effect_size_driven_percent_change_initial"]["topsoil_0_30cm"]
    rows: list[dict[str, object]] = []
    for grazing_class, values in response.items():
        rows.append(
            {
                "study_id": f"Project_H2_Ren_bridge_topsoil_{grazing_class}",
                "citation": "This project, derived from Ren et al. 2024 Figshare effect-size table",
                "region": "Northwest China project domain",
                "grassland_type": "1 km grassland mask",
                "soil_depth": "0-30 cm main path",
                "grazing_intensity": grazing_class,
                "soc_change_percent_mid": round(float(values["weighted_mean_percent_change"]), 2),
                "soc_change_percent_low": round(float(values["p05_percent_change"]), 2),
                "soc_change_percent_high": round(float(values["p95_percent_change"]), 2),
                "effect_size_or_basis": "weighted class mean from project-parsed Ren et al. effect-size table",
                "sample_size": int(values["n"]),
                "source_doi_or_url": "10.6084/m9.figshare.21972521.v2",
                "benchmark_role": "project parameter",
                "match_to_project": "Implemented H2 SOC response parameter.",
                "notes": "These values drive the 0-30 cm main path after mapping sheep-unit intensity to light/moderate/heavy classes.",
            }
        )

    if CAP_SENSITIVITY.exists():
        cap = pd.read_csv(CAP_SENSITIVITY)
        ren = cap.loc[cap["case"] == "ren_class_response"].iloc[0]
        rows.append(
            {
                "study_id": "Project_H2_area_weighted_applied_mean_2024",
                "citation": "This project, 2024 H2 topsoil calculation",
                "region": "Northwest China project domain",
                "grassland_type": "valid 1 km grassland pixels",
                "soil_depth": "0-30 cm main path",
                "grazing_intensity": "area-weighted applied mix",
                "soc_change_percent_mid": round(-float(ren["mean_applied_soc_loss_percent"]), 2),
                "soc_change_percent_low": "",
                "soc_change_percent_high": round(-float(ren["max_applied_soc_loss_percent"]), 2),
                "effect_size_or_basis": "area-weighted applied SOC loss across 2024 valid grassland pixels; sign shown as SOC change",
                "sample_size": f"{float(ren['valid_grass_area_km2']):.0f} km2 valid grassland",
                "source_doi_or_url": "outputs/checks/h2_soc_response_cap_sensitivity.csv",
                "benchmark_role": "project aggregate",
                "match_to_project": "Compares the actually applied 2024 H2 response with external literature ranges.",
                "notes": "Negative sign means lower SOC under grazing; magnitude is 10.62% mean and 14.89% max loss.",
            }
        )

    return rows


def build_table() -> pd.DataFrame:
    rows = base_literature_rows() + project_rows()
    df = pd.DataFrame(rows)
    numeric_cols = [
        "soc_change_percent_mid",
        "soc_change_percent_low",
        "soc_change_percent_high",
    ]
    for col in numeric_cols:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    return df


def plot_benchmark(df: pd.DataFrame) -> None:
    plot = df[df["soc_change_percent_mid"].notna() | df["soc_change_percent_low"].notna() | df["soc_change_percent_high"].notna()].copy()
    plot["label"] = plot["study_id"].str.replace("_", " ", regex=False)
    plot = plot.iloc[::-1].reset_index(drop=True)

    fig_h = max(6.0, 0.45 * len(plot) + 1.8)
    fig, ax = plt.subplots(figsize=(11.5, fig_h))

    y = range(len(plot))
    for idx, row in plot.iterrows():
        mid = row["soc_change_percent_mid"]
        lo = row["soc_change_percent_low"]
        hi = row["soc_change_percent_high"]
        role = str(row["benchmark_role"])
        color = "#2f6f73" if role.startswith("project") else "#b35b45"
        if pd.notna(lo) and pd.notna(hi):
            ax.plot([lo, hi], [idx, idx], color=color, linewidth=3, solid_capstyle="round", alpha=0.85)
        if pd.notna(mid):
            ax.scatter(mid, idx, s=56, color=color, edgecolor="white", linewidth=0.7, zorder=3)
        elif pd.notna(lo) and pd.notna(hi):
            ax.scatter((lo + hi) / 2.0, idx, s=28, color=color, alpha=0.7, zorder=3)

    ax.axvline(0, color="#444444", linewidth=0.9)
    ax.axvspan(-15, -5, color="#d9ead3", alpha=0.35, label="Project main-class loss band")
    ax.set_yticks(list(y))
    ax.set_yticklabels(plot["label"], fontsize=8)
    ax.set_xlabel("SOC change under grazing vs. control (%)")
    ax.set_title("SOC response literature benchmark for H2, 0-30 cm main-path framing")
    ax.text(
        0.01,
        -0.08,
        "Negative values indicate lower SOC under grazing. McSherry/Ritchie and Yang CI rows convert reported ln response ratios to percent change.",
        transform=ax.transAxes,
        fontsize=8,
        color="#555555",
        va="top",
    )
    ax.grid(axis="x", color="#d8d8d8", linewidth=0.7, alpha=0.7)
    ax.legend(loc="lower right", frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(OUT_FIG, dpi=220)
    plt.close(fig)


def write_report(df: pd.DataFrame) -> None:
    project = df[df["benchmark_role"].str.startswith("project", na=False)].copy()
    literature = df[~df["benchmark_role"].str.startswith("project", na=False)].copy()
    rows = [
        "# SOC response literature benchmark",
        "",
        "Scope: `3.1 文献区间验证`; negative percent values mean lower SOC under grazing relative to ungrazed/control conditions.",
        "",
        "## Outputs",
        "",
        f"- `{OUT_CSV.relative_to(ROOT)}`",
        f"- `{OUT_FIG.relative_to(ROOT)}`",
        "",
        "## Main comparison",
        "",
        "- Current H2 topsoil class bridge uses Ren-derived weighted SOC changes of light -9.50%, moderate -6.22%, and heavy -14.89%.",
        "- The 2024 project-wide area-weighted applied mean SOC change is -10.62%, with the strongest class loss at -14.89%.",
        "- This range is inside the broad McSherry & Ritchie global negative-response envelope, close to the Abdalla dry/managed negative edge (-19%), and close to the Tibetan Plateau alpine benchmark (-13.93% overall; -15.63% heavy).",
        "- The magnitude remains high when multiplied by large baseline SOC stocks and extensive valid grassland area, so the manuscript should report the result as a screening/accounting estimate with response-function sensitivity.",
        "",
        "## Rows included",
        "",
        f"- Literature/context rows: {len(literature)}",
        f"- Project parameter rows: {len(project)}",
        "",
        "## Source guardrails",
        "",
        "- McSherry & Ritchie (2013) is a global heterogeneity guardrail, not a China-specific response prior.",
        "- Abdalla et al. (2018) supports the 0-30 cm comparison layer and context-dependent sign.",
        "- Yang et al. (2023) is the closest high-cold regional benchmark among the included rows.",
        "- Deng et al. (2023) is retained as the China-specific grazing theory/direction check named in the TODO.",
        "- Ren et al. (2024) remains the implemented H2 source; the project uses parsed Figshare effect-size classes rather than claiming exact nonlinear grazing-intensity coefficients.",
    ]
    OUT_REPORT.write_text("\n".join(rows) + "\n", encoding="utf-8")


def main() -> None:
    OUT_CHECKS.mkdir(parents=True, exist_ok=True)
    OUT_FIGS.mkdir(parents=True, exist_ok=True)
    df = build_table()
    df.to_csv(OUT_CSV, index=False, encoding="utf-8-sig")
    plot_benchmark(df)
    write_report(df)
    print(f"Wrote {OUT_CSV}")
    print(f"Wrote {OUT_FIG}")
    print(f"Wrote {OUT_REPORT}")


if __name__ == "__main__":
    main()
