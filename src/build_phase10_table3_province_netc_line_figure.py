from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

from plot_style_ncc import (
    GRID_GRAY,
    SSP_COLORS,
    TEXT_DARK,
    add_legend,
    add_panel_label,
    apply_ncc_style,
    ncc_figure_size,
    save_png_pdf,
    shaded_interval,
    style_axis,
)


ROOT = Path(__file__).resolve().parents[1]
TABLE3_CSV = ROOT / "outputs" / "tables" / "table3_regional_netc_historical_future_results.csv"
FUTURE_GCM = ROOT / "outputs" / "checks" / "phase8_future_regional_netc_gcm_summary.csv"
FIG_DIR = ROOT / "outputs" / "figures"
CHECK_DIR = ROOT / "outputs" / "checks"
FIG_PNG = FIG_DIR / "figure6_future_province_netc_trajectories_draft.png"
FIG_PDF = FIG_DIR / "figure6_future_province_netc_trajectories_draft.pdf"
OUT_CSV = CHECK_DIR / "phase10_figure6_future_province_netc_trajectories_plot_data.csv"
REPORT = CHECK_DIR / "phase10_figure6_future_province_netc_trajectories_report.md"

SOIL_DEPTH = "topsoil_0_30cm"
PROVINCE_ORDER = ["Inner Mongolia west", "Xinjiang", "Gansu", "Qinghai"]
SSP_ORDER = ["ssp126", "ssp245", "ssp370", "ssp585"]
SSP_LABELS = {"ssp126": "SSP126", "ssp245": "SSP245", "ssp370": "SSP370", "ssp585": "SSP585"}
PANEL_LABELS = ["a", "b", "c", "d"]
YEAR_TICKS = [2024, 2030, 2040, 2050, 2060, 2070, 2080, 2090, 2100]
def load_inputs() -> pd.DataFrame:
    hist = pd.read_csv(TABLE3_CSV)
    hist = hist[
        (hist["period"] == "historical")
        & (hist["region_type"] == "province")
        & (hist["soil_depth"] == SOIL_DEPTH)
    ].copy()
    hist["scenario"] = "historical"
    hist["status"] = "historical_2024_spatial_mc"

    future = pd.read_csv(FUTURE_GCM)
    future = future[
        (future["region_type"] == "province")
        & (future["soil_depth"] == SOIL_DEPTH)
    ].copy()
    future["period"] = "future_cross_gcm"
    future["scenario"] = future["target_ssp"]
    future["area_weighted_deficit_probability"] = future["deficit_probability_cross_gcm"]
    future["status"] = "annual_province_values_computed_from_gcm_member_climate_rf_npp_model_cross_gcm_interval"

    cols = [
        "period",
        "scenario",
        "year",
        "region_type",
        "region_code",
        "region_name",
        "soil_depth",
        "valid_area_km2",
        "netc_balance_q05_MtCO2e",
        "netc_balance_q50_MtCO2e",
        "netc_balance_q95_MtCO2e",
        "area_weighted_deficit_probability",
        "status",
    ]
    df = pd.concat([hist[cols], future[cols]], ignore_index=True, sort=False)
    df["year"] = df["year"].astype(int)
    df["region_name"] = pd.Categorical(df["region_name"], categories=PROVINCE_ORDER, ordered=True)
    return df.sort_values(["region_name", "period", "scenario", "year"])


def plot_province(ax, province_df: pd.DataFrame, province_name: str) -> None:
    hist = province_df[province_df["period"] == "historical"].sort_values("year")
    future = province_df[province_df["period"] == "future_cross_gcm"].copy()

    ax.axhline(0, color=TEXT_DARK, linewidth=0.8, linestyle=(0, (4, 4)))

    if not hist.empty:
        row = hist.iloc[-1]
        q05 = float(row["netc_balance_q05_MtCO2e"])
        q50 = float(row["netc_balance_q50_MtCO2e"])
        q95 = float(row["netc_balance_q95_MtCO2e"])
        ax.errorbar(
            [2024],
            [q50],
            yerr=[[q50 - q05], [q95 - q50]],
            fmt="o",
            color=TEXT_DARK,
            ecolor="#777777",
            elinewidth=1.0,
            capsize=3,
            markersize=3.5,
            label="Historical 2024",
            zorder=5,
        )

    for ssp in SSP_ORDER:
        s = future[future["scenario"] == ssp].sort_values("year")
        if s.empty:
            continue
        years = s["year"].to_numpy(dtype=int)
        q05 = s["netc_balance_q05_MtCO2e"].to_numpy(dtype=float)
        q50 = s["netc_balance_q50_MtCO2e"].to_numpy(dtype=float)
        q95 = s["netc_balance_q95_MtCO2e"].to_numpy(dtype=float)
        shaded_interval(ax, years, q05, q95, SSP_COLORS[ssp], alpha=0.18)
        ax.plot(
            years,
            q50,
            color=SSP_COLORS[ssp],
            linewidth=1.8,
            marker=None,
            label=SSP_LABELS[ssp],
        )

    ax.set_title(province_name, fontsize=9, loc="right")
    ax.set_xticks(YEAR_TICKS)
    ax.set_xticklabels([str(y) for y in YEAR_TICKS], rotation=35, ha="right")
    ax.set_xlim(2023, 2102)
    ax.set_ylabel("NetC balance (MtCO2e yr-1)")
    style_axis(ax, ygrid=True)
    ax.grid(True, axis="y", color=GRID_GRAY, linestyle="--", linewidth=0.6)


def build_figure(df: pd.DataFrame) -> None:
    apply_ncc_style()
    fig, axes = plt.subplots(2, 2, figsize=ncc_figure_size(148), sharex=True, sharey=True)
    fig.subplots_adjust(left=0.08, right=0.98, bottom=0.08, top=0.84, wspace=0.22, hspace=0.32)
    axes = axes.ravel()

    for idx, province in enumerate(PROVINCE_ORDER):
        ax = axes[idx]
        plot_province(ax, df[df["region_name"].astype(str) == province], province)
        add_panel_label(ax, PANEL_LABELS[idx])

    handles, labels = axes[0].get_legend_handles_labels()
    seen = set()
    uniq_handles = []
    uniq_labels = []
    for handle, label in zip(handles, labels):
        if label not in seen:
            uniq_handles.append(handle)
            uniq_labels.append(label)
            seen.add(label)
    fig.legend(
        uniq_handles,
        uniq_labels,
        loc="upper center",
        ncol=5,
        frameon=True,
        bbox_to_anchor=(0.5, 0.91),
        fontsize=7.2,
    )
    fig.suptitle("Figure 6 | Annual province NetC trajectories with P05-P95 intervals, 0-30 cm", fontsize=11, y=0.98)
    save_png_pdf(fig, FIG_PNG, FIG_PDF)
    plt.close(fig)


def write_outputs(df: pd.DataFrame) -> None:
    CHECK_DIR.mkdir(parents=True, exist_ok=True)
    plot_cols = [
        "period",
        "scenario",
        "year",
        "region_code",
        "region_name",
        "soil_depth",
        "valid_area_km2",
        "netc_balance_q05_MtCO2e",
        "netc_balance_q50_MtCO2e",
        "netc_balance_q95_MtCO2e",
        "area_weighted_deficit_probability",
        "status",
    ]
    df[plot_cols].to_csv(OUT_CSV, index=False)
    lines = [
        "# Phase 10 Figure 6 Province NetC Trajectories",
        "",
        "Purpose: place province-level annual NetC trajectories after Figure 5 as the disaggregated companion figure, using NCC-style formatting and Figure 5 SSP colors.",
        "",
        f"Soil depth: `{SOIL_DEPTH}`.",
        "Intervals: P05-P95 uncertainty intervals; historical 2024 is shown as a black point with error bar, and future SSP rows are shown for every year from 2030 to 2100 as P50 lines with P05-P95 shaded bands.",
        "",
        "Boundary: future province values are computed for every year and every available GCM member from the delta-corrected GCM climate table and the trained future-compatible NPP random-forest model. P05-P95 bands are cross-GCM climate intervals; no annual province spatial raster is written.",
        "",
        "Outputs:",
        f"- `{FIG_PNG.relative_to(ROOT)}`",
        f"- `{FIG_PDF.relative_to(ROOT)}`",
        f"- `{OUT_CSV.relative_to(ROOT)}`",
    ]
    REPORT.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    df = load_inputs()
    build_figure(df)
    write_outputs(df)
    print(f"Wrote {FIG_PNG}")
    print(f"Wrote {FIG_PDF}")
    print(f"Wrote {OUT_CSV}")
    print(f"Wrote {REPORT}")


if __name__ == "__main__":
    main()
