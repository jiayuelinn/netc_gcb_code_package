from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from plot_style_ncc import (
    BLUE,
    GREEN,
    ORANGE,
    PURPLE,
    RED,
    SSP_COLORS,
    TEXT_DARK,
    add_panel_label,
    apply_ncc_style,
    ncc_figure_size,
    save_png_pdf,
    style_axis,
)


ROOT = Path(__file__).resolve().parents[1]
HIST_TOTAL_MC = ROOT / "outputs" / "uncertainty" / "total_netc_monte_carlo" / "phase9_historical_total_netc_mc_summary.csv"
FUT_TOTAL_MC = ROOT / "outputs" / "uncertainty" / "total_netc_monte_carlo" / "phase9_future_total_netc_mc_summary.csv"
HIST_SPATIAL_MC = ROOT / "outputs" / "checks" / "phase9_historical_spatial_mc_summary_2001_2024.csv"
FUT_SPATIAL_MC = ROOT / "outputs" / "checks" / "phase9_future_spatial_mc_summary_2030_2100.csv"
OAT_HIST = ROOT / "outputs" / "uncertainty" / "sensitivity_tables" / "phase9_oat_sensitivity_historical_2001_2024.csv"
OAT_FUT = ROOT / "outputs" / "uncertainty" / "sensitivity_tables" / "phase9_oat_sensitivity_future_2030_2100.csv"
MORRIS = ROOT / "outputs" / "checks" / "phase9_morris_sensitivity_summary.csv"
RF_HIST_IMPORT = ROOT / "outputs" / "phase4_npp_model" / "phase4_npp_rf_feature_importance_by_fold.csv"
RF_FUT_IMPORT = ROOT / "outputs" / "phase8_future_npp_model" / "phase8_future_compatible_npp_rf_feature_importance.csv"

FIG_DIR = ROOT / "outputs" / "figures"
CHECK_DIR = ROOT / "outputs" / "checks"
FIG_PNG = FIG_DIR / "figure7_uncertainty_sensitivity_draft.png"
FIG_PDF = FIG_DIR / "figure7_uncertainty_sensitivity_draft.pdf"
OUT_CSV = CHECK_DIR / "phase10_figure7_uncertainty_sensitivity_summary.csv"
REPORT = CHECK_DIR / "phase10_figure7_uncertainty_sensitivity_report.md"

SSP_ORDER = ["ssp126", "ssp245", "ssp370", "ssp585"]
SSP_LABELS = {"ssp126": "SSP126", "ssp245": "SSP245", "ssp370": "SSP370", "ssp585": "SSP585"}
DEPTH_LABELS = {"topsoil_0_30cm": "0-30 cm", "one_meter_0_100cm": "0-100 cm"}


def load_inputs():
    hist_total = pd.read_csv(HIST_TOTAL_MC)
    fut_total = pd.read_csv(FUT_TOTAL_MC)
    hist_spatial = pd.read_csv(HIST_SPATIAL_MC)
    fut_spatial = pd.read_csv(FUT_SPATIAL_MC)
    oat_hist = pd.read_csv(OAT_HIST)
    oat_fut = pd.read_csv(OAT_FUT)
    morris = pd.read_csv(MORRIS)
    rf_hist = pd.read_csv(RF_HIST_IMPORT)
    rf_fut = pd.read_csv(RF_FUT_IMPORT)
    return hist_total, fut_total, hist_spatial, fut_spatial, oat_hist, oat_fut, morris, rf_hist, rf_fut


def build_interval_table(hist_total: pd.DataFrame, fut_total: pd.DataFrame) -> pd.DataFrame:
    hist = hist_total[hist_total["year"] == 2024].copy()
    hist["case"] = "Hist 2024 " + hist["soil_depth"].map(DEPTH_LABELS)
    fut = fut_total[fut_total["year"] == 2100].copy()
    fut["case"] = fut["target_ssp"].map(SSP_LABELS) + " 2100 " + fut["soil_depth"].map(DEPTH_LABELS)
    cols = ["case", "period", "target_ssp", "year", "soil_depth", "netc_balance_q05_MtCO2e", "netc_balance_q50_MtCO2e", "netc_balance_q95_MtCO2e", "deficit_probability"]
    return pd.concat([hist[cols], fut[cols]], ignore_index=True)


def build_probability_table(hist_spatial: pd.DataFrame, fut_spatial: pd.DataFrame) -> pd.DataFrame:
    hist = hist_spatial[hist_spatial["year"].isin([2001, 2010, 2024])].copy()
    hist["target_ssp"] = "historical"
    hist["case"] = "Hist " + hist["year"].astype(str) + " " + hist["soil_depth"].map(DEPTH_LABELS)
    fut = fut_spatial[fut_spatial["year"].isin([2030, 2100])].copy()
    fut["case"] = fut["target_ssp"].map(SSP_LABELS) + " " + fut["year"].astype(str) + " " + fut["soil_depth"].map(DEPTH_LABELS)
    cols = ["case", "year", "soil_depth", "target_ssp", "area_weighted_deficit_probability"]
    return pd.concat([hist[cols], fut[cols]], ignore_index=True, sort=False)


def aggregate_oat(oat_hist: pd.DataFrame, oat_fut: pd.DataFrame) -> pd.DataFrame:
    combined = pd.concat([oat_hist, oat_fut], ignore_index=True)
    top = combined[combined["soil_depth"] == "topsoil_0_30cm"].copy()
    agg = (
        top.groupby(["period", "factor"], as_index=False)
        .agg(mean_abs_max_effect_MtCO2e=("abs_max_effect_MtCO2e", "mean"), sign_flip_count=("sign_flip_under_oat", "sum"))
        .sort_values(["period", "mean_abs_max_effect_MtCO2e"], ascending=[True, False])
    )
    return agg


def pretty_factor(name: str) -> str:
    mapping = {
        "H1_positive_sink_NPP_fBNPP": "H1 NPP/fBNPP",
        "H1_positive_sink_future_NPP_fBNPP_CMIP": "H1 future NPP/fBNPP/CMIP",
        "H2_grazing_SOC_loss": "H2 grazing/SOC",
        "H2_grazing_response_SOC": "H2 grazing response/SOC",
        "H3_livestock_emission_factor_GWP": "H3 EF/GWP",
        "future_grazing_activity": "Future grazing activity",
        "future_livestock_emissions_activity": "Future livestock activity",
    }
    return mapping.get(name, name)


def build_figure(intervals: pd.DataFrame, probs: pd.DataFrame, morris: pd.DataFrame, oat: pd.DataFrame, rf_hist: pd.DataFrame, rf_fut: pd.DataFrame) -> None:
    apply_ncc_style()
    fig, axs = plt.subplots(2, 3, figsize=ncc_figure_size(185), constrained_layout=True)
    colors = {"historical": BLUE, "future": RED}

    ax = axs[0, 0]
    plot_df = intervals.copy()
    y = np.arange(len(plot_df))
    for i, row in plot_df.iterrows():
        color = colors["historical"] if row["period"] == "historical" else colors["future"]
        ax.plot([row["netc_balance_q05_MtCO2e"], row["netc_balance_q95_MtCO2e"]], [i, i], color=color, linewidth=2.0, alpha=0.85)
        ax.scatter(row["netc_balance_q50_MtCO2e"], i, color=color, s=18, zorder=3)
    ax.axvline(0, color=TEXT_DARK, linewidth=0.8, linestyle=(0, (4, 4)))
    ax.set_yticks(y)
    ax.set_yticklabels(plot_df["case"], fontsize=7.0)
    ax.invert_yaxis()
    ax.set_xlabel("NetC q05-q95, q50 dot (MtCO2e yr-1)")
    style_axis(ax, xgrid=True)
    add_panel_label(ax, "a")
    ax.set_title("MC endpoint intervals", fontsize=9)

    ax = axs[0, 1]
    prob_plot = probs.copy().sort_values(["year", "target_ssp", "soil_depth"], na_position="first")
    y = np.arange(len(prob_plot))
    bar_colors = [BLUE if pd.isna(r.target_ssp) or r.target_ssp == "historical" else RED for r in prob_plot.itertuples()]
    ax.barh(y, prob_plot["area_weighted_deficit_probability"], color=bar_colors, alpha=0.85, height=0.6)
    ax.set_yticks(y)
    ax.set_yticklabels(prob_plot["case"], fontsize=7.0)
    ax.invert_yaxis()
    ax.set_xlim(0.94, 1.001)
    ax.set_xlabel("Area-weighted deficit probability")
    style_axis(ax, xgrid=True)
    add_panel_label(ax, "b")
    ax.set_title("Spatial MC deficit probability", fontsize=9)

    ax = axs[0, 2]
    hist_plot = rf_hist.copy()
    top_hist = (
        hist_plot.groupby("feature", as_index=False)
        .agg(importance_mean=("importance", "mean"))
        .sort_values("importance_mean", ascending=False)
        .head(8)
    )
    top_features = top_hist["feature"].tolist()
    strip = hist_plot[hist_plot["feature"].isin(top_features)].copy()
    strip["feature"] = pd.Categorical(strip["feature"], categories=top_features[::-1], ordered=True)
    y_map = {f: i for i, f in enumerate(top_features[::-1])}
    rng = np.random.default_rng(42)
    y_vals = np.array([y_map[f] for f in strip["feature"].astype(str)]) + rng.normal(0, 0.06, len(strip))
    ax.scatter(strip["importance"], y_vals, s=18, color=BLUE, alpha=0.7)
    ax.set_yticks(np.arange(len(top_features)))
    ax.set_yticklabels([f.replace("_", " ") for f in top_features[::-1]], fontsize=7.0)
    ax.set_xlabel("Importance by fold")
    style_axis(ax, xgrid=True)
    add_panel_label(ax, "c")
    ax.set_title("Historical RF importance strip", fontsize=9)

    ax = axs[1, 0]
    morris_plot = morris.copy()
    morris_plot["label"] = morris_plot["period"].str.title() + ": " + morris_plot["factor"].map(pretty_factor)
    morris_plot = morris_plot.sort_values("morris_mu_star_MtCO2e", ascending=True)
    y = np.arange(len(morris_plot))
    bar_colors = [BLUE if p == "historical" else RED for p in morris_plot["period"]]
    ax.barh(y, morris_plot["morris_mu_star_MtCO2e"], color=bar_colors, alpha=0.9, height=0.6)
    ax.set_yticks(y)
    ax.set_yticklabels(morris_plot["label"], fontsize=7.0)
    ax.set_xlabel("mu* (MtCO2e)")
    style_axis(ax, xgrid=True)
    add_panel_label(ax, "d")
    ax.set_title("Morris sensitivity ranking", fontsize=9)

    ax = axs[1, 1]
    oat_plot = oat.copy()
    oat_plot["label"] = oat_plot["period"].str.title() + ": " + oat_plot["factor"].map(pretty_factor)
    oat_plot = oat_plot.sort_values("mean_abs_max_effect_MtCO2e", ascending=True)
    y = np.arange(len(oat_plot))
    bar_colors = [BLUE if p == "historical" else RED for p in oat_plot["period"]]
    ax.barh(y, oat_plot["mean_abs_max_effect_MtCO2e"], color=bar_colors, alpha=0.9, height=0.6)
    ax.set_yticks(y)
    ax.set_yticklabels(oat_plot["label"], fontsize=7.0)
    ax.set_xlabel("Mean abs max effect (MtCO2e)")
    style_axis(ax, xgrid=True)
    add_panel_label(ax, "e")
    ax.set_title("OAT perturbation effect", fontsize=9)

    ax = axs[1, 2]
    fut_plot = rf_fut.head(8).sort_values("importance_mean", ascending=True)
    y = np.arange(len(fut_plot))
    ax.hlines(y, 0, fut_plot["importance_mean"], color=GREEN, linewidth=1.6)
    ax.scatter(fut_plot["importance_mean"], y, color=ORANGE, s=22, zorder=3)
    low = (fut_plot["importance_mean"] - fut_plot["importance_sd"]).clip(lower=0)
    high = fut_plot["importance_mean"] + fut_plot["importance_sd"]
    for yi, lval, hval in zip(y, low, high):
        ax.plot([lval, hval], [yi, yi], color=PURPLE, linewidth=1.0)
    ax.set_yticks(y)
    ax.set_yticklabels([f.replace("_", " ") for f in fut_plot["feature"]], fontsize=7.0)
    ax.set_xlabel("Importance mean +/- sd")
    style_axis(ax, xgrid=True)
    add_panel_label(ax, "f")
    ax.set_title("Future-compatible RF importance", fontsize=9)

    fig.suptitle("Figure 7 | Uncertainty, sensitivity and machine-learning support diagnostics", fontsize=11)
    save_png_pdf(fig, FIG_PNG, FIG_PDF)
    plt.close(fig)


def write_outputs(intervals: pd.DataFrame, probs: pd.DataFrame, morris: pd.DataFrame, oat: pd.DataFrame) -> None:
    CHECK_DIR.mkdir(parents=True, exist_ok=True)
    intervals_out = intervals.copy()
    intervals_out["summary_type"] = "mc_interval_key_endpoint"
    probs_out = probs.copy()
    probs_out["summary_type"] = "spatial_deficit_probability_subset"
    morris_out = morris.copy()
    morris_out["summary_type"] = "morris_sensitivity"
    oat_out = oat.copy()
    oat_out["summary_type"] = "oat_topsoil_mean_effect"
    pd.concat([intervals_out, probs_out, morris_out, oat_out], ignore_index=True, sort=False).to_csv(OUT_CSV, index=False)
    REPORT.write_text(
        "\n".join(
            [
                "# Phase 10 Figure 7 Uncertainty and Sensitivity",
                "",
                "Purpose: combine interval/probability results, sensitivity rankings, and machine-learning importance diagnostics.",
                "",
                "Outputs:",
                f"- `{FIG_PNG.relative_to(ROOT)}`",
                f"- `{FIG_PDF.relative_to(ROOT)}`",
                f"- `{OUT_CSV.relative_to(ROOT)}`",
            ]
        )
        + "\n",
        encoding="utf-8",
    )


def main() -> None:
    hist_total, fut_total, hist_spatial, fut_spatial, oat_hist, oat_fut, morris, rf_hist, rf_fut = load_inputs()
    intervals = build_interval_table(hist_total, fut_total)
    probs = build_probability_table(hist_spatial, fut_spatial)
    oat = aggregate_oat(oat_hist, oat_fut)
    build_figure(intervals, probs, morris, oat, rf_hist, rf_fut)
    write_outputs(intervals, probs, morris, oat)
    print(f"Wrote {FIG_PNG}")
    print(f"Wrote {FIG_PDF}")
    print(f"Wrote {OUT_CSV}")
    print(f"Wrote {REPORT}")


if __name__ == "__main__":
    main()
