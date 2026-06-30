from pathlib import Path

import geopandas as gpd
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import rasterio
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm
from mpl_toolkits.axes_grid1 import make_axes_locatable

from plot_style_ncc import (
    BLUE,
    BLUE_LIGHT,
    GREEN,
    PURPLE,
    RED,
    RED_LIGHT,
    TEXT_DARK,
    add_legend,
    add_panel_label,
    apply_ncc_style,
    load_map_boundaries,
    ncc_figure_size,
    padded_extent,
    save_png_pdf,
    style_axis,
    style_map_axis,
    trend_line,
)


ROOT = Path(__file__).resolve().parents[1]
ACCOUNTING = ROOT / "outputs" / "checks" / "phase7_netc_component_accounting_2001_2024.csv"
HIST_TOTAL_MC = ROOT / "outputs" / "uncertainty" / "total_netc_monte_carlo" / "phase9_historical_total_netc_mc_summary.csv"
MEAN_NETC_RASTER = ROOT / "data_processed" / "netc" / "historical_proxy" / "netc_historical_dynamic_proxy_topsoil_0_30cm_mean_2001_2024_kgCO2e_m2_grass.tif"
PROVINCE_BOUNDARY = ROOT / "data_raw" / "study_area_shp" / "Export_Output.shp"
FIG_DIR = ROOT / "outputs" / "figures"
CHECK_DIR = ROOT / "outputs" / "checks"
FIG_PNG = FIG_DIR / "figure4_historical_component_decomposition_draft.png"
FIG_PDF = FIG_DIR / "figure4_historical_component_decomposition_draft.pdf"
FIG_SVG = FIG_DIR / "figure4_historical_component_decomposition_draft.svg"
OUT_CSV = CHECK_DIR / "phase10_figure3_historical_component_decomposition_timeseries.csv"
TREND_CSV = CHECK_DIR / "phase10_figure3_historical_total_trend_summary.csv"
REPORT = CHECK_DIR / "phase10_figure3_historical_component_decomposition_report.md"

DEPTH_LABELS = {"topsoil_0_30cm": "0-30 cm", "one_meter_0_100cm": "0-100 cm"}
XTICKS = [2001, 2005, 2010, 2015, 2020, 2024]
NETC_MAP_CMAP = LinearSegmentedColormap.from_list(
    "netc_deficit_to_surplus",
    [RED, RED_LIGHT, "#F8F8F8", BLUE_LIGHT, BLUE],
)
PROVINCE_LABELS = {
    "甘肃省": "Gansu",
    "内蒙古自治区": "Inner Mongolia",
    "青海省": "Qinghai",
    "新疆维吾尔自治区": "Xinjiang",
}


def add_bottom_scale_bar(ax, length_km: int = 500) -> None:
    ax.set_axis_off()
    x0, x1, y = 0.34, 0.66, 0.84
    ax.plot([x0, x1], [y, y], color=TEXT_DARK, linewidth=0.9, solid_capstyle="butt", transform=ax.transAxes)
    ax.plot([x0, x0], [y - 0.12, y + 0.12], color=TEXT_DARK, linewidth=0.8, transform=ax.transAxes)
    ax.plot([x1, x1], [y - 0.12, y + 0.12], color=TEXT_DARK, linewidth=0.8, transform=ax.transAxes)
    ax.text((x0 + x1) / 2, 0.08, f"{length_km} km", ha="center", va="bottom", fontsize=5.8, color=TEXT_DARK, transform=ax.transAxes)


def add_bottom_colorbar_and_scale(ax, mappable, label: str) -> None:
    divider = make_axes_locatable(ax)
    cax = divider.append_axes("bottom", size="5.2%", pad=0.16)
    cb = ax.figure.colorbar(mappable, cax=cax, orientation="horizontal")
    cb.set_label(label, fontsize=6.8, labelpad=1)
    cb.ax.xaxis.set_label_position("top")
    cb.ax.tick_params(labelsize=6.5, length=2, width=0.6)
    scale_ax = divider.append_axes("bottom", size="18.0%", pad=0.26)
    add_bottom_scale_bar(scale_ax)


def slope_per_decade(years: pd.Series, values: pd.Series) -> float:
    x = years.to_numpy(dtype=float)
    y = values.to_numpy(dtype=float)
    mask = np.isfinite(x) & np.isfinite(y)
    if mask.sum() < 2:
        return np.nan
    return float(np.polyfit(x[mask], y[mask], 1)[0] * 10.0)


def prepare() -> pd.DataFrame:
    df = pd.read_csv(ACCOUNTING)
    df["vegetation_c_input_MtCO2e"] = df["delta_cgrass_MtCO2e"]
    df["grazing_soc_loss_MtCO2e"] = df["cgrazing_loss_MtCO2e"]
    df["livestock_emissions_MtCO2e"] = df["clivestock_MtCO2e"]
    df["loss_emissions_MtCO2e"] = df["grazing_soc_loss_MtCO2e"] + df["livestock_emissions_MtCO2e"]
    df["offset_ratio_loss_emissions_to_positive_input"] = np.where(
        df["vegetation_c_input_MtCO2e"] > 0,
        df["loss_emissions_MtCO2e"] / df["vegetation_c_input_MtCO2e"],
        np.nan,
    )
    if HIST_TOTAL_MC.exists():
        mc = pd.read_csv(HIST_TOTAL_MC)[
            [
                "year",
                "soil_depth",
                "netc_balance_q05_MtCO2e",
                "netc_balance_q50_MtCO2e",
                "netc_balance_q95_MtCO2e",
                "deficit_probability",
            ]
        ].rename(columns={"soil_depth": "depth"})
        df = df.merge(mc, on=["year", "depth"], how="left")
    return df.sort_values(["depth", "year"])


def trend_summary(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for depth, group in df.groupby("depth"):
        for column, label in [
            ("vegetation_c_input_MtCO2e", "Vegetation C input"),
            ("grazing_soc_loss_MtCO2e", "Grazing-related SOC loss"),
            ("livestock_emissions_MtCO2e", "Livestock CH4/N2O emissions"),
            ("netc_MtCO2e", "NetC"),
            ("loss_emissions_MtCO2e", "SOC loss + emissions"),
        ]:
            rows.append(
                {
                    "depth": depth,
                    "depth_label": DEPTH_LABELS.get(depth, depth),
                    "series": label,
                    "mean_MtCO2e_yr": group[column].mean(),
                    "min_MtCO2e_yr": group[column].min(),
                    "max_MtCO2e_yr": group[column].max(),
                    "slope_MtCO2e_per_decade": slope_per_decade(group["year"], group[column]),
                }
            )
        if "netc_balance_q50_MtCO2e" in group:
            rows.append(
                {
                    "depth": depth,
                    "depth_label": DEPTH_LABELS.get(depth, depth),
                    "series": "Monte Carlo median NetC",
                    "mean_MtCO2e_yr": group["netc_balance_q50_MtCO2e"].mean(),
                    "min_MtCO2e_yr": group["netc_balance_q50_MtCO2e"].min(),
                    "max_MtCO2e_yr": group["netc_balance_q50_MtCO2e"].max(),
                    "slope_MtCO2e_per_decade": slope_per_decade(group["year"], group["netc_balance_q50_MtCO2e"]),
                }
            )
    return pd.DataFrame(rows)


def panel_monte_carlo_netc(ax, top: pd.DataFrame) -> None:
    ax.axhline(0, color=TEXT_DARK, linewidth=0.8)
    if {"netc_balance_q05_MtCO2e", "netc_balance_q95_MtCO2e"}.issubset(top.columns):
        ax.fill_between(
            top["year"],
            top["netc_balance_q05_MtCO2e"],
            top["netc_balance_q95_MtCO2e"],
            color=TEXT_DARK,
            alpha=0.14,
            linewidth=0,
            label="P05-P95",
        )
        ax.plot(top["year"], top["netc_balance_q50_MtCO2e"], color=TEXT_DARK, marker="o", label="Median NetC")
    else:
        ax.plot(top["year"], top["netc_MtCO2e"], color=TEXT_DARK, marker="o", label="NetC")
    x_fit, y_fit = trend_line(top["year"], top["netc_MtCO2e"])
    ax.plot(x_fit, y_fit, color=TEXT_DARK, linestyle=(0, (4, 4)), linewidth=1.0, label="Deterministic trend")
    ax.set_xticks(XTICKS)
    ax.set_ylabel("MtCO2e yr-1")
    ax.set_title("Negative NetC, 2001-2024", fontsize=9, loc="right")
    style_axis(ax, ygrid=True)
    add_legend(ax, loc="lower left", fontsize=6.8)


def panel_component_trajectories(ax, top: pd.DataFrame) -> None:
    ax.axhline(0, color=TEXT_DARK, linewidth=0.8)
    ax.plot(top["year"], top["vegetation_c_input_MtCO2e"], color=GREEN, marker="o", label="Vegetation C input")
    ax.plot(top["year"], -top["grazing_soc_loss_MtCO2e"], color=RED, marker="s", label="Grazing-related SOC loss")
    ax.plot(top["year"], -top["livestock_emissions_MtCO2e"], color=PURPLE, marker="^", label="Livestock CH4/N2O emissions")
    ax.plot(top["year"], top["netc_MtCO2e"], color=TEXT_DARK, linewidth=1.9, label="NetC")
    ax.set_xticks(XTICKS)
    ax.set_ylabel("MtCO2e yr-1")
    ax.set_title("Component trajectories, 0-30 cm", fontsize=9, loc="right")
    style_axis(ax, ygrid=True)
    add_legend(ax, loc="lower center", ncol=2, fontsize=6.0, bbox_to_anchor=(0.5, 0.01))


def panel_trend_slopes(ax, trends: pd.DataFrame) -> None:
    top = trends[(trends["depth"] == "topsoil_0_30cm") & (trends["series"].isin(
        ["Vegetation C input", "Grazing-related SOC loss", "Livestock CH4/N2O emissions", "NetC"]
    ))].copy()
    order = ["Vegetation C input", "Grazing-related SOC loss", "Livestock CH4/N2O emissions", "NetC"]
    colors = [GREEN, RED, PURPLE, TEXT_DARK]
    top["series"] = pd.Categorical(top["series"], categories=order, ordered=True)
    top = top.sort_values("series")
    values = top["slope_MtCO2e_per_decade"].to_numpy(dtype=float)
    x = np.arange(len(top))
    ax.bar(x, values, color=colors, width=0.65)
    ax.axhline(0, color=TEXT_DARK, linewidth=0.8)
    ax.set_xticks(x)
    ax.set_xticklabels(["Veg.\ninput", "SOC\nloss", "CH4/N2O", "NetC"])
    ax.set_ylabel("MtCO2e yr-1 decade-1", labelpad=1)
    ax.set_title("Historical trend slopes, 0-30 cm", fontsize=9, loc="right")
    style_axis(ax, ygrid=True)
    span = np.nanmax(values) - np.nanmin(values)
    span = span if span > 0 else 1.0
    for xi, value in zip(x, values):
        va = "bottom" if value >= 0 else "top"
        y = value + 0.04 * span if value >= 0 else value - 0.04 * span
        ax.text(xi, y, f"{value:.1f}", ha="center", va=va, fontsize=7.2)


def load_provinces() -> gpd.GeoDataFrame:
    provinces = gpd.read_file(PROVINCE_BOUNDARY).to_crs("EPSG:6933")
    provinces["label"] = provinces["name"].map(PROVINCE_LABELS).fillna(provinces["name"])
    return provinces


def panel_mean_netc_map(ax) -> None:
    with rasterio.open(MEAN_NETC_RASTER) as src:
        arr = src.read(1, masked=True).astype("float64") * 10.0
        bounds = src.bounds
        raster_extent = (bounds.left, bounds.right, bounds.bottom, bounds.top)

    data = np.ma.masked_invalid(arr)
    norm = TwoSlopeNorm(vmin=-90.0, vcenter=0.0, vmax=10.0)
    im = ax.imshow(
        data,
        extent=raster_extent,
        origin="upper",
        cmap=NETC_MAP_CMAP,
        norm=norm,
        interpolation="nearest",
    )

    provinces = load_provinces()
    extent = padded_extent(provinces.total_bounds, pad_x_frac=0.015, pad_y_frac=0.045)
    target_crs, boundary, adm0, adm1 = load_map_boundaries(extent)
    style_map_axis(ax, extent, target_crs, boundary, adm0, adm1, scale_length=None, show_graticule_labels=False)
    provinces.boundary.plot(ax=ax, color=TEXT_DARK, linewidth=0.42, zorder=11)
    ax.set_title("Mean NetC spatial pattern, 2001-2024", fontsize=9, loc="right")
    add_bottom_colorbar_and_scale(ax, im, "tCO2e ha-1 yr-1")


def build_figure(df: pd.DataFrame, trends: pd.DataFrame) -> None:
    apply_ncc_style()
    fig = plt.figure(figsize=ncc_figure_size(158), constrained_layout=True)
    gs = fig.add_gridspec(2, 2, height_ratios=[1.0, 0.78], wspace=0.22, hspace=0.15)
    top = df[df["depth"] == "topsoil_0_30cm"].copy()

    ax_a = fig.add_subplot(gs[0, 0])
    panel_monte_carlo_netc(ax_a, top)
    add_panel_label(ax_a, "a")

    ax_b = fig.add_subplot(gs[0, 1])
    panel_component_trajectories(ax_b, top)
    add_panel_label(ax_b, "b")

    ax_c = fig.add_subplot(gs[1, 0])
    panel_mean_netc_map(ax_c)
    add_panel_label(ax_c, "c")

    ax_d = fig.add_subplot(gs[1, 1])
    panel_trend_slopes(ax_d, trends)
    add_panel_label(ax_d, "d")

    fig.suptitle("Figure 4 | Historical NetC total trend, component balance and spatial pattern", fontsize=11)
    save_png_pdf(fig, FIG_PNG, FIG_PDF)
    fig.savefig(FIG_SVG, bbox_inches="tight")
    plt.close(fig)


def write_report(df: pd.DataFrame, trends: pd.DataFrame) -> None:
    CHECK_DIR.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT_CSV, index=False)
    trends.to_csv(TREND_CSV, index=False)
    top = df[df["depth"] == "topsoil_0_30cm"].copy()
    top_trends = trends[trends["depth"] == "topsoil_0_30cm"].set_index("series")
    lines = [
        "# Phase 10 Figure 4 Historical Total Trend, Component Balance and Spatial Pattern",
        "",
        "Purpose: add a pixel-scale 2001-2024 mean NetC map to the historical component figure while preserving the NCC-style time-series panels.",
        "",
        "Key diagnostics, 0-30 cm:",
        f"- Deterministic mean NetC, 2001-2024: {top['netc_MtCO2e'].mean():.1f} MtCO2e yr-1.",
        f"- Deterministic NetC range: {top['netc_MtCO2e'].min():.1f} to {top['netc_MtCO2e'].max():.1f} MtCO2e yr-1.",
        f"- Median Monte Carlo NetC mean: {top['netc_balance_q50_MtCO2e'].mean():.1f} MtCO2e yr-1; mean P05-P95 interval: {top['netc_balance_q05_MtCO2e'].mean():.1f} to {top['netc_balance_q95_MtCO2e'].mean():.1f} MtCO2e yr-1.",
        f"- Deficit probability range: {top['deficit_probability'].min():.3f} to {top['deficit_probability'].max():.3f}.",
        f"- Vegetation C input trend: {top_trends.loc['Vegetation C input', 'slope_MtCO2e_per_decade']:.1f} MtCO2e yr-1 decade-1.",
        f"- Grazing-related SOC loss trend: {top_trends.loc['Grazing-related SOC loss', 'slope_MtCO2e_per_decade']:.1f} MtCO2e yr-1 decade-1.",
        f"- Livestock CH4/N2O emissions trend: {top_trends.loc['Livestock CH4/N2O emissions', 'slope_MtCO2e_per_decade']:.1f} MtCO2e yr-1 decade-1.",
        f"- NetC deterministic trend: {top_trends.loc['NetC', 'slope_MtCO2e_per_decade']:.1f} MtCO2e yr-1 decade-1.",
        "",
        "Outputs:",
        f"- `{FIG_PNG.relative_to(ROOT)}`",
        f"- `{FIG_PDF.relative_to(ROOT)}`",
        f"- `{FIG_SVG.relative_to(ROOT)}`",
        f"- `{OUT_CSV.relative_to(ROOT)}`",
        f"- `{TREND_CSV.relative_to(ROOT)}`",
    ]
    REPORT.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    df = prepare()
    trends = trend_summary(df)
    build_figure(df, trends)
    write_report(df, trends)
    print(f"Wrote {FIG_PNG}")
    print(f"Wrote {FIG_PDF}")
    print(f"Wrote {FIG_SVG}")
    print(f"Wrote {OUT_CSV}")
    print(f"Wrote {TREND_CSV}")
    print(f"Wrote {REPORT}")


if __name__ == "__main__":
    main()
