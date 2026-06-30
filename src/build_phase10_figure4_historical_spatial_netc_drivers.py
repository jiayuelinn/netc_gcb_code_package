from pathlib import Path

import geopandas as gpd
import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm
from mpl_toolkits.axes_grid1 import make_axes_locatable

from plot_style_ncc import (
    BLUE,
    BLUE_LIGHT,
    GREEN,
    ORANGE,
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
PROVINCE_SUMMARY = ROOT / "outputs" / "checks" / "phase7_dominant_factor_province_summary_2001_2024.csv"
PROVINCE_BOUNDARY = ROOT / "data_raw" / "study_area_shp" / "Export_Output.shp"
FIG_DIR = ROOT / "outputs" / "figures"
CHECK_DIR = ROOT / "outputs" / "checks"
FIG_PNG = FIG_DIR / "figure5_historical_spatial_netc_drivers_draft.png"
FIG_PDF = FIG_DIR / "figure5_historical_spatial_netc_drivers_draft.pdf"
FIG_SVG = FIG_DIR / "figure5_historical_spatial_netc_drivers_draft.svg"
OUT_CSV = CHECK_DIR / "phase10_figure4_historical_spatial_netc_drivers_summary.csv"
PLOT_CSV = CHECK_DIR / "phase10_figure4_historical_province_trend_plot_data.csv"
REPORT = CHECK_DIR / "phase10_figure4_historical_spatial_netc_drivers_report.md"

DEPTH = "topsoil_0_30cm"
XTICKS = [2001, 2005, 2010, 2015, 2020, 2024]
REGION_ORDER = ["Qinghai", "Inner Mongolia west", "Xinjiang", "Gansu"]
REGION_LABELS = {
    "Qinghai": "Qinghai",
    "Inner Mongolia west": "Inner Mongolia west",
    "Xinjiang": "Xinjiang",
    "Gansu": "Gansu",
}
REGION_COLORS = {
    "Qinghai": BLUE,
    "Inner Mongolia west": RED,
    "Xinjiang": ORANGE,
    "Gansu": PURPLE,
}
PROVINCE_NAME_MAP = {
    "甘肃省": "Gansu",
    "内蒙古自治区": "Inner Mongolia west",
    "青海省": "Qinghai",
    "新疆维吾尔自治区": "Xinjiang",
}
MEAN_NETC_CMAP = LinearSegmentedColormap.from_list(
    "province_netc_deficit",
    [RED, RED_LIGHT, "#F8F8F8", BLUE_LIGHT, BLUE],
)
TREND_CMAP = LinearSegmentedColormap.from_list(
    "province_netc_trend",
    [RED, RED_LIGHT, "#F8F8F8", BLUE_LIGHT, BLUE],
)


def add_bottom_scale_bar(ax, length_km: int = 500) -> None:
    ax.set_axis_off()
    x0, x1, y = 0.34, 0.66, 0.84
    ax.plot([x0, x1], [y, y], color=TEXT_DARK, linewidth=0.9, solid_capstyle="butt", transform=ax.transAxes)
    ax.plot([x0, x0], [y - 0.12, y + 0.12], color=TEXT_DARK, linewidth=0.8, transform=ax.transAxes)
    ax.plot([x1, x1], [y - 0.12, y + 0.12], color=TEXT_DARK, linewidth=0.8, transform=ax.transAxes)
    ax.text((x0 + x1) / 2, 0.08, f"{length_km} km", ha="center", va="bottom", fontsize=5.8, color=TEXT_DARK, transform=ax.transAxes)


def add_bottom_colorbar_and_scale(ax, cmap, norm, label: str) -> None:
    divider = make_axes_locatable(ax)
    cax = divider.append_axes("bottom", size="5.4%", pad=0.16)
    sm = mpl.cm.ScalarMappable(norm=norm, cmap=cmap)
    sm.set_array([])
    cb = ax.figure.colorbar(sm, cax=cax, orientation="horizontal")
    cb.set_label(label, fontsize=6.8, labelpad=1)
    cb.ax.xaxis.set_label_position("top")
    if label == "MtCO2e yr-1":
        cb.set_ticks([-1500, -500, 0])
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
    df = pd.read_csv(PROVINCE_SUMMARY)
    df = df[df["depth"] == DEPTH].copy()
    df["vegetation_c_input_MtCO2e"] = df["delta_cgrass_MtCO2e"]
    df["grazing_soc_loss_MtCO2e"] = df["cgrazing_loss_MtCO2e"]
    df["livestock_emissions_MtCO2e"] = df["clivestock_MtCO2e"]
    df["loss_emissions_MtCO2e"] = df["grazing_soc_loss_MtCO2e"] + df["livestock_emissions_MtCO2e"]
    df["province_name"] = pd.Categorical(df["province_name"], categories=REGION_ORDER, ordered=True)
    return df.sort_values(["province_name", "year"])


def summarize(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for region, group in df.groupby("province_name", observed=True):
        if pd.isna(region):
            continue
        years = group["year"]
        rows.append(
            {
                "region": str(region),
                "mean_netc_MtCO2e_yr": group["netc_MtCO2e"].mean(),
                "min_netc_MtCO2e_yr": group["netc_MtCO2e"].min(),
                "max_netc_MtCO2e_yr": group["netc_MtCO2e"].max(),
                "netc_slope_MtCO2e_per_decade": slope_per_decade(years, group["netc_MtCO2e"]),
                "vegetation_c_input_slope_MtCO2e_per_decade": slope_per_decade(years, group["vegetation_c_input_MtCO2e"]),
                "grazing_soc_loss_slope_MtCO2e_per_decade": slope_per_decade(years, group["grazing_soc_loss_MtCO2e"]),
                "livestock_emissions_slope_MtCO2e_per_decade": slope_per_decade(years, group["livestock_emissions_MtCO2e"]),
                "mean_vegetation_c_input_MtCO2e_yr": group["vegetation_c_input_MtCO2e"].mean(),
                "mean_grazing_soc_loss_MtCO2e_yr": group["grazing_soc_loss_MtCO2e"].mean(),
                "mean_livestock_emissions_MtCO2e_yr": group["livestock_emissions_MtCO2e"].mean(),
                "mean_loss_emissions_MtCO2e_yr": group["loss_emissions_MtCO2e"].mean(),
                "mean_valid_area_km2": group["valid_area_km2"].mean(),
            }
        )
    out = pd.DataFrame(rows)
    out["region"] = pd.Categorical(out["region"], categories=REGION_ORDER, ordered=True)
    return out.sort_values("region")


def load_province_geometries(summary: pd.DataFrame) -> gpd.GeoDataFrame:
    provinces = gpd.read_file(PROVINCE_BOUNDARY).to_crs("EPSG:6933")
    provinces["region"] = provinces["name"].map(PROVINCE_NAME_MAP)
    out = provinces.merge(summary, on="region", how="left")
    out["region"] = pd.Categorical(out["region"], categories=REGION_ORDER, ordered=True)
    return out.sort_values("region")


def panel_region_lines(ax, df: pd.DataFrame) -> None:
    ax.axhline(0, color=TEXT_DARK, linewidth=0.8)
    for region in REGION_ORDER:
        group = df[df["province_name"].astype(str) == region]
        color = REGION_COLORS[region]
        ax.plot(group["year"], group["netc_MtCO2e"], color=color, marker="o", label=REGION_LABELS[region])
        x_fit, y_fit = trend_line(group["year"], group["netc_MtCO2e"])
        ax.plot(x_fit, y_fit, color=color, linestyle=(0, (4, 4)), linewidth=0.9)
    ax.set_xticks(XTICKS)
    ax.set_ylabel("NetC (MtCO2e yr-1)")
    ax.set_title("Regional NetC trajectories, 2001-2024", fontsize=9, loc="right")
    style_axis(ax, ygrid=True)
    add_legend(ax, loc="lower right", ncol=2, fontsize=6.4)


def make_map_context(geodf: gpd.GeoDataFrame):
    extent = padded_extent(geodf.total_bounds, pad_x_frac=0.015, pad_y_frac=0.045)
    target_crs, boundary, adm0, adm1 = load_map_boundaries(extent)
    return extent, target_crs, boundary, adm0, adm1


def add_province_value_labels(ax, geodf: gpd.GeoDataFrame, value_col: str, fmt: str) -> None:
    for row in geodf.itertuples(index=False):
        if not np.isfinite(getattr(row, value_col)):
            continue
        point = row.geometry.representative_point()
        label = REGION_LABELS[str(row.region)].replace(" west", "")
        ax.text(
            point.x,
            point.y,
            f"{label}\n{format(getattr(row, value_col), fmt)}",
            ha="center",
            va="center",
            fontsize=6.2,
            color=TEXT_DARK,
            zorder=12,
        )


def panel_mean_deficit_map(ax, geodf: gpd.GeoDataFrame, map_context) -> None:
    norm = TwoSlopeNorm(vmin=-1800.0, vcenter=0.0, vmax=100.0)
    geodf.plot(
        ax=ax,
        column="mean_netc_MtCO2e_yr",
        cmap=MEAN_NETC_CMAP,
        norm=norm,
        edgecolor=TEXT_DARK,
        linewidth=0.4,
        zorder=2,
        missing_kwds={"color": "#F5F5F5"},
    )
    extent, target_crs, boundary, adm0, adm1 = map_context
    style_map_axis(ax, extent, target_crs, boundary, adm0, adm1, scale_length=None, show_graticule_labels=False)
    geodf.boundary.plot(ax=ax, color=TEXT_DARK, linewidth=0.42, zorder=11)
    ax.set_title("Provincial mean NetC (MtCO2e yr-1)", fontsize=9, loc="right")
    add_bottom_colorbar_and_scale(ax, MEAN_NETC_CMAP, norm, "MtCO2e yr-1")


def panel_slope_map(ax, geodf: gpd.GeoDataFrame, map_context) -> None:
    norm = TwoSlopeNorm(vmin=-15.0, vcenter=0.0, vmax=45.0)
    geodf.plot(
        ax=ax,
        column="netc_slope_MtCO2e_per_decade",
        cmap=TREND_CMAP,
        norm=norm,
        edgecolor=TEXT_DARK,
        linewidth=0.4,
        zorder=2,
        missing_kwds={"color": "#F5F5F5"},
    )
    extent, target_crs, boundary, adm0, adm1 = map_context
    style_map_axis(ax, extent, target_crs, boundary, adm0, adm1, scale_length=None, show_graticule_labels=False)
    geodf.boundary.plot(ax=ax, color=TEXT_DARK, linewidth=0.42, zorder=11)
    ax.set_title("Provincial NetC trend slopes (MtCO2e yr-1 decade-1)", fontsize=9, loc="right")
    add_bottom_colorbar_and_scale(ax, TREND_CMAP, norm, "MtCO2e yr-1 decade-1")


def panel_component_means(ax, summary: pd.DataFrame) -> None:
    ordered = summary.copy()
    ordered["region"] = pd.Categorical(ordered["region"], categories=REGION_ORDER, ordered=True)
    ordered = ordered.sort_values("region")
    x = np.arange(len(ordered))
    width = 0.25
    ax.bar(x - width, ordered["mean_vegetation_c_input_MtCO2e_yr"], width=width, color=GREEN, label="Vegetation C input")
    ax.bar(x, -ordered["mean_grazing_soc_loss_MtCO2e_yr"], width=width, color=RED, label="Grazing-related SOC loss")
    ax.bar(x + width, -ordered["mean_livestock_emissions_MtCO2e_yr"], width=width, color=PURPLE, label="Livestock CH4/N2O")
    ax.axhline(0, color=TEXT_DARK, linewidth=0.8)
    ax.set_xticks(x)
    ax.set_xticklabels(["Qinghai", "Inner Mongolia west", "Xinjiang", "Gansu"])
    ax.set_ylabel("Mean component (MtCO2e yr-1)")
    ax.set_title("Regional component contrast", fontsize=9, loc="right")
    style_axis(ax, ygrid=True)
    add_legend(ax, loc="lower center", fontsize=6.8, ncol=3, bbox_to_anchor=(0.5, 0.02))


def build_figure(df: pd.DataFrame, summary: pd.DataFrame) -> None:
    apply_ncc_style()
    geodf = load_province_geometries(summary)
    map_context = make_map_context(geodf)
    fig = plt.figure(figsize=ncc_figure_size(178), constrained_layout=True)
    gs = fig.add_gridspec(3, 2, height_ratios=[1.0, 0.78, 0.86], wspace=0.16, hspace=0.20)

    ax_a = fig.add_subplot(gs[0, :])
    panel_region_lines(ax_a, df)
    add_panel_label(ax_a, "a")

    ax_b = fig.add_subplot(gs[1, 0])
    panel_mean_deficit_map(ax_b, geodf, map_context)
    add_panel_label(ax_b, "b")

    ax_c = fig.add_subplot(gs[1, 1])
    panel_slope_map(ax_c, geodf, map_context)
    add_panel_label(ax_c, "c")

    ax_d = fig.add_subplot(gs[2, :])
    panel_component_means(ax_d, summary)
    add_panel_label(ax_d, "d")

    fig.suptitle("Figure 5 | Historical regional NetC trends and spatial component differences", fontsize=11)
    save_png_pdf(fig, FIG_PNG, FIG_PDF)
    fig.savefig(FIG_SVG, bbox_inches="tight")
    plt.close(fig)


def write_report(df: pd.DataFrame, summary: pd.DataFrame) -> None:
    CHECK_DIR.mkdir(parents=True, exist_ok=True)
    df.to_csv(PLOT_CSV, index=False)
    summary.to_csv(OUT_CSV, index=False)
    ordered = summary.sort_values("mean_netc_MtCO2e_yr")
    lines = [
        "# Phase 10 Figure 5 Historical Regional NetC Trends and Spatial Differences",
        "",
        "Purpose: add provincial mean NetC and NetC trend-slope maps while preserving the regional trajectories and component contrast panels.",
        "",
        "Regional mean NetC ranking, 0-30 cm:",
    ]
    for row in ordered.itertuples(index=False):
        lines.append(
            f"- {row.region}: mean NetC {row.mean_netc_MtCO2e_yr:.1f} MtCO2e yr-1; "
            f"range {row.min_netc_MtCO2e_yr:.1f} to {row.max_netc_MtCO2e_yr:.1f}; "
            f"trend {row.netc_slope_MtCO2e_per_decade:.1f} MtCO2e yr-1 decade-1."
        )
    lines.extend(
        [
            "",
            "Outputs:",
            f"- `{FIG_PNG.relative_to(ROOT)}`",
            f"- `{FIG_PDF.relative_to(ROOT)}`",
            f"- `{FIG_SVG.relative_to(ROOT)}`",
            f"- `{OUT_CSV.relative_to(ROOT)}`",
            f"- `{PLOT_CSV.relative_to(ROOT)}`",
        ]
    )
    REPORT.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    df = prepare()
    summary = summarize(df)
    build_figure(df, summary)
    write_report(df, summary)
    print(f"Wrote {FIG_PNG}")
    print(f"Wrote {FIG_PDF}")
    print(f"Wrote {FIG_SVG}")
    print(f"Wrote {OUT_CSV}")
    print(f"Wrote {PLOT_CSV}")
    print(f"Wrote {REPORT}")


if __name__ == "__main__":
    main()
