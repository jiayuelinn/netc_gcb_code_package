from pathlib import Path

import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
import geopandas as gpd
import numpy as np
import pandas as pd
import rasterio
from rasterio.enums import Resampling
from pyproj import Transformer
from rasterio.crs import CRS
from shapely.geometry import LineString, box

from plot_style_ncc import (
    NO_DATA,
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
REGIONAL_GCM = ROOT / "outputs" / "checks" / "phase8_future_regional_netc_gcm_summary.csv"
SPATIAL_MC = ROOT / "outputs" / "checks" / "phase9_future_spatial_mc_summary_2030_2100.csv"
FUTURE_MAP_DIR = ROOT / "data_processed" / "netc" / "future_uncertainty_mc"

FIG_DIR = ROOT / "outputs" / "figures"
CHECK_DIR = ROOT / "outputs" / "checks"
FIG_PNG = FIG_DIR / "figure6_future_ssp_netc_trajectories_draft.png"
FIG_PDF = FIG_DIR / "figure6_future_ssp_netc_trajectories_draft.pdf"
FIG_SVG = FIG_DIR / "figure6_future_ssp_netc_trajectories_draft.svg"
OUT_CSV = CHECK_DIR / "phase10_figure6_future_ssp_netc_trajectories_summary.csv"
REPORT = CHECK_DIR / "phase10_figure6_future_ssp_netc_trajectories_report.md"
STUDY_BOUNDARY = ROOT / "data_interim" / "spatial_base" / "study_area_boundary_epsg6933.geojson"
ADMIN_GPKG = ROOT / "data_raw" / "admin_boundaries" / "gadm41_CHN.gpkg"
TARGET_CRS_PROJ4 = "+proj=cea +lat_ts=30 +lon_0=0 +x_0=0 +y_0=0 +datum=WGS84 +units=m +no_defs"

SSP_ORDER = ["ssp126", "ssp245", "ssp370", "ssp585"]
SSP_LABELS = {"ssp126": "SSP126", "ssp245": "SSP245", "ssp370": "SSP370", "ssp585": "SSP585"}
PROVINCES = ["Xinjiang Uygur", "Gansu", "Qinghai", "Nei Mongol"]


def future_map_path(ssp: str, year: int = 2100) -> Path:
    return FUTURE_MAP_DIR / f"future_netc_balance_{ssp}_{year}_topsoil_0_30cm_mc_q50_kgCO2e_m2.tif"


def tick_years(years: np.ndarray | list[int]) -> list[int]:
    vals = sorted(set(int(y) for y in years))
    preferred = [2030, 2040, 2050, 2060, 2070, 2080, 2090, 2100]
    ticks = [y for y in preferred if y in vals]
    if vals and vals[0] not in ticks:
        ticks.insert(0, vals[0])
    if vals and vals[-1] not in ticks:
        ticks.append(vals[-1])
    return ticks


def deficit_intensity(values: np.ndarray) -> np.ndarray:
    return np.where(np.isfinite(values), np.maximum(-values, 0.0), np.nan).astype("float32")


def deficit_norm(values: np.ndarray) -> mcolors.Normalize:
    finite = values[np.isfinite(values)]
    vmin = 0.0
    vmax = float(np.nanpercentile(finite, 98))
    if vmax <= 0:
        vmax = 1.0
    return mcolors.Normalize(vmin=vmin, vmax=vmax)


def read_raster_for_plot(path: Path, max_dim: int = 1200):
    with rasterio.open(path) as src:
        scale = max(1, int(np.ceil(max(src.width, src.height) / max_dim)))
        out_shape = (int(np.ceil(src.height / scale)), int(np.ceil(src.width / scale)))
        arr = src.read(1, out_shape=out_shape, resampling=Resampling.average)
        transform = src.transform * src.transform.scale(src.width / out_shape[1], src.height / out_shape[0])
        nodata = src.nodata
        crs = src.crs.to_string() if src.crs else "unknown"
    arr = arr.astype("float32")
    if nodata is not None:
        arr = np.where(np.isclose(arr, nodata), np.nan, arr)
    extent = (
        transform.c,
        transform.c + transform.a * arr.shape[1],
        transform.f + transform.e * arr.shape[0],
        transform.f,
    )
    return arr, extent, crs


def load_map_boundaries(extent):
    target_crs = CRS.from_proj4(TARGET_CRS_PROJ4)
    clip = gpd.GeoDataFrame(geometry=[box(extent[0], extent[2], extent[1], extent[3])], crs=target_crs)
    boundary = gpd.read_file(STUDY_BOUNDARY).set_crs(target_crs, allow_override=True)
    boundary = gpd.clip(boundary, clip)

    adm0 = gpd.read_file(ADMIN_GPKG, layer="ADM_ADM_0")
    adm0 = adm0[adm0["GID_0"] == "CHN"].to_crs(target_crs)
    adm1 = gpd.read_file(ADMIN_GPKG, layer="ADM_ADM_1")
    adm1 = adm1[(adm1["GID_0"] == "CHN") & (adm1["NAME_1"].isin(PROVINCES))].to_crs(target_crs)
    adm0 = gpd.clip(adm0, clip)
    adm1 = gpd.clip(adm1, clip)
    return target_crs, boundary, adm0, adm1


def add_map_graticule(ax, extent, target_crs) -> None:
    lon_ticks = np.arange(80, 126, 15)
    lat_ticks = np.arange(35, 56, 5)
    lines = []
    for lon in lon_ticks:
        lines.append(gpd.GeoSeries([LineString([(lon, 30), (lon, 60)])], crs="EPSG:4326").to_crs(target_crs).iloc[0])
    for lat in lat_ticks:
        lines.append(gpd.GeoSeries([LineString([(65, lat), (130, lat)])], crs="EPSG:4326").to_crs(target_crs).iloc[0])
    grid = gpd.GeoDataFrame(geometry=lines, crs=target_crs)
    grid.plot(ax=ax, color="#FFFFFF", linewidth=0.30, linestyle=(0, (3, 3)), alpha=0.78, zorder=3)

    transformer = Transformer.from_crs("EPSG:4326", target_crs, always_xy=True)
    xticks = []
    xticklabels = []
    for lon in lon_ticks:
        x, _ = transformer.transform(lon, 34.6)
        if extent[0] < x < extent[1]:
            xticks.append(x)
            xticklabels.append(f"{lon}E")
    yticks = []
    yticklabels = []
    for lat in lat_ticks:
        _, y = transformer.transform(73.8, lat)
        if extent[2] < y < extent[3]:
            yticks.append(y)
            yticklabels.append(f"{lat}N")
    ax.set_xticks(xticks)
    ax.set_xticklabels(xticklabels, fontsize=5.8)
    ax.set_yticks(yticks)
    ax.set_yticklabels(yticklabels, fontsize=5.8)
    ax.tick_params(axis="both", which="major", direction="in", length=2.4, width=0.6, pad=1.4)


def add_map_scale_bar(ax, extent) -> None:
    x0 = extent[0] + (extent[1] - extent[0]) * 0.075
    y0 = extent[2] + (extent[3] - extent[2]) * 0.175
    length = 500_000
    ax.plot([x0, x0 + length], [y0, y0], color=TEXT_DARK, linewidth=0.9, solid_capstyle="butt", zorder=9)
    tick_h = (extent[3] - extent[2]) * 0.022
    ax.plot([x0, x0], [y0 - tick_h, y0 + tick_h], color=TEXT_DARK, linewidth=0.8, zorder=9)
    ax.plot([x0 + length, x0 + length], [y0 - tick_h, y0 + tick_h], color=TEXT_DARK, linewidth=0.8, zorder=9)
    ax.text(
        x0 + length / 2,
        y0 + tick_h * 1.35,
        "500 km",
        ha="center",
        va="bottom",
        fontsize=5.8,
        color=TEXT_DARK,
        bbox=dict(facecolor="white", edgecolor="none", alpha=0.60, pad=0.4),
        zorder=10,
    )


def style_future_map_axis(ax, extent, target_crs, boundary, adm0, adm1) -> None:
    add_map_graticule(ax, extent, target_crs)
    adm1.boundary.plot(ax=ax, color="#4B4B4B", linewidth=0.30, zorder=5)
    adm0.boundary.plot(ax=ax, color="#111111", linewidth=0.45, zorder=6)
    boundary.boundary.plot(ax=ax, color="#111111", linewidth=0.65, zorder=7)
    add_map_scale_bar(ax, extent)
    ax.set_xlim(extent[0], extent[1])
    ax.set_ylim(extent[2], extent[3])
    ax.set_aspect("equal")
    for spine in ax.spines.values():
        spine.set_visible(True)
        spine.set_color(TEXT_DARK)
        spine.set_linewidth(0.75)


def shift_axes_y(axes, dy: float) -> None:
    for ax in axes:
        pos = ax.get_position()
        ax.set_position([pos.x0, pos.y0 + dy, pos.width, pos.height])


def load_inputs():
    total = pd.read_csv(REGIONAL_GCM)
    total = total[
        (total["region_type"] == "total")
        & (total["soil_depth"].isin(["topsoil_0_30cm", "one_meter_0_100cm"]))
    ].copy()
    total["deficit_probability"] = total["deficit_probability_cross_gcm"]
    spatial = pd.read_csv(SPATIAL_MC)
    spatial = spatial[spatial["soil_depth"].isin(["topsoil_0_30cm", "one_meter_0_100cm"])].copy()
    return total, spatial


def plot_trajectory(ax, total: pd.DataFrame, depth: str, title: str) -> None:
    sub = total[total["soil_depth"] == depth].copy()
    ax.axhline(0, color=TEXT_DARK, linewidth=0.8, linestyle=(0, (4, 4)))
    for ssp in SSP_ORDER:
        s = sub[sub["target_ssp"] == ssp].sort_values("year")
        years = s["year"].to_numpy()
        q05 = s["netc_balance_q05_MtCO2e"].to_numpy()
        q50 = s["netc_balance_q50_MtCO2e"].to_numpy()
        q95 = s["netc_balance_q95_MtCO2e"].to_numpy()
        shaded_interval(ax, years, q05, q95, SSP_COLORS[ssp])
        ax.plot(years, q50, marker=None, linewidth=1.8, color=SSP_COLORS[ssp], label=SSP_LABELS[ssp])
    ax.set_title(title, fontsize=9)
    ax.set_ylabel("NetC balance (MtCO2e yr-1)")
    ax.set_xticks(tick_years(sub["year"].unique()))
    style_axis(ax, ygrid=True)


def build_figure(total: pd.DataFrame, spatial: pd.DataFrame) -> str:
    apply_ncc_style()
    fig = plt.figure(figsize=ncc_figure_size(215))
    gs = fig.add_gridspec(3, 4, height_ratios=[1.0, 0.54, 0.82])
    fig.subplots_adjust(left=0.062, right=0.965, bottom=0.08, top=0.92, wspace=0.18, hspace=0.26)

    ax = fig.add_subplot(gs[0, 0:2])
    plot_trajectory(ax, total, "topsoil_0_30cm", "NetC trajectory, 0-30 cm, cross-GCM P05-P95")
    add_panel_label(ax, "a")
    add_legend(ax, loc="lower left", ncol=2, fontsize=7.0)

    ax = fig.add_subplot(gs[0, 2:4])
    heat_source = total[total["soil_depth"] == "topsoil_0_30cm"].copy()
    heat_source["netc_deficit_q50_MtCO2e"] = np.maximum(-heat_source["netc_balance_q50_MtCO2e"], 0.0)
    heat_years = sorted(heat_source["year"].dropna().astype(int).unique())
    heat = (
        heat_source
        .pivot_table(index="target_ssp", columns="year", values="netc_deficit_q50_MtCO2e")
        .reindex(index=SSP_ORDER, columns=heat_years)
    )
    im_prob = ax.imshow(heat.values, cmap=plt.get_cmap("Reds"), aspect="auto")
    add_panel_label(ax, "b")
    ax.set_title("Annual NetC deficit severity, 0-30 cm", fontsize=9)
    show_ticks = tick_years(heat_years)
    tick_pos = [heat_years.index(y) for y in show_ticks]
    ax.set_xticks(tick_pos)
    ax.set_xticklabels(show_ticks)
    ax.set_yticks(np.arange(len(SSP_ORDER)))
    ax.set_yticklabels([SSP_LABELS[s] for s in SSP_ORDER])
    if len(heat_years) <= 8:
        for i in range(heat.shape[0]):
            for j in range(heat.shape[1]):
                ax.text(j, i, f"{heat.values[i, j]:.0f}", ha="center", va="center", fontsize=7.0, color=TEXT_DARK)
    cbar_prob = fig.colorbar(im_prob, ax=ax, fraction=0.046, pad=0.02)
    cbar_prob.set_label("P50 deficit (MtCO2e yr-1)")
    cbar_prob.outline.set_linewidth(0.0)

    maps = {}
    extent = None
    crs = "unknown"
    for ssp in SSP_ORDER:
        arr, extent, crs = read_raster_for_plot(future_map_path(ssp))
        maps[ssp] = deficit_intensity(arr)
    finite = np.concatenate([arr[np.isfinite(arr)] for arr in maps.values()])
    norm = deficit_norm(finite)
    cmap = plt.get_cmap("Reds").copy()
    cmap.set_bad(NO_DATA)
    target_crs, boundary, adm0, adm1 = load_map_boundaries(extent)

    map_axes = []
    for idx, ssp in enumerate(SSP_ORDER):
        ax_map = fig.add_subplot(gs[1, idx])
        im_map = ax_map.imshow(maps[ssp], extent=extent, cmap=cmap, norm=norm)
        if idx == 0:
            add_panel_label(ax_map, "c")
        ax_map.set_title(f"{SSP_LABELS[ssp]} 2100 P50", fontsize=8.0, loc="right")
        style_future_map_axis(ax_map, extent, target_crs, boundary, adm0, adm1)
        ax_map.set_anchor("N")
        map_axes.append(ax_map)
    cbar_map = fig.colorbar(im_map, ax=map_axes, orientation="horizontal", fraction=0.13, pad=0.08, aspect=36)
    cbar_map.set_label("P50 deficit intensity (kgCO2e m-2 yr-1)")
    cbar_map.outline.set_linewidth(0.0)
    shift_axes_y([*map_axes, cbar_map.ax], 0.055)

    ax = fig.add_subplot(gs[2, :])
    ratio = total[total["soil_depth"] == "topsoil_0_30cm"].copy()
    for ssp in SSP_ORDER:
        s = ratio[ratio["target_ssp"] == ssp].sort_values("year")
        shaded_interval(
            ax,
            s["year"].to_numpy(),
            s["offset_ratio_q05"].to_numpy(),
            s["offset_ratio_q95"].to_numpy(),
            SSP_COLORS[ssp],
            alpha=0.16,
        )
        ax.plot(
            s["year"],
            s["offset_ratio_q50"],
            marker=None,
            linewidth=1.8,
            color=SSP_COLORS[ssp],
            label=SSP_LABELS[ssp],
        )
    ax.axhline(1.0, color=TEXT_DARK, linewidth=0.8, linestyle=(0, (4, 4)))
    add_panel_label(ax, "d")
    ax.set_title("Offset ratio, cross-GCM P05-P95, 0-30 cm", fontsize=9)
    ax.set_ylabel("Offset ratio")
    ax.set_xticks(tick_years(ratio["year"].unique()))
    style_axis(ax, ygrid=True)
    first_top = total[(total["soil_depth"] == "topsoil_0_30cm") & (total["netc_balance_q50_MtCO2e"] < 0)]
    first_years = {}
    for ssp in SSP_ORDER:
        ssp_years = first_top.loc[first_top["target_ssp"] == ssp, "year"].dropna()
        first_years[ssp] = int(ssp_years.min()) if len(ssp_years) else None
    valid_years = [year for year in first_years.values() if year is not None]
    if len(valid_years) == len(SSP_ORDER) and len(set(valid_years)) == 1:
        first_label = f"Earliest deficit year: {valid_years[0]}"
    else:
        first_label = "Earliest deficit: " + ", ".join(
            f"{SSP_LABELS[ssp]} {first_years[ssp] if first_years[ssp] is not None else 'n/a'}"
            for ssp in SSP_ORDER
        )
    ax.text(0.02, 0.05, first_label, transform=ax.transAxes, fontsize=7.2)

    fig.suptitle("Figure 6 | Future SSP-projected NetC trajectories and risk, 0-30 cm", fontsize=11)
    save_png_pdf(fig, FIG_PNG, FIG_PDF)
    fig.savefig(FIG_SVG, bbox_inches="tight")
    plt.close(fig)
    return crs


def write_outputs(total: pd.DataFrame, spatial: pd.DataFrame, crs: str) -> None:
    CHECK_DIR.mkdir(parents=True, exist_ok=True)
    total_sel = total[
        [
            "target_ssp",
            "year",
            "soil_depth",
            "gcm_count",
            "netc_balance_q05_MtCO2e",
            "netc_balance_q50_MtCO2e",
            "netc_balance_q95_MtCO2e",
            "deficit_probability",
            "offset_ratio_q05",
            "offset_ratio_q50",
            "offset_ratio_q95",
        ]
    ].copy()
    spatial_sel = spatial[["target_ssp", "year", "soil_depth", "area_weighted_deficit_probability"]].copy()
    total_sel["summary_type"] = "total_cross_gcm_netc_balance_and_offset_ratio"
    spatial_sel["summary_type"] = "spatial_mc_deficit_probability"
    pd.concat([total_sel, spatial_sel], ignore_index=True, sort=False).to_csv(OUT_CSV, index=False)

    lines = [
        "# Phase 10 Figure 6 Future SSP NetC Trajectories",
        "",
        "Purpose: show annual future SSP-projected NetC trajectories with cross-GCM P05/P50/P95 intervals, annual P50 deficit severity, a grouped 2100 SSP spatial P50 deficit map panel, and cross-GCM offset ratios for the 0-30 cm topsoil pathway.",
        "",
        f"Annual coverage in trajectory panels: {int(total['year'].min())}-{int(total['year'].max())}.",
        f"GCM count range: {int(total['gcm_count'].min())}-{int(total['gcm_count'].max())}.",
        "",
        f"Spatial map projection: `{crs}`.",
        "",
        "Outputs:",
        f"- `{FIG_PNG.relative_to(ROOT)}`",
        f"- `{FIG_PDF.relative_to(ROOT)}`",
        f"- `{FIG_SVG.relative_to(ROOT)}`",
        f"- `{OUT_CSV.relative_to(ROOT)}`",
    ]
    REPORT.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    total, spatial = load_inputs()
    crs = build_figure(total, spatial)
    write_outputs(total, spatial, crs)
    print(f"Wrote {FIG_PNG}")
    print(f"Wrote {FIG_PDF}")
    print(f"Wrote {FIG_SVG}")
    print(f"Wrote {OUT_CSV}")
    print(f"Wrote {REPORT}")


if __name__ == "__main__":
    main()
