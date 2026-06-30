from __future__ import annotations

from pathlib import Path

import geopandas as gpd
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap
from pyproj import Transformer
from rasterio.crs import CRS
from shapely.geometry import LineString, box


MM_PER_INCH = 25.4
NCC_DOUBLE_COL_MM = 174.0
NCC_SINGLE_COL_MM = 89.0

TEXT_DARK = "#222222"
GRID_GRAY = "#DDDDDD"
LEGEND_EDGE = "#CCCCCC"
NO_DATA = "#F5F5F5"
TARGET_CRS_PROJ4 = "+proj=cea +lat_ts=30 +lon_0=0 +x_0=0 +y_0=0 +datum=WGS84 +units=m +no_defs"
ROOT = Path(__file__).resolve().parents[1]
STUDY_BOUNDARY = ROOT / "data_interim" / "spatial_base" / "study_area_boundary_epsg6933.geojson"
ADMIN_GPKG = ROOT / "data_raw" / "admin_boundaries" / "gadm41_CHN.gpkg"
ADMIN_PROVINCES = ["Xinjiang Uygur", "Gansu", "Qinghai", "Nei Mongol"]

BLUE = "#2F6DA3"
BLUE_LIGHT = "#9EC3E6"
RED = "#C55246"
RED_LIGHT = "#E9B2A8"
GREEN = "#5C8A50"
GREEN_LIGHT = "#A9C7A3"
ORANGE = "#D98E04"
YELLOW = "#E0C341"
PURPLE = "#7A5C9E"
GRAY = "#9A9A9A"

SSP_COLORS = {
    "ssp126": GREEN,
    "ssp245": BLUE,
    "ssp370": ORANGE,
    "ssp585": RED,
}

NEG_POS_CMAP = LinearSegmentedColormap.from_list(
    "ncc_neg_pos",
    [BLUE, BLUE_LIGHT, "#F8F8F8", RED_LIGHT, RED],
)

PROB_CMAP = LinearSegmentedColormap.from_list(
    "ncc_prob",
    ["#FFF5F0", "#FEC5B1", "#FB8A6A", "#DE2D26", "#A50F15"],
)


def mm_to_in(mm: float) -> float:
    return mm / MM_PER_INCH


def ncc_figure_size(height_mm: float, double_col: bool = True) -> tuple[float, float]:
    width_mm = NCC_DOUBLE_COL_MM if double_col else NCC_SINGLE_COL_MM
    return mm_to_in(width_mm), mm_to_in(height_mm)


def apply_ncc_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial", "DejaVu Sans"],
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "axes.labelcolor": TEXT_DARK,
            "axes.edgecolor": TEXT_DARK,
            "xtick.color": TEXT_DARK,
            "ytick.color": TEXT_DARK,
            "text.color": TEXT_DARK,
            "axes.titlecolor": TEXT_DARK,
            "axes.titlesize": 9,
            "axes.labelsize": 8.5,
            "xtick.labelsize": 7.5,
            "ytick.labelsize": 7.5,
            "legend.fontsize": 8,
            "figure.facecolor": "white",
            "savefig.facecolor": "white",
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.linewidth": 0.8,
            "grid.color": GRID_GRAY,
            "grid.linewidth": 0.6,
            "grid.linestyle": "--",
            "lines.linewidth": 1.6,
            "lines.markersize": 3.5,
            "savefig.dpi": 300,
        }
    )


def add_panel_label(ax, label: str) -> None:
    ax.text(
        0.0,
        1.02,
        label,
        transform=ax.transAxes,
        ha="left",
        va="bottom",
        fontsize=12,
        fontweight="bold",
        color=TEXT_DARK,
    )


def style_axis(ax, xgrid: bool = False, ygrid: bool = False) -> None:
    ax.tick_params(direction="out", length=3, width=0.8, colors=TEXT_DARK)
    if xgrid or ygrid:
        ax.grid(True, axis="x" if xgrid and not ygrid else "y" if ygrid and not xgrid else "both")


def add_legend(ax, **kwargs) -> None:
    leg = ax.legend(frameon=True, **kwargs)
    if leg is not None:
        leg.get_frame().set_edgecolor(LEGEND_EDGE)
        leg.get_frame().set_linewidth(0.8)
        leg.get_frame().set_facecolor("white")


def shaded_interval(ax, x, low, high, color: str, alpha: float = 0.22) -> None:
    ax.fill_between(x, low, high, color=color, alpha=alpha, linewidth=0)


def trend_line(x, y) -> tuple[np.ndarray, np.ndarray]:
    x_arr = np.asarray(x, dtype=float)
    y_arr = np.asarray(y, dtype=float)
    mask = np.isfinite(x_arr) & np.isfinite(y_arr)
    coef = np.polyfit(x_arr[mask], y_arr[mask], 1)
    return x_arr[mask], coef[0] * x_arr[mask] + coef[1]


def save_png_pdf(fig, png_path: Path, pdf_path: Path) -> None:
    png_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(png_path, dpi=300, bbox_inches="tight")
    fig.savefig(pdf_path, bbox_inches="tight")


def padded_extent(bounds, pad_x_frac: float = 0.018, pad_y_frac: float = 0.050) -> tuple[float, float, float, float]:
    minx, miny, maxx, maxy = bounds
    pad_x = (maxx - minx) * pad_x_frac
    pad_y = (maxy - miny) * pad_y_frac
    return minx - pad_x, maxx + pad_x, miny - pad_y, maxy + pad_y


def load_map_boundaries(extent, province_names=None):
    target_crs = CRS.from_proj4(TARGET_CRS_PROJ4)
    clip = gpd.GeoDataFrame(geometry=[box(extent[0], extent[2], extent[1], extent[3])], crs=target_crs)

    boundary = gpd.read_file(STUDY_BOUNDARY).set_crs(target_crs, allow_override=True)
    boundary = gpd.clip(boundary, clip)

    names = ADMIN_PROVINCES if province_names is None else province_names
    adm0 = gpd.read_file(ADMIN_GPKG, layer="ADM_ADM_0")
    adm0 = adm0[adm0["GID_0"] == "CHN"].to_crs(target_crs)
    adm1 = gpd.read_file(ADMIN_GPKG, layer="ADM_ADM_1")
    adm1 = adm1[(adm1["GID_0"] == "CHN") & (adm1["NAME_1"].isin(names))].to_crs(target_crs)

    adm0 = gpd.clip(adm0, clip)
    adm1 = gpd.clip(adm1, clip)
    return target_crs, boundary, adm0, adm1


def add_map_graticule(ax, extent, target_crs, show_labels: bool = True) -> None:
    lon_ticks = np.arange(80, 126, 15)
    lat_ticks = np.arange(35, 56, 5)
    lines = []
    for lon in lon_ticks:
        lines.append(gpd.GeoSeries([LineString([(lon, 30), (lon, 60)])], crs="EPSG:4326").to_crs(target_crs).iloc[0])
    for lat in lat_ticks:
        lines.append(gpd.GeoSeries([LineString([(65, lat), (130, lat)])], crs="EPSG:4326").to_crs(target_crs).iloc[0])
    grid = gpd.GeoDataFrame(geometry=lines, crs=target_crs)
    grid.plot(ax=ax, color="#FFFFFF", linewidth=0.30, linestyle=(0, (3, 3)), alpha=0.80, zorder=3)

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
    if show_labels:
        ax.set_xticks(xticks)
        ax.set_xticklabels(xticklabels, fontsize=5.8)
        ax.set_yticks(yticks)
        ax.set_yticklabels(yticklabels, fontsize=5.8)
        ax.tick_params(axis="both", which="major", direction="in", length=2.4, width=0.6, pad=1.4)
    else:
        ax.set_xticks([])
        ax.set_yticks([])


def add_map_scale_bar(ax, extent, length: int = 500_000) -> None:
    x0 = extent[0] + (extent[1] - extent[0]) * 0.075
    y0 = extent[2] + (extent[3] - extent[2]) * 0.155
    ax.plot([x0, x0 + length], [y0, y0], color=TEXT_DARK, linewidth=0.9, solid_capstyle="butt", zorder=12)
    tick_h = (extent[3] - extent[2]) * 0.020
    ax.plot([x0, x0], [y0 - tick_h, y0 + tick_h], color=TEXT_DARK, linewidth=0.8, zorder=12)
    ax.plot([x0 + length, x0 + length], [y0 - tick_h, y0 + tick_h], color=TEXT_DARK, linewidth=0.8, zorder=12)
    ax.text(
        x0 + length / 2,
        y0 + tick_h * 1.35,
        f"{int(length / 1000)} km",
        ha="center",
        va="bottom",
        fontsize=5.8,
        color=TEXT_DARK,
        bbox=dict(facecolor="white", edgecolor="none", alpha=0.65, pad=0.4),
        zorder=13,
    )


def style_map_axis(
    ax,
    extent,
    target_crs,
    boundary,
    adm0,
    adm1,
    scale_length: int | None = 500_000,
    show_graticule_labels: bool = True,
) -> None:
    add_map_graticule(ax, extent, target_crs, show_labels=show_graticule_labels)
    adm1.boundary.plot(ax=ax, color="#4B4B4B", linewidth=0.30, zorder=8)
    adm0.boundary.plot(ax=ax, color="#111111", linewidth=0.45, zorder=9)
    boundary.boundary.plot(ax=ax, color="#111111", linewidth=0.65, zorder=10)
    if scale_length is not None:
        add_map_scale_bar(ax, extent, length=scale_length)
    ax.set_xlim(extent[0], extent[1])
    ax.set_ylim(extent[2], extent[3])
    ax.set_aspect("equal")
    for spine in ax.spines.values():
        spine.set_visible(True)
        spine.set_color(TEXT_DARK)
        spine.set_linewidth(0.75)
