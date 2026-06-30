"""Build Phase 10 Figure 1: study-area context panels."""

from __future__ import annotations

import json
import shutil
import tempfile
import zipfile
from pathlib import Path

import geopandas as gpd
import matplotlib.lines as mlines
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
import rasterio
import requests
import xarray as xr
from mpl_toolkits.axes_grid1 import make_axes_locatable
from pyproj import Transformer
from matplotlib.colors import LinearSegmentedColormap
from rasterio.crs import CRS
from rasterio.enums import Resampling
from rasterio.transform import from_bounds
from rasterio.warp import reproject
from shapely.geometry import LineString, box

from plot_style_ncc import (
    BLUE,
    LEGEND_EDGE,
    NCC_DOUBLE_COL_MM,
    TEXT_DARK,
    add_panel_label,
    apply_ncc_style,
    mm_to_in,
    save_png_pdf,
)


ROOT = Path(__file__).resolve().parents[1]
FIG_DIR = ROOT / "outputs" / "figures"
CHECK_DIR = ROOT / "outputs" / "checks"
RAW_DIR = ROOT / "data_raw"

STUDY_MASK = ROOT / "data_interim" / "spatial_base" / "study_area_mask_1km_epsg6933.tif"
STUDY_BOUNDARY = ROOT / "data_interim" / "spatial_base" / "study_area_boundary_epsg6933.geojson"
SPATIAL_SUMMARY = ROOT / "data_interim" / "spatial_base" / "spatial_base_summary.json"
GRASS_FRACTION = (
    ROOT
    / "data_interim"
    / "landcover"
    / "mcd12q1_grassland_1km_epsg6933"
    / "main_lc_type1_grass"
    / "fraction"
    / "mcd12q1_main_lc_type1_grass_fraction_2024_epsg6933_1km.tif"
)
CLIMATE_NC = ROOT / "data_processed" / "climate" / "era5_land_annual_growing_season_climate_2001_2024_nw_bbox.nc"
ADMIN_GPKG = RAW_DIR / "admin_boundaries" / "gadm41_CHN.gpkg"
DEM_DIR = RAW_DIR / "dem"
NE_DIR = RAW_DIR / "naturalearth"
RIVERS_ZIP = NE_DIR / "ne_10m_rivers_lake_centerlines.zip"
RIVERS_URL = "https://naturalearth.s3.amazonaws.com/10m_physical/ne_10m_rivers_lake_centerlines.zip"

PNG = FIG_DIR / "figure1_study_area_map_draft.png"
PDF = FIG_DIR / "figure1_study_area_map_draft.pdf"
SVG = FIG_DIR / "figure1_study_area_map_draft.svg"
PNG_GCB = FIG_DIR / "figure1_study_area_dem_temp_precip_gcb.png"
PDF_GCB = FIG_DIR / "figure1_study_area_dem_temp_precip_gcb.pdf"
SVG_GCB = FIG_DIR / "figure1_study_area_dem_temp_precip_gcb.svg"
REPORT = CHECK_DIR / "phase10_figure1_study_area_map_report.md"

TARGET_CRS_LABEL = "EPSG:6933 / NSIDC EASE-Grid 2.0 Global"
TARGET_CRS_PROJ4 = "+proj=cea +lat_ts=30 +lon_0=0 +x_0=0 +y_0=0 +datum=WGS84 +units=m +no_defs"
TARGET_WIDTH = 1500
PROVINCES = ["Xinjiang Uygur", "Gansu", "Qinghai", "Nei Mongol"]
PROVINCE_LABELS = {
    "Xinjiang Uygur": "Xinjiang",
    "Gansu": "Gansu",
    "Qinghai": "Qinghai",
    "Nei Mongol": "Inner Mongolia",
}


DEM_CMAP = LinearSegmentedColormap.from_list(
    "ncc_brown_green_dem",
    ["#315D36", "#4E7A45", "#8FA36A", "#D8CF99", "#C2A05A", "#8C6D31"],
)
GRASS_CMAP = LinearSegmentedColormap.from_list(
    "ncc_grass_fraction",
    ["#F5F5F5", "#CFE8B0", "#79B45D", "#1B7837"],
)
TEMP_CMAP = LinearSegmentedColormap.from_list(
    "ncc_temperature",
    ["#F8F8F8", "#F4C6B8", "#DF7C66", "#A8342B"],
)
PRECIP_CMAP = LinearSegmentedColormap.from_list(
    "ncc_precipitation",
    ["#F8F8F8", "#C6DBEF", "#6BAED6", "#2171B5", "#08306B"],
)
STUDY_CMAP = LinearSegmentedColormap.from_list(
    "ncc_study_area",
    ["#F7F7F7", "#CFE8B0", "#1B7837"],
)


def read_study_grid() -> tuple[tuple[float, float, float, float], rasterio.Affine, int, int, rasterio.crs.CRS]:
    with rasterio.open(STUDY_MASK) as src:
        bounds = src.bounds
    target_crs = CRS.from_proj4(TARGET_CRS_PROJ4)
    pad_x = (bounds.right - bounds.left) * 0.035
    pad_y = (bounds.top - bounds.bottom) * 0.065
    extent = (bounds.left - pad_x, bounds.right + pad_x, bounds.bottom - pad_y, bounds.top + pad_y)
    width = TARGET_WIDTH
    height = int(round(width * (extent[3] - extent[2]) / (extent[1] - extent[0])))
    transform = from_bounds(extent[0], extent[2], extent[1], extent[3], width=width, height=height)
    return extent, transform, width, height, target_crs


def reproject_dem_mosaic(extent, transform, width: int, height: int, target_crs) -> np.ndarray:
    dem_paths = sorted(DEM_DIR.glob("*.img"))
    if not dem_paths:
        dem_paths = sorted(ROOT.glob("**/*cut.img"))
    if not dem_paths:
        raise FileNotFoundError("No DEM .img files found.")

    total = np.zeros((height, width), dtype="float64")
    count = np.zeros((height, width), dtype="float64")
    for path in dem_paths:
        with rasterio.open(path) as src:
            src_data = src.read(1).astype("float32")
            if src.nodata is not None:
                src_data = np.where(np.isclose(src_data, src.nodata), np.nan, src_data)
            dst = np.full((height, width), np.nan, dtype="float32")
            reproject(
                source=src_data,
                destination=dst,
                src_transform=src.transform,
                src_crs=src.crs,
                src_nodata=np.nan,
                dst_transform=transform,
                dst_crs=target_crs,
                dst_nodata=np.nan,
                resampling=Resampling.bilinear,
            )
            valid = np.isfinite(dst)
            total[valid] += dst[valid]
            count[valid] += 1.0
    out = np.full((height, width), np.nan, dtype="float32")
    np.divide(total, count, out=out, where=count > 0)
    return out


def reproject_grass(extent, transform, width: int, height: int, target_crs) -> np.ndarray:
    with rasterio.open(GRASS_FRACTION) as src:
        src_data = src.read(1).astype("float32")
        if src.nodata is not None:
            src_data = np.where(np.isclose(src_data, src.nodata), np.nan, src_data)
        dst = np.full((height, width), np.nan, dtype="float32")
        reproject(
            source=src_data,
            destination=dst,
            src_transform=src.transform,
            src_crs=target_crs,
            src_nodata=src.nodata,
            dst_transform=transform,
            dst_crs=target_crs,
            dst_nodata=np.nan,
            resampling=Resampling.average,
        )
    return dst


def reproject_study_mask(extent, transform, width: int, height: int, target_crs) -> np.ndarray:
    with rasterio.open(STUDY_MASK) as src:
        src_data = src.read(1).astype("float32")
        dst = np.zeros((height, width), dtype="float32")
        reproject(
            source=src_data,
            destination=dst,
            src_transform=src.transform,
            src_crs=target_crs,
            src_nodata=src.nodata,
            dst_transform=transform,
            dst_crs=target_crs,
            dst_nodata=0.0,
            resampling=Resampling.nearest,
        )
    return dst > 0.5


def open_dataset_with_ascii_fallback(path: Path) -> xr.Dataset:
    try:
        return xr.open_dataset(path, engine="netcdf4")
    except FileNotFoundError:
        tmp_dir = Path(tempfile.gettempdir()) / "energy_competition_ascii_nc"
        tmp_dir.mkdir(parents=True, exist_ok=True)
        tmp_path = tmp_dir / path.name
        if (not tmp_path.exists()) or tmp_path.stat().st_size != path.stat().st_size:
            shutil.copy2(path, tmp_path)
        return xr.open_dataset(str(tmp_path), engine="netcdf4")


def reproject_climate_mean(variable: str, extent, transform, width: int, height: int, target_crs) -> np.ndarray:
    ds = open_dataset_with_ascii_fallback(CLIMATE_NC)
    da = ds[variable].mean("year", skipna=True)
    lons = ds["longitude"].values
    lats = ds["latitude"].values
    res_lon = float(abs(lons[1] - lons[0]))
    res_lat = float(abs(lats[1] - lats[0]))
    src_transform = from_bounds(
        float(lons.min() - res_lon / 2),
        float(lats.min() - res_lat / 2),
        float(lons.max() + res_lon / 2),
        float(lats.max() + res_lat / 2),
        len(lons),
        len(lats),
    )
    dst = np.full((height, width), np.nan, dtype="float32")
    reproject(
        source=da.values.astype("float32"),
        destination=dst,
        src_transform=src_transform,
        src_crs=CRS.from_proj4("+proj=longlat +datum=WGS84 +no_defs"),
        src_nodata=np.nan,
        dst_transform=transform,
        dst_crs=target_crs,
        dst_nodata=np.nan,
        resampling=Resampling.bilinear,
    )
    return dst


def load_admin(extent, target_crs):
    adm0 = gpd.read_file(ADMIN_GPKG, layer="ADM_ADM_0")
    adm0 = adm0[adm0["GID_0"] == "CHN"].to_crs(target_crs)
    adm1 = gpd.read_file(ADMIN_GPKG, layer="ADM_ADM_1")
    adm1 = adm1[(adm1["GID_0"] == "CHN") & (adm1["NAME_1"].isin(PROVINCES))].to_crs(target_crs)
    clip = gpd.GeoDataFrame(geometry=[box(extent[0], extent[2], extent[1], extent[3])], crs=target_crs)
    adm0 = gpd.clip(adm0, clip)
    adm1 = gpd.clip(adm1, clip)
    return adm0, adm1


def ensure_rivers() -> Path:
    NE_DIR.mkdir(parents=True, exist_ok=True)
    if not RIVERS_ZIP.exists():
        response = requests.get(RIVERS_URL, timeout=60)
        response.raise_for_status()
        RIVERS_ZIP.write_bytes(response.content)
    shp_paths = list(NE_DIR.glob("ne_10m_rivers_lake_centerlines.shp"))
    if shp_paths:
        return shp_paths[0]
    with zipfile.ZipFile(RIVERS_ZIP, "r") as zf:
        zf.extractall(NE_DIR)
    return NE_DIR / "ne_10m_rivers_lake_centerlines.shp"


def load_rivers(extent, target_crs):
    try:
        rivers_path = ensure_rivers()
        rivers = gpd.read_file(rivers_path).to_crs(target_crs)
        clip = gpd.GeoDataFrame(geometry=[box(extent[0], extent[2], extent[1], extent[3])], crs=target_crs)
        rivers = gpd.clip(rivers, clip)
        if "scalerank" in rivers.columns:
            rivers = rivers[rivers["scalerank"] <= 7]
        return rivers
    except Exception as exc:
        print(f"Warning: could not load Natural Earth rivers: {exc}")
        return gpd.GeoDataFrame(geometry=[], crs=target_crs)


def add_graticule(ax, extent, adm0, target_crs):
    lon_ticks = np.arange(75, 126, 10)
    lat_ticks = np.arange(35, 56, 5)
    grid_lines = []
    labels = []
    for lon in lon_ticks:
        line = gpd.GeoSeries([LineString([(lon, 30), (lon, 60)])], crs="EPSG:4326").to_crs(target_crs)
        grid_lines.append(line.iloc[0])
        labels.append((lon, "lon"))
    for lat in lat_ticks:
        line = gpd.GeoSeries([LineString([(65, lat), (130, lat)])], crs="EPSG:4326").to_crs(target_crs)
        grid_lines.append(line.iloc[0])
        labels.append((lat, "lat"))
    grid = gpd.GeoDataFrame({"value": labels}, geometry=grid_lines, crs=target_crs)
    grid.plot(ax=ax, color="#FFFFFF", linewidth=0.45, linestyle=(0, (4, 4)), alpha=0.70, zorder=2)

    transformer = Transformer.from_crs("EPSG:4326", target_crs, always_xy=True)
    xticks = []
    xticklabels = []
    for lon in lon_ticks:
        x, _ = transformer.transform(lon, 34.5)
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
    ax.set_xticklabels(xticklabels, fontsize=7.5)
    ax.set_yticks(yticks)
    ax.set_yticklabels(yticklabels, fontsize=7.5)
    ax.tick_params(axis="both", which="major", direction="in", length=3.5, width=0.8, pad=2)


def add_scale_north(ax, extent):
    x0 = extent[0] + (extent[1] - extent[0]) * 0.055
    y0 = extent[3] - (extent[3] - extent[2]) * 0.185
    length = 500_000
    ax.plot([x0, x0 + length], [y0, y0], color=TEXT_DARK, linewidth=1.2, solid_capstyle="butt", zorder=10)
    ax.plot([x0, x0], [y0 - 18_000, y0 + 18_000], color=TEXT_DARK, linewidth=1.0, zorder=10)
    ax.plot([x0 + length, x0 + length], [y0 - 18_000, y0 + 18_000], color=TEXT_DARK, linewidth=1.0, zorder=10)
    ax.text(x0 + length / 2, y0 - 32_000, "500 km", ha="center", va="top", fontsize=7.5)

    nx = x0 + length / 2
    ny = y0 + 145_000
    arrow_h = 165_000
    arrow_w = 42_000
    north_head = mpatches.Polygon(
        [(nx, ny + arrow_h), (nx - arrow_w, ny + arrow_h * 0.35), (nx + arrow_w, ny + arrow_h * 0.35)],
        closed=True,
        facecolor=TEXT_DARK,
        edgecolor=TEXT_DARK,
        linewidth=0.8,
        zorder=10,
    )
    ax.add_patch(north_head)
    ax.plot([nx, nx], [ny, ny + arrow_h * 0.35], color=TEXT_DARK, linewidth=1.0, zorder=10)
    ax.text(nx, ny + arrow_h + 18_000, "N", ha="center", va="bottom", fontsize=9, color=TEXT_DARK, zorder=10)


def add_province_labels(ax, adm1):
    for _, row in adm1.iterrows():
        pt = row.geometry.representative_point()
        label = PROVINCE_LABELS.get(row["NAME_1"], row["NAME_1"])
        ax.text(
            pt.x,
            pt.y,
            label,
            fontsize=7.2,
            ha="center",
            va="center",
            color="#333333",
            bbox=dict(facecolor="white", edgecolor="none", alpha=0.55, pad=0.8),
            zorder=9,
        )


def style_map_axis(ax, extent, adm0, adm1, boundary, rivers, target_crs, show_labels: bool = False) -> None:
    add_graticule(ax, extent, adm0, target_crs)
    if not rivers.empty:
        rivers.plot(ax=ax, color=BLUE, linewidth=0.35, alpha=0.72, zorder=5)
    adm1.boundary.plot(ax=ax, color="#4B4B4B", linewidth=0.35, zorder=6)
    adm0.boundary.plot(ax=ax, color="#111111", linewidth=0.65, zorder=7)
    boundary.boundary.plot(ax=ax, color="#111111", linewidth=0.9, zorder=8)
    if show_labels:
        add_province_labels(ax, adm1)
    ax.set_xlim(extent[0], extent[1])
    ax.set_ylim(extent[2], extent[3])
    ax.set_aspect("equal")
    for spine in ax.spines.values():
        spine.set_visible(True)
        spine.set_color(TEXT_DARK)
        spine.set_linewidth(0.8)


def add_colorbar(fig, ax, im, label: str) -> None:
    divider = make_axes_locatable(ax)
    cax = divider.append_axes("right", size="3%", pad=0.045)
    cbar = fig.colorbar(im, cax=cax)
    cbar.set_label(label, fontsize=7.5)
    cbar.ax.tick_params(labelsize=7, length=2.5, width=0.7)
    cbar.outline.set_linewidth(0.0)


def draw_panel(
    fig,
    ax,
    data,
    extent,
    cmap,
    label: str,
    title: str,
    colorbar_label: str,
    adm0,
    adm1,
    boundary,
    rivers,
    target_crs,
    vmin=None,
    vmax=None,
    show_province_labels: bool = False,
    interpolation: str = "bilinear",
) -> None:
    masked = np.ma.masked_invalid(data)
    if vmin is None or vmax is None:
        vmin, vmax = np.nanpercentile(data, [2, 98])
    im = ax.imshow(
        masked,
        extent=extent,
        origin="upper",
        cmap=cmap,
        vmin=vmin,
        vmax=vmax,
        interpolation=interpolation,
        zorder=1,
    )
    style_map_axis(ax, extent, adm0, adm1, boundary, rivers, target_crs, show_labels=show_province_labels)
    add_panel_label(ax, label)
    ax.set_title(title, fontsize=9, pad=4)
    add_colorbar(fig, ax, im, colorbar_label)


def draw_study_area_panel(fig, ax, study_mask, extent, adm0, adm1, boundary, rivers, target_crs) -> None:
    data = np.where(study_mask, 1.0, np.nan).astype("float32")
    im = ax.imshow(
        np.ma.masked_invalid(data),
        extent=extent,
        origin="upper",
        cmap=STUDY_CMAP,
        vmin=0,
        vmax=1,
        interpolation="nearest",
        zorder=1,
    )
    style_map_axis(ax, extent, adm0, adm1, boundary, rivers, target_crs, show_labels=True)
    add_panel_label(ax, "a")
    ax.set_title("Study area", fontsize=9, pad=4)
    add_scale_north(ax, extent)


def build_figure() -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    CHECK_DIR.mkdir(parents=True, exist_ok=True)

    extent, transform, width, height, target_crs = read_study_grid()
    study_mask = reproject_study_mask(extent, transform, width, height, target_crs)
    dem = reproject_dem_mosaic(extent, transform, width, height, target_crs)
    temperature = reproject_climate_mean("t2m_degC_growing_season_mean", extent, transform, width, height, target_crs)
    precipitation = reproject_climate_mean("precip_mm_growing_season", extent, transform, width, height, target_crs)
    dem = np.where(study_mask, dem, np.nan)
    temperature = np.where(study_mask, temperature, np.nan)
    precipitation = np.where(study_mask, precipitation, np.nan)
    adm0, adm1 = load_admin(extent, target_crs)
    boundary = gpd.read_file(STUDY_BOUNDARY)
    boundary = boundary.set_crs(target_crs, allow_override=True)
    rivers = load_rivers(extent, target_crs)
    if not rivers.empty:
        rivers = gpd.clip(rivers, boundary)

    apply_ncc_style()
    fig, axs = plt.subplots(2, 2, figsize=(mm_to_in(NCC_DOUBLE_COL_MM), mm_to_in(104)))
    fig.subplots_adjust(left=0.045, right=0.965, bottom=0.075, top=0.94, wspace=0.20, hspace=0.10)

    draw_study_area_panel(
        fig,
        axs[0, 0],
        study_mask,
        extent,
        adm0,
        adm1,
        boundary,
        rivers,
        target_crs,
    )

    draw_panel(
        fig,
        axs[0, 1],
        dem,
        extent,
        DEM_CMAP,
        "b",
        "Elevation",
        "Elevation (m)",
        adm0,
        adm1,
        boundary,
        rivers,
        target_crs,
    )

    draw_panel(
        fig,
        axs[1, 0],
        temperature,
        extent,
        TEMP_CMAP,
        "c",
        "Growing-season temperature",
        "Temperature (degC)",
        adm0,
        adm1,
        boundary,
        rivers,
        target_crs,
    )

    draw_panel(
        fig,
        axs[1, 1],
        precipitation,
        extent,
        PRECIP_CMAP,
        "d",
        "Growing-season precipitation",
        "Precipitation (mm)",
        adm0,
        adm1,
        boundary,
        rivers,
        target_crs,
    )

    save_png_pdf(fig, PNG, PDF)
    fig.savefig(SVG, bbox_inches="tight")
    fig.savefig(PNG_GCB, dpi=300, bbox_inches="tight")
    shutil.copy2(PDF, PDF_GCB)
    shutil.copy2(SVG, SVG_GCB)
    plt.close(fig)

    with open(SPATIAL_SUMMARY, "r", encoding="utf-8") as f:
        summary = json.load(f)
    REPORT.write_text(
        "\n".join(
            [
                "# Phase 10 Figure 1 Study-area Map",
                "",
                "Purpose: redraw Figure 1 as four study-area context panels: study-area extent, terrain, and current climate conditions.",
                "",
                "Mapped layers:",
                f"- Panel a study area: study-area mask from `{STUDY_MASK.relative_to(ROOT)}`.",
                f"- Panel b terrain: DEM mosaic from `{DEM_DIR.relative_to(ROOT)}`.",
                f"- Panels c-d climate: 2001-2024 growing-season means from `{CLIMATE_NC.relative_to(ROOT)}`.",
                f"- Study-area boundary from `{STUDY_BOUNDARY.relative_to(ROOT)}`.",
                f"- National and province boundaries from `{ADMIN_GPKG.relative_to(ROOT)}`.",
                f"- River network from cached Natural Earth data: `{RIVERS_ZIP.relative_to(ROOT)}`.",
                "",
                "Spatial summary:",
                f"- Study-area pixels: {summary.get('study_area_pixel_count', 'NA')}.",
                f"- Target CRS: `{TARGET_CRS_LABEL}`.",
                "",
                "Outputs:",
                f"- `{PNG.relative_to(ROOT)}`",
                f"- `{PDF.relative_to(ROOT)}`",
                f"- `{SVG.relative_to(ROOT)}`",
                f"- `{PNG_GCB.relative_to(ROOT)}`",
                f"- `{PDF_GCB.relative_to(ROOT)}`",
                f"- `{SVG_GCB.relative_to(ROOT)}`",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    print(PNG)
    print(PDF)
    print(SVG)
    print(REPORT)


def main() -> None:
    build_figure()


if __name__ == "__main__":
    main()
