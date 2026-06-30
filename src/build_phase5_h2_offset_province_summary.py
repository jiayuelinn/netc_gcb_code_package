from __future__ import annotations

import os
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
import rasterio
import rasterio.features


ROOT = Path(__file__).resolve().parents[1]
ASCII_ROOT = Path(os.environ.get("NETC_ASCII_ROOT", ROOT))
READ_ROOT = ASCII_ROOT if ASCII_ROOT.exists() else ROOT

PROJ_DATA = ROOT / ".python_packages" / "rasterio" / "proj_data"
if PROJ_DATA.exists():
    os.environ.setdefault("PROJ_LIB", str(PROJ_DATA))
    os.environ.setdefault("PROJ_DATA", str(PROJ_DATA))

PROVINCES = {
    150000: "Inner Mongolia",
    620000: "Gansu",
    630000: "Qinghai",
    650000: "Xinjiang",
}
GADM_NAMES = {
    150000: "Nei Mongol",
    620000: "Gansu",
    630000: "Qinghai",
    650000: "Xinjiang Uygur",
}

DELTA_DIR = ROOT / "data_processed" / "grass_carbon" / "full_raster_delta_cgrass_proxy"
LOSS_DIR = ROOT / "data_processed" / "grazing_loss" / "historical_empirical"
GRASS_DIR = (
    ROOT
    / "data_interim"
    / "landcover"
    / "mcd12q1_grassland_1km_epsg6933"
    / "main_lc_type1_grass"
    / "fraction"
)
CHECK_DIR = ROOT / "outputs" / "checks"
OUT_CSV = CHECK_DIR / "phase5_h2_offset_province_summary_2001_2024.csv"
REPORT_PATH = CHECK_DIR / "phase5_h2_offset_province_summary_report.md"

DEPTHS = {
    "topsoil_0_30cm": "cgrazing_loss_topsoil_0_30cm_{year}_empirical_class_mean_kgC_m2.tif",
    "one_meter_0_100cm": "cgrazing_loss_one_meter_0_100cm_{year}_empirical_class_mean_kgC_m2.tif",
}


def read_float(path: Path) -> tuple[np.ndarray, dict]:
    with rasterio.open(path) as src:
        arr = src.read(1).astype("float32")
        profile = src.profile.copy()
        nodata = src.nodata
    if nodata is not None:
        arr[arr == nodata] = np.nan
    arr[~np.isfinite(arr)] = np.nan
    return arr, profile


def province_raster(profile: dict) -> np.ndarray:
    gpkg = READ_ROOT / "data_raw" / "admin_boundaries" / "gadm41_CHN.gpkg"
    gdf = gpd.read_file(gpkg, layer="ADM_ADM_1")
    code_by_gadm = {v: k for k, v in GADM_NAMES.items()}
    gdf = gdf[gdf["NAME_1"].isin(code_by_gadm)].to_crs(profile["crs"])
    shapes = [(geom, code_by_gadm[name]) for geom, name in zip(gdf.geometry, gdf["NAME_1"])]
    return rasterio.features.rasterize(
        shapes,
        out_shape=(profile["height"], profile["width"]),
        transform=profile["transform"],
        fill=0,
        dtype="int32",
    )


def delta_path(year: int) -> Path:
    return DELTA_DIR / f"delta_cgrass_dynamic_fbnpp_proxy_{year}_kgC_m2.tif"


def grass_path(year: int) -> Path:
    return GRASS_DIR / f"mcd12q1_main_lc_type1_grass_fraction_{year}_epsg6933_1km.tif"


def loss_path(depth: str, year: int) -> Path:
    return LOSS_DIR / DEPTHS[depth].format(year=year)


def main() -> None:
    CHECK_DIR.mkdir(parents=True, exist_ok=True)
    _, template_profile = read_float(delta_path(2001))
    provinces = province_raster(template_profile)
    pixel_area_m2 = abs(template_profile["transform"].a * template_profile["transform"].e)
    rows = []

    for year in range(2001, 2025):
        delta, _ = read_float(delta_path(year))
        grass, _ = read_float(grass_path(year))
        area_m2 = np.where(np.isfinite(grass) & (grass > 0), grass * pixel_area_m2, np.nan)
        for depth in DEPTHS:
            loss, _ = read_float(loss_path(depth, year))
            for code, name in PROVINCES.items():
                base = (provinces == code) & np.isfinite(area_m2)
                positive = base & np.isfinite(delta) & (delta > 0) & np.isfinite(loss)
                exceed = positive & (loss > delta)
                pos_area = np.nansum(area_m2[positive])
                pos_gain = np.nansum(delta[positive] * area_m2[positive])
                pos_loss = np.nansum(loss[positive] * area_m2[positive])
                rows.append(
                    {
                        "year": year,
                        "province_code": code,
                        "province_name": name,
                        "depth": depth,
                        "positive_delta_area_km2": float(pos_area / 1e6),
                        "exceed_area_km2": float(np.nansum(area_m2[exceed]) / 1e6),
                        "exceed_share_of_positive_delta_area": float(np.nansum(area_m2[exceed]) / pos_area)
                        if pos_area > 0
                        else np.nan,
                        "positive_delta_total_MtC": float(pos_gain / 1e9),
                        "loss_on_positive_delta_pixels_MtC": float(pos_loss / 1e9),
                        "loss_to_positive_delta_total_ratio": float(pos_loss / pos_gain) if pos_gain > 0 else np.nan,
                    }
                )

    out = pd.DataFrame(rows)
    out.to_csv(OUT_CSV, index=False, encoding="utf-8-sig")
    final = out[out["year"] == 2024].sort_values(["depth", "province_code"])
    lines = [
        "# Phase 5.4 H2 offset province summary",
        "",
        "This summarizes the spatial H2 offset proxy by province. It uses only pixels with positive dynamic-fBNPP Delta Cgrass proxy.",
        "",
        "## 2024 province screening",
        "",
        "| depth | province | exceed share | loss/gain ratio |",
        "|---|---|---:|---:|",
    ]
    for _, row in final.iterrows():
        lines.append(
            f"| {row['depth']} | {row['province_name']} | {row['exceed_share_of_positive_delta_area']:.3f} | {row['loss_to_positive_delta_total_ratio']:.2f} |"
        )
    lines.extend(
        [
            "",
            "## Outputs",
            "",
            f"- `{OUT_CSV.relative_to(ROOT)}`",
            "",
            "## Guardrail",
            "",
            "This is a province-level screening of empirical H2 loss against H1 proxy gain. It does not include ecoregion grouping, H3 livestock emissions, or uncertainty intervals.",
        ]
    )
    REPORT_PATH.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(OUT_CSV)
    print(REPORT_PATH)


if __name__ == "__main__":
    main()
