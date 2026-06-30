from __future__ import annotations

import os
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
import rasterio
import rasterio.features
from rasterio.crs import CRS


ROOT = Path(__file__).resolve().parents[1]
ASCII_ROOT = Path(os.environ.get("NETC_ASCII_ROOT", ROOT))
READ_ROOT = ASCII_ROOT if ASCII_ROOT.exists() else ROOT

PROJ_DATA = ROOT / ".python_packages" / "rasterio" / "proj_data"
if PROJ_DATA.exists():
    os.environ.setdefault("PROJ_LIB", str(PROJ_DATA))
    os.environ.setdefault("PROJ_DATA", str(PROJ_DATA))

YEARS = range(2001, 2025)
C_TO_CO2 = 44.0 / 12.0
NEAR_BALANCE_THRESHOLD_KGCO2E_M2 = 0.01
NODATA_BYTE = 255

PROVINCES = {
    150000: "Nei Mongol",
    620000: "Gansu",
    630000: "Qinghai",
    650000: "Xinjiang Uygur",
}
PROVINCE_LABELS = {
    150000: "Inner Mongolia west",
    620000: "Gansu",
    630000: "Qinghai",
    650000: "Xinjiang",
}
DRIVER_CLASSES = {
    1: "h1_sink_surplus",
    2: "near_balance",
    3: "productivity_area_no_gain_deficit",
    4: "grazing_loss_dominant_deficit",
    5: "livestock_emission_dominant_deficit",
}

DELTA_DIR = ROOT / "data_processed" / "grass_carbon" / "full_raster_delta_cgrass_proxy"
LOSS_DIR = ROOT / "data_processed" / "grazing_loss" / "historical_empirical"
EMISSION_DIR = ROOT / "data_processed" / "emissions" / "spatial_livestock_emissions"
OUT_DIR = ROOT / "data_processed" / "netc" / "dominant_factor_proxy"
CHECK_DIR = ROOT / "outputs" / "checks"
GRASS_DIR = (
    ROOT
    / "data_interim"
    / "landcover"
    / "mcd12q1_grassland_1km_epsg6933"
    / "main_lc_type1_grass"
    / "fraction"
)
DEPTHS = {
    "topsoil_0_30cm": "cgrazing_loss_topsoil_0_30cm_{year}_empirical_class_mean_kgC_m2.tif",
    "one_meter_0_100cm": "cgrazing_loss_one_meter_0_100cm_{year}_empirical_class_mean_kgC_m2.tif",
}


def template_profile() -> tuple[dict, np.ndarray]:
    mask_path = ROOT / "data_interim" / "spatial_base" / "study_area_mask_1km_epsg6933.tif"
    with rasterio.open(mask_path) as src:
        profile = src.profile.copy()
        mask = src.read(1) > 0
    profile["crs"] = CRS.from_epsg(6933)
    return profile, mask


def province_raster(profile: dict) -> np.ndarray:
    gpkg = READ_ROOT / "data_raw" / "admin_boundaries" / "gadm41_CHN.gpkg"
    gdf = gpd.read_file(gpkg, layer="ADM_ADM_1")
    gdf = gdf[gdf["GID_1"].str.startswith("CHN")].copy()
    gdf = gdf[gdf["NAME_1"].isin(PROVINCES.values())].to_crs(profile["crs"])
    code_by_name = {v: k for k, v in PROVINCES.items()}
    shapes = [(geom, code_by_name[name]) for geom, name in zip(gdf.geometry, gdf["NAME_1"])]
    return rasterio.features.rasterize(
        shapes,
        out_shape=(profile["height"], profile["width"]),
        transform=profile["transform"],
        fill=0,
        dtype="int32",
        all_touched=True,
    )


def read_float(path: Path) -> tuple[np.ndarray, dict]:
    with rasterio.open(path) as src:
        arr = src.read(1).astype("float64")
        profile = src.profile.copy()
        nodata = src.nodata
    if nodata is not None:
        arr[arr == nodata] = np.nan
    arr[~np.isfinite(arr)] = np.nan
    return arr, profile


def write_byte(path: Path, arr: np.ndarray, profile: dict) -> None:
    out_profile = profile.copy()
    out_profile.update(dtype="uint8", nodata=NODATA_BYTE, compress="deflate", count=1)
    out = np.where(np.isfinite(arr), arr, NODATA_BYTE).astype("uint8")
    path.parent.mkdir(parents=True, exist_ok=True)
    with rasterio.open(path, "w", **out_profile) as dst:
        dst.write(out, 1)


def classify_driver(delta_co2e: np.ndarray, loss_co2e: np.ndarray, emission: np.ndarray, valid: np.ndarray) -> np.ndarray:
    netc = delta_co2e - loss_co2e - emission
    out = np.full(delta_co2e.shape, np.nan, dtype="float64")
    out[valid & (netc > NEAR_BALANCE_THRESHOLD_KGCO2E_M2)] = 1
    out[valid & (np.abs(netc) <= NEAR_BALANCE_THRESHOLD_KGCO2E_M2)] = 2
    deficit = valid & (netc < -NEAR_BALANCE_THRESHOLD_KGCO2E_M2)
    out[deficit & (delta_co2e <= 0)] = 3
    offset_deficit = deficit & (delta_co2e > 0)
    out[offset_deficit & (loss_co2e >= emission)] = 4
    out[offset_deficit & (emission > loss_co2e)] = 5
    return out


def area_sum(area_m2: np.ndarray, mask: np.ndarray) -> float:
    return float(np.nansum(area_m2[mask]) / 1e6)


def component_total(component: np.ndarray, area_m2: np.ndarray, mask: np.ndarray) -> float:
    return float(np.nansum(component[mask] * area_m2[mask]) / 1e9)


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    CHECK_DIR.mkdir(parents=True, exist_ok=True)
    profile, study_mask = template_profile()
    province = province_raster(profile)

    area_rows: list[dict[str, float | int | str]] = []
    province_rows: list[dict[str, float | int | str]] = []
    component_rows: list[dict[str, float | int | str]] = []

    for year in YEARS:
        delta, profile = read_float(DELTA_DIR / f"delta_cgrass_dynamic_fbnpp_proxy_{year}_kgC_m2.tif")
        emission, _ = read_float(EMISSION_DIR / f"livestock_emissions_total_ar6_{year}_kgCO2e_m2_grass.tif")
        grass, _ = read_float(GRASS_DIR / f"mcd12q1_main_lc_type1_grass_fraction_{year}_epsg6933_1km.tif")
        pixel_area_m2 = abs(profile["transform"].a * profile["transform"].e)
        area_m2 = np.where(study_mask & np.isfinite(grass) & (grass > 0), grass * pixel_area_m2, np.nan)
        delta_co2e = delta * C_TO_CO2

        for depth, loss_name in DEPTHS.items():
            loss, _ = read_float(LOSS_DIR / loss_name.format(year=year))
            loss_co2e = loss * C_TO_CO2
            valid = np.isfinite(area_m2) & np.isfinite(delta_co2e) & np.isfinite(loss_co2e) & np.isfinite(emission)
            driver = classify_driver(delta_co2e, loss_co2e, emission, valid)
            write_byte(OUT_DIR / f"netc_dominant_factor_{depth}_{year}_dynamic_proxy.tif", driver, profile)

            for class_id, class_name in DRIVER_CLASSES.items():
                mask = valid & (driver == class_id)
                area_rows.append(
                    {
                        "year": year,
                        "depth": depth,
                        "driver_class_id": class_id,
                        "driver_class": class_name,
                        "area_km2": area_sum(area_m2, mask),
                        "area_share": area_sum(area_m2, mask) / area_sum(area_m2, valid) if area_sum(area_m2, valid) > 0 else np.nan,
                    }
                )

            for pcode, pname in PROVINCE_LABELS.items():
                pmask = valid & (province == pcode)
                if not np.any(pmask):
                    continue
                totals = {
                    "delta_cgrass_MtCO2e": component_total(delta_co2e, area_m2, pmask),
                    "cgrazing_loss_MtCO2e": component_total(loss_co2e, area_m2, pmask),
                    "clivestock_MtCO2e": component_total(emission, area_m2, pmask),
                    "netc_MtCO2e": component_total(delta_co2e - loss_co2e - emission, area_m2, pmask),
                }
                shares = {}
                max_area = -1.0
                max_class = ""
                for class_id, class_name in DRIVER_CLASSES.items():
                    class_area = area_sum(area_m2, pmask & (driver == class_id))
                    shares[f"{class_name}_area_km2"] = class_area
                    if class_area > max_area:
                        max_area = class_area
                        max_class = class_name
                province_rows.append(
                    {
                        "year": year,
                        "depth": depth,
                        "province_code": pcode,
                        "province_name": pname,
                        "dominant_driver_by_area": max_class,
                        "valid_area_km2": area_sum(area_m2, pmask),
                        **totals,
                        **shares,
                    }
                )

            component_rows.append(
                {
                    "year": year,
                    "depth": depth,
                    "valid_area_km2": area_sum(area_m2, valid),
                    "delta_cgrass_MtCO2e": component_total(delta_co2e, area_m2, valid),
                    "cgrazing_loss_MtCO2e": component_total(loss_co2e, area_m2, valid),
                    "clivestock_MtCO2e": component_total(emission, area_m2, valid),
                    "netc_MtCO2e": component_total(delta_co2e - loss_co2e - emission, area_m2, valid),
                    "h1_positive_area_km2": area_sum(area_m2, valid & (delta_co2e > 0)),
                    "h1_no_gain_area_km2": area_sum(area_m2, valid & (delta_co2e <= 0)),
                }
            )

    area_summary = pd.DataFrame(area_rows)
    province_summary = pd.DataFrame(province_rows)
    component_summary = pd.DataFrame(component_rows)
    area_path = CHECK_DIR / "phase7_dominant_factor_area_summary_2001_2024.csv"
    province_path = CHECK_DIR / "phase7_dominant_factor_province_summary_2001_2024.csv"
    component_path = CHECK_DIR / "phase7_netc_component_accounting_2001_2024.csv"
    area_summary.to_csv(area_path, index=False, encoding="utf-8-sig")
    province_summary.to_csv(province_path, index=False, encoding="utf-8-sig")
    component_summary.to_csv(component_path, index=False, encoding="utf-8-sig")

    latest_area = area_summary[(area_summary["year"] == 2024) & (area_summary["depth"] == "topsoil_0_30cm")]
    latest_province = province_summary[(province_summary["year"] == 2024) & (province_summary["depth"] == "topsoil_0_30cm")]
    def area_share(class_name: str) -> float:
        row = latest_area[latest_area["driver_class"] == class_name]
        return float(row["area_share"].iloc[0]) if len(row) else np.nan

    province_lines = [
        f"- {row['province_name']}: {row['dominant_driver_by_area']}"
        for _, row in latest_province.sort_values("province_code").iterrows()
    ]
    lines = [
        "# Phase 7.2 dominant factor proxy",
        "",
        "This classifies each historical NetC pixel by the component that explains its current balance state.",
        "",
        "## Class rule",
        "",
        "- `h1_sink_surplus`: Delta Cgrass remains larger than grazing loss plus livestock emissions.",
        "- `near_balance`: absolute NetC is within 0.01 kgCO2e m-2.",
        "- `productivity_area_no_gain_deficit`: Delta Cgrass is non-positive, so the H1 gain side is absent or negative.",
        "- `grazing_loss_dominant_deficit`: positive H1 gain exists, but grazing SOC loss is the larger offset term.",
        "- `livestock_emission_dominant_deficit`: positive H1 gain exists, but livestock CH4/N2O emissions exceed grazing SOC loss.",
        "",
        "## 2024 topsoil result",
        "",
        f"- Grazing-loss dominant deficit share: {area_share('grazing_loss_dominant_deficit'):.3f}",
        f"- Livestock-emission dominant deficit share: {area_share('livestock_emission_dominant_deficit'):.5f}",
        f"- H1 no-gain deficit share: {area_share('productivity_area_no_gain_deficit'):.3f}",
        f"- H1 sink surplus share: {area_share('h1_sink_surplus'):.3f}",
        "",
        "## 2024 province dominant driver",
        "",
        *province_lines,
        "",
        "## Outputs",
        "",
        f"- `{OUT_DIR.relative_to(ROOT)}/netc_dominant_factor_<depth>_<year>_dynamic_proxy.tif`",
        f"- `{area_path.relative_to(ROOT)}`",
        f"- `{province_path.relative_to(ROOT)}`",
        f"- `{component_path.relative_to(ROOT)}`",
        "",
        "## Guardrail",
        "",
        "This is component accounting, not SHAP. It is preferable at this stage because NetC is an explicit additive balance, while RF SHAP would explain the NPP emulator rather than the final offset mechanism.",
    ]
    report_path = CHECK_DIR / "phase7_dominant_factor_proxy_report.md"
    report_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(area_path)
    print(province_path)
    print(report_path)


if __name__ == "__main__":
    main()
