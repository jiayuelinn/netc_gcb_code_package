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

TABLE_DIR = ROOT / "outputs" / "tables"
CHECK_DIR = ROOT / "outputs" / "checks"
CSV_OUT = TABLE_DIR / "table3_regional_netc_historical_future_results.csv"
MD_OUT = TABLE_DIR / "table3_regional_netc_historical_future_results.md"
REPORT = CHECK_DIR / "phase10_table3_regional_netc_results_report.md"

CELL_AREA_M2 = 1_000_000.0
KG_TO_MT = 1e-9
DEPTHS = ["topsoil_0_30cm", "one_meter_0_100cm"]
SSPS = ["ssp126", "ssp245", "ssp370", "ssp585"]
YEARS = [2030, 2050, 2070, 2100]
FUTURE_GCM_SUMMARY = CHECK_DIR / "phase8_future_regional_netc_gcm_summary.csv"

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


def template_profile() -> dict:
    mask_path = ROOT / "data_interim" / "spatial_base" / "study_area_mask_1km_epsg6933.tif"
    with rasterio.open(mask_path) as src:
        profile = src.profile.copy()
    profile["crs"] = CRS.from_epsg(6933)
    return profile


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


def read_float(path: Path) -> np.ndarray:
    with rasterio.open(path) as src:
        arr = src.read(1).astype("float64")
        nodata = src.nodata
    if nodata is not None:
        arr[arr == nodata] = np.nan
    arr[~np.isfinite(arr)] = np.nan
    return arr


def available_future_mc_years(ssp: str, depth: str) -> list[int]:
    base = ROOT / "data_processed" / "netc" / "future_uncertainty_mc"
    years: list[int] = []
    for path in base.glob(f"future_netc_balance_{ssp}_*_{depth}_mc_q50_kgCO2e_m2.tif"):
        parts = path.name.split("_")
        for part in parts:
            if part.isdigit() and len(part) == 4:
                years.append(int(part))
                break
    return sorted(set(years))


def raster_total_mt(arr: np.ndarray, mask: np.ndarray) -> float:
    return float(np.nansum(arr[mask] * CELL_AREA_M2) * KG_TO_MT)


def raster_mean(arr: np.ndarray, mask: np.ndarray) -> float:
    if not np.any(mask):
        return np.nan
    return float(np.nanmean(arr[mask]))


def historical_rows(province: np.ndarray) -> list[dict[str, object]]:
    comp = pd.read_csv(CHECK_DIR / "phase7_dominant_factor_province_summary_2001_2024.csv")
    rows: list[dict[str, object]] = []
    for depth in DEPTHS:
        q05 = read_float(
            ROOT / f"data_processed/netc/historical_uncertainty_mc/netc_balance_{depth}_2024_mc_q05_kgCO2e_m2.tif"
        )
        q50 = read_float(
            ROOT / f"data_processed/netc/historical_uncertainty_mc/netc_balance_{depth}_2024_mc_q50_kgCO2e_m2.tif"
        )
        q95 = read_float(
            ROOT / f"data_processed/netc/historical_uncertainty_mc/netc_balance_{depth}_2024_mc_q95_kgCO2e_m2.tif"
        )
        prob = read_float(
            ROOT / f"data_processed/netc/historical_uncertainty_mc/netc_deficit_probability_{depth}_2024_mc.tif"
        )
        comp_sub = comp[(comp["year"] == 2024) & (comp["depth"] == depth)].set_index("province_code")
        for pcode, pname in PROVINCE_LABELS.items():
            mask = (province == pcode) & np.isfinite(q50)
            if not np.any(mask):
                continue
            c = comp_sub.loc[pcode]
            rows.append(
                {
                    "period": "historical",
                    "scenario": "historical",
                    "year": 2024,
                    "region_type": "province",
                    "region_code": pcode,
                    "region_name": pname,
                    "soil_depth": depth,
                    "valid_area_km2": float(mask.sum()),
                    "netc_balance_q05_MtCO2e": raster_total_mt(q05, mask),
                    "netc_balance_q50_MtCO2e": raster_total_mt(q50, mask),
                    "netc_balance_q95_MtCO2e": raster_total_mt(q95, mask),
                    "area_weighted_deficit_probability": raster_mean(prob, mask),
                    "deterministic_delta_cgrass_MtCO2e": float(c["delta_cgrass_MtCO2e"]),
                    "deterministic_cgrazing_loss_MtCO2e": float(c["cgrazing_loss_MtCO2e"]),
                    "deterministic_clivestock_MtCO2e": float(c["clivestock_MtCO2e"]),
                    "deterministic_netc_MtCO2e": float(c["netc_MtCO2e"]),
                    "dominant_driver_by_area": c["dominant_driver_by_area"],
                    "status": "historical_2024_spatial_mc_plus_deterministic_components",
                }
            )
    return rows


def future_rows(province: np.ndarray) -> list[dict[str, object]]:
    if FUTURE_GCM_SUMMARY.exists():
        gcm = pd.read_csv(FUTURE_GCM_SUMMARY)
        rows: list[dict[str, object]] = []
        for _, row in gcm.iterrows():
            rows.append(
                {
                    "period": "future",
                    "scenario": row["target_ssp"],
                    "year": int(row["year"]),
                    "region_type": row["region_type"],
                    "region_code": int(row["region_code"]),
                    "region_name": row["region_name"],
                    "soil_depth": row["soil_depth"],
                    "valid_area_km2": float(row["valid_area_km2"]),
                    "netc_balance_q05_MtCO2e": float(row["netc_balance_q05_MtCO2e"]),
                    "netc_balance_q50_MtCO2e": float(row["netc_balance_q50_MtCO2e"]),
                    "netc_balance_q95_MtCO2e": float(row["netc_balance_q95_MtCO2e"]),
                    "area_weighted_deficit_probability": float(row["deficit_probability_cross_gcm"]),
                    "deterministic_delta_cgrass_MtCO2e": np.nan,
                    "deterministic_cgrazing_loss_MtCO2e": float(row["cgrazing_loss_p50_MtCO2e"]),
                    "deterministic_clivestock_MtCO2e": float(row["clivestock_emissions_p50_MtCO2e"]),
                    "deterministic_netc_MtCO2e": float(row["netc_balance_q50_MtCO2e"]),
                    "dominant_driver_by_area": "not_classified_for_future_regional_gcm",
                    "status": "future_annual_regional_cross_gcm_from_gcm_member_climate_rf_npp_model",
                }
            )
        return rows

    rows: list[dict[str, object]] = []
    for ssp in SSPS:
        for depth in DEPTHS:
            for year in available_future_mc_years(ssp, depth):
                base = ROOT / "data_processed" / "netc" / "future_uncertainty_mc"
                q05 = read_float(base / f"future_netc_balance_{ssp}_{year}_{depth}_mc_q05_kgCO2e_m2.tif")
                q50 = read_float(base / f"future_netc_balance_{ssp}_{year}_{depth}_mc_q50_kgCO2e_m2.tif")
                q95 = read_float(base / f"future_netc_balance_{ssp}_{year}_{depth}_mc_q95_kgCO2e_m2.tif")
                prob = read_float(base / f"future_netc_deficit_probability_{ssp}_{year}_{depth}_mc.tif")
                for pcode, pname in PROVINCE_LABELS.items():
                    mask = (province == pcode) & np.isfinite(q50)
                    if not np.any(mask):
                        continue
                    rows.append(
                        {
                            "period": "future",
                            "scenario": ssp,
                            "year": year,
                            "region_type": "province",
                            "region_code": pcode,
                            "region_name": pname,
                            "soil_depth": depth,
                            "valid_area_km2": float(mask.sum()),
                            "netc_balance_q05_MtCO2e": raster_total_mt(q05, mask),
                            "netc_balance_q50_MtCO2e": raster_total_mt(q50, mask),
                            "netc_balance_q95_MtCO2e": raster_total_mt(q95, mask),
                            "area_weighted_deficit_probability": raster_mean(prob, mask),
                            "deterministic_delta_cgrass_MtCO2e": np.nan,
                            "deterministic_cgrazing_loss_MtCO2e": np.nan,
                            "deterministic_clivestock_MtCO2e": np.nan,
                            "deterministic_netc_MtCO2e": np.nan,
                            "dominant_driver_by_area": "not_classified_for_future_mc",
                            "status": "future_spatial_mc_delta_corrected_climate_screening",
                        }
                    )
    return rows


def fmt(value: float, digits: int = 1) -> str:
    if pd.isna(value):
        return "NA"
    return f"{float(value):.{digits}f}"


def markdown_summary(df: pd.DataFrame) -> str:
    focus = df[
        (df["soil_depth"] == "topsoil_0_30cm")
        & (
            ((df["period"] == "historical") & (df["year"] == 2024))
            | ((df["period"] == "future") & (df["year"] == 2100))
        )
    ].copy()
    focus["period_order"] = focus["period"].map({"historical": 0, "future": 1})
    focus["scenario"] = pd.Categorical(focus["scenario"], categories=["historical", *SSPS], ordered=True)
    focus["region_name"] = pd.Categorical(
        focus["region_name"], categories=["Study area total", *list(PROVINCE_LABELS.values())], ordered=True
    )
    focus = focus.sort_values(["period_order", "scenario", "region_name"])
    lines = [
        "| period | scenario | year | region | q50 NetC balance (MtCO2e yr-1) | q05-q95 (MtCO2e yr-1) | deficit probability | dominant/boundary |",
        "| --- | --- | ---: | --- | ---: | --- | ---: | --- |",
    ]
    for _, row in focus.iterrows():
        interval = f"{fmt(row['netc_balance_q05_MtCO2e'])} to {fmt(row['netc_balance_q95_MtCO2e'])}"
        boundary = (
            str(row["dominant_driver_by_area"])
            if row["period"] == "historical"
            else "future MC screening, no dominant-driver class"
        )
        lines.append(
            "| "
            + " | ".join(
                [
                    str(row["period"]),
                    str(row["scenario"]),
                    str(int(row["year"])),
                    str(row["region_name"]),
                    fmt(row["netc_balance_q50_MtCO2e"]),
                    interval,
                    fmt(row["area_weighted_deficit_probability"], 3),
                    boundary,
                ]
            )
            + " |"
        )
    return "\n".join(lines)


def main() -> None:
    TABLE_DIR.mkdir(parents=True, exist_ok=True)
    CHECK_DIR.mkdir(parents=True, exist_ok=True)
    province = province_raster(template_profile())

    df = pd.DataFrame(historical_rows(province) + future_rows(province))
    df["_period_order"] = df["period"].map({"historical": 0, "future": 1}).fillna(9)
    df = df.sort_values(["_period_order", "scenario", "year", "soil_depth", "region_type", "region_code"]).drop(
        columns=["_period_order"]
    ).reset_index(drop=True)
    df.insert(0, "table_row", range(1, len(df) + 1))
    df.to_csv(CSV_OUT, index=False, encoding="utf-8-sig")

    topsoil = df[df["soil_depth"] == "topsoil_0_30cm"]
    hist = topsoil[(topsoil["period"] == "historical") & (topsoil["year"] == 2024)]
    future_2100 = topsoil[(topsoil["period"] == "future") & (topsoil["year"] == 2100)]
    most_negative = future_2100.loc[future_2100["netc_balance_q50_MtCO2e"].idxmin()]

    md = [
        "# Table 3. Regional historical and future NetC results",
        "",
        "NetC balance is defined as H1 grassland carbon gain minus H2 grazing soil-carbon loss and H3 livestock CH4/N2O emissions. Negative values indicate carbon deficit. The CSV contains all province x depth x historical/future rows; the preview below shows the manuscript-focused topsoil rows for 2024 and 2100.",
        "",
        markdown_summary(df),
        "",
        "Note: this draft closes the province-level table. Ecoregion/grassland-type grouping is not yet included because no final, project-ready ecoregion raster has been locked in the reproducible pipeline.",
    ]
    MD_OUT.write_text("\n".join(md) + "\n", encoding="utf-8")

    report = [
        "# Phase 10 Table 3 Regional NetC Results Report",
        "",
        f"Rows written: {len(df)}",
        f"Historical province rows: {len(df[df['period'] == 'historical'])}",
        f"Future province rows: {len(df[df['period'] == 'future'])}",
        "",
        "Key diagnostics:",
        f"- Historical 2024 topsoil q50 province NetC range: {fmt(hist['netc_balance_q50_MtCO2e'].min())} to {fmt(hist['netc_balance_q50_MtCO2e'].max())} MtCO2e yr-1.",
        f"- Future 2100 topsoil most negative q50 row: {most_negative['scenario']} / {most_negative['region_name']} = {fmt(most_negative['netc_balance_q50_MtCO2e'])} MtCO2e yr-1.",
        f"- Future 2100 topsoil province deficit-probability range: {fmt(future_2100['area_weighted_deficit_probability'].min(), 3)} to {fmt(future_2100['area_weighted_deficit_probability'].max(), 3)}.",
        "",
        "Mainline interpretation:",
        "- The province-level table carries the fixed storyline into regional reporting: greening/productivity is not reported alone, but only as part of NetC balance with H2 and H3 offsets.",
        "- Historical component columns show the deterministic H1/H2/H3 decomposition; future rows use spatial MC q05/q50/q95 and deficit probability because final future components remain screening proxies.",
        "",
        "Boundary:",
        "- Future rows now use historical-CMIP6/ERA5-Land delta-corrected climate inputs where available, but remain SSP screening results because fBNPP, grazing response, emission factors, and future livestock spatial allocation are still working-prior components.",
        "- Ecoregion/grassland-type rows are not produced in this round because the project does not yet have a locked reproducible ecological-zone layer.",
        "",
        "Outputs:",
        f"- `{CSV_OUT.relative_to(ROOT)}`",
        f"- `{MD_OUT.relative_to(ROOT)}`",
    ]
    REPORT.write_text("\n".join(report) + "\n", encoding="utf-8")

    print(CSV_OUT)
    print(MD_OUT)
    print(REPORT)


if __name__ == "__main__":
    main()
