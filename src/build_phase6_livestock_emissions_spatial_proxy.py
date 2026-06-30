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
PROVINCES = {
    150000: "Nei Mongol",
    620000: "Gansu",
    630000: "Qinghai",
    650000: "Xinjiang Uygur",
}
ANIMAL_RASTER = {
    "beef_cattle": "cattle",
    "sheep": "sheep",
    "goat": "goat",
}
EDGAR_GWP_AR6 = {
    "CH4": 27.2,
    "N2O": 273.0,
}

LIVESTOCK_DIR = ROOT / "data_processed" / "livestock"
EMISSION_DIR = ROOT / "data_processed" / "emissions"
OUT_DIR = EMISSION_DIR / "spatial_livestock_emissions"
CHECK_DIR = ROOT / "outputs" / "checks"
GRASS_DIR = (
    ROOT
    / "data_interim"
    / "landcover"
    / "mcd12q1_grassland_1km_epsg6933"
    / "main_lc_type1_grass"
    / "fraction"
)
NODATA = -9999.0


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


def write_float(path: Path, arr: np.ndarray, profile: dict) -> None:
    out_profile = profile.copy()
    out_profile.update(dtype="float32", nodata=NODATA, compress="deflate", predictor=2, count=1)
    out = np.where(np.isfinite(arr), arr, NODATA).astype("float32")
    path.parent.mkdir(parents=True, exist_ok=True)
    with rasterio.open(path, "w", **out_profile) as dst:
        dst.write(out, 1)


def grass_fraction(year: int) -> np.ndarray:
    path = GRASS_DIR / f"mcd12q1_main_lc_type1_grass_fraction_{year}_epsg6933_1km.tif"
    return read_float(path)[0]


def edgar_compare(calc: pd.DataFrame, spatial_summary: pd.DataFrame) -> pd.DataFrame:
    edgar_path = EMISSION_DIR / "edgar_agriculture_validation_2001_2024.csv"
    if not edgar_path.exists():
        return pd.DataFrame()
    edgar = pd.read_csv(edgar_path)
    edgar["edgar_tCO2e_yr"] = edgar["emission_tonnes_substance"] * edgar["substance"].map(EDGAR_GWP_AR6)
    edgar_core = edgar[edgar["netc_use"] == "core_validation"].copy()
    edgar_core_total = edgar_core.groupby("year", as_index=False).agg(edgar_core_tCO2e_yr=("edgar_tCO2e_yr", "sum"))
    edgar_boundary_total = edgar.groupby("year", as_index=False).agg(edgar_core_plus_boundary_tCO2e_yr=("edgar_tCO2e_yr", "sum"))
    own_total = calc.groupby("year", as_index=False).agg(
        clivestock_input_tCO2e_yr=("emission_tCO2e_yr", "sum"),
        clivestock_input_t_CH4_yr=("emission_t_gas_yr", lambda s: s[calc.loc[s.index, "gas"].eq("CH4")].sum()),
        clivestock_input_t_N2O_yr=("emission_t_gas_yr", lambda s: s[calc.loc[s.index, "gas"].eq("N2O")].sum()),
    )
    out = own_total.merge(spatial_summary[["year", "raster_total_tCO2e_yr"]], on="year", how="left")
    out = out.merge(edgar_core_total, on="year", how="left").merge(edgar_boundary_total, on="year", how="left")
    out["own_to_edgar_core_ratio"] = out["clivestock_input_tCO2e_yr"] / out["edgar_core_tCO2e_yr"]
    out["own_to_edgar_core_plus_boundary_ratio"] = (
        out["clivestock_input_tCO2e_yr"] / out["edgar_core_plus_boundary_tCO2e_yr"]
    )
    return out


def correlation_summary(compare: pd.DataFrame) -> dict[str, float]:
    if compare.empty:
        return {"edgar_core_pearson_r": np.nan, "edgar_core_mean_ratio": np.nan}
    valid = compare[["clivestock_input_tCO2e_yr", "edgar_core_tCO2e_yr"]].dropna()
    if len(valid) < 2:
        corr = np.nan
    else:
        corr = float(valid["clivestock_input_tCO2e_yr"].corr(valid["edgar_core_tCO2e_yr"]))
    return {
        "edgar_core_pearson_r": corr,
        "edgar_core_mean_ratio": float(compare["own_to_edgar_core_ratio"].mean()),
        "edgar_core_plus_boundary_mean_ratio": float(compare["own_to_edgar_core_plus_boundary_ratio"].mean()),
    }


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    CHECK_DIR.mkdir(parents=True, exist_ok=True)

    profile, study_mask = template_profile()
    province = province_raster(profile)
    pixel_area_m2 = abs(profile["transform"].a * profile["transform"].e)
    calc = pd.read_csv(EMISSION_DIR / "livestock_emissions_province_2001_2024_main_ar6.csv")
    heads_2020 = {
        animal: read_float(LIVESTOCK_DIR / f"livestock_heads_{raster_animal}_2020_glw_downscaled.tif")[0]
        for animal, raster_animal in ANIMAL_RASTER.items()
    }

    annual_rows: list[dict[str, float | int]] = []
    allocation_rows: list[dict[str, float | int | str]] = []
    for year in YEARS:
        grass = grass_fraction(year)
        grass_area_m2 = np.where(np.isfinite(grass) & (grass > 0.05), grass * pixel_area_m2, np.nan)
        emission_kg_m2 = np.full((profile["height"], profile["width"]), np.nan, dtype="float64")
        emission_kg_total = np.zeros((profile["height"], profile["width"]), dtype="float64")
        annual = calc[calc["year"] == year].copy()

        for _, row in annual.iterrows():
            province_code = int(row["province_code"])
            animal = row["animal"]
            base = heads_2020[animal]
            domain = (
                study_mask
                & (province == province_code)
                & np.isfinite(grass_area_m2)
                & np.isfinite(base)
                & (base > 0)
            )
            weights = np.where(domain, base * grass, 0.0)
            weight_sum = float(np.nansum(weights))
            if weight_sum <= 0:
                domain = study_mask & (province == province_code) & np.isfinite(grass_area_m2)
                weights = np.where(domain, grass, 0.0)
                weight_sum = float(np.nansum(weights))
            if weight_sum <= 0:
                raise ValueError(f"No allocation weight for {province_code} {animal} {year}")
            emission_kg = float(row["emission_tCO2e_yr"]) * 1000.0
            emission_kg_total += weights / weight_sum * emission_kg
            allocation_rows.append(
                {
                    "year": year,
                    "province_code": province_code,
                    "province_name": row["province_name"],
                    "animal": animal,
                    "process": row["process"],
                    "gas": row["gas"],
                    "input_tCO2e_yr": float(row["emission_tCO2e_yr"]),
                    "allocation_weight_sum": weight_sum,
                    "allocated_pixels": int(np.sum(weights > 0)),
                }
            )

        valid_area = np.isfinite(grass_area_m2) & (grass_area_m2 > 0)
        emission_kg_m2[valid_area] = emission_kg_total[valid_area] / grass_area_m2[valid_area]
        out_path = OUT_DIR / f"livestock_emissions_total_ar6_{year}_kgCO2e_m2_grass.tif"
        write_float(out_path, emission_kg_m2, profile)
        input_total = float(annual["emission_tCO2e_yr"].sum())
        raster_total = float(np.nansum(emission_kg_m2[valid_area] * grass_area_m2[valid_area]) / 1000.0)
        annual_rows.append(
            {
                "year": year,
                "input_total_tCO2e_yr": input_total,
                "raster_total_tCO2e_yr": raster_total,
                "mass_balance_error_tCO2e_yr": raster_total - input_total,
                "grass_emission_area_km2": float(np.nansum(grass_area_m2[valid_area]) / 1e6),
                "mean_kgCO2e_m2_grass": float(np.nanmean(emission_kg_m2[valid_area])),
                "p95_kgCO2e_m2_grass": float(np.nanpercentile(emission_kg_m2[valid_area], 95)),
            }
        )

    annual_summary = pd.DataFrame(annual_rows)
    allocation_summary = pd.DataFrame(allocation_rows)
    annual_path = CHECK_DIR / "phase6_livestock_emissions_spatial_proxy_summary_2001_2024.csv"
    allocation_path = CHECK_DIR / "phase6_livestock_emissions_spatial_allocation_audit_2001_2024.csv"
    annual_summary.to_csv(annual_path, index=False, encoding="utf-8-sig")
    allocation_summary.to_csv(allocation_path, index=False, encoding="utf-8-sig")

    compare = edgar_compare(calc, annual_summary)
    compare_path = CHECK_DIR / "phase6_livestock_emissions_edgar_total_comparison_2001_2024.csv"
    compare.to_csv(compare_path, index=False, encoding="utf-8-sig")
    stats = correlation_summary(compare)
    first = annual_summary.iloc[0]
    last = annual_summary.iloc[-1]

    lines = [
        "# Phase 6.3 livestock emissions spatial proxy",
        "",
        "This spatializes annual provincial livestock CH4/N2O CO2e emissions to the 1 km grassland grid using GLW4 2020 animal-density weights, constrained to MCD12Q1 grassland fraction pixels.",
        "",
        "## Method boundary",
        "",
        "- Provincial annual totals are conserved to the AR6 accounting table.",
        "- Within each province and animal group, the 2020 GLW spatial pattern is held fixed; only annual provincial totals change.",
        "- Emissions are expressed as kgCO2e m-2 grassland yr-1 so they can be compared with Delta Cgrass and Cgrazing_loss after C-to-CO2e conversion.",
        "- EDGAR comparison here is total/time-series validation; gridded spatial correlation is still a separate validation step.",
        "",
        "## Summary",
        "",
        f"- Years: {YEARS.start}-{YEARS.stop - 1}",
        f"- 2001 raster total: {first['raster_total_tCO2e_yr'] / 1e6:.2f} MtCO2e yr-1",
        f"- 2024 raster total: {last['raster_total_tCO2e_yr'] / 1e6:.2f} MtCO2e yr-1",
        f"- Max absolute mass-balance error: {annual_summary['mass_balance_error_tCO2e_yr'].abs().max():.6f} tCO2e yr-1",
        f"- EDGAR core total Pearson r: {stats['edgar_core_pearson_r']:.3f}",
        f"- Mean own/EDGAR core total ratio: {stats['edgar_core_mean_ratio']:.3f}",
        "",
        "## Outputs",
        "",
        f"- `{OUT_DIR.relative_to(ROOT)}/livestock_emissions_total_ar6_<year>_kgCO2e_m2_grass.tif`",
        f"- `{annual_path.relative_to(ROOT)}`",
        f"- `{allocation_path.relative_to(ROOT)}`",
        f"- `{compare_path.relative_to(ROOT)}`",
    ]
    (CHECK_DIR / "phase6_livestock_emissions_spatial_proxy_report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(annual_path)
    print(compare_path)
    print(CHECK_DIR / "phase6_livestock_emissions_spatial_proxy_report.md")


if __name__ == "__main__":
    main()
