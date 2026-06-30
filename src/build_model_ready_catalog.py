from __future__ import annotations

import csv
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs" / "checks"


ROWS = [
    {
        "component": "historical_climate",
        "dataset": "ERA5-Land annual/growing-season climate",
        "file_pattern": "data_processed/climate/era5_land_annual_growing_season_climate_2001_2024_nw_bbox.nc",
        "temporal_coverage": "2001-2024 annual",
        "spatial_status": "native 0.1 degree WGS84 bbox; study-area mask applied in trend audit; later model harmonization to 1 km required",
        "variables": "precip_mm_year; precip_mm_growing_season; t2m_degC_year_mean; t2m_degC_growing_season_mean; ssrd_MJ_m2_year; ssrd_MJ_m2_growing_season; swvl1_m3_m3_year_mean; swvl1_m3_m3_growing_season_mean; monthly extremes",
        "working_unit": "mm yr-1; degC; MJ m-2 yr-1; m3 m-3",
        "model_role": "H1 climate trend and productivity covariates",
        "uncertainty_source": "ERA5-Land product uncertainty not yet propagated; historical trend sensitivity can compare seasonal/annual metrics",
        "readiness": "ready_for_phase4_trend; needs 1km harmonization before gridded NetC",
    },
    {
        "component": "historical_greenness",
        "dataset": "MOD13A3 grassland-masked NDVI/EVI",
        "file_pattern": "data_processed/remote_sensing/grassland_masked/mod13a3_vi/main/main_lc_type1_grass_*_{year}.tif",
        "temporal_coverage": "2001-2024 annual",
        "spatial_status": "1 km template-shape EASE-Grid; CRS string may be LOCAL_CS and must be explicitly treated as EPSG:6933",
        "variables": "NDVI/EVI annual_mean; growing_mean; growing_max",
        "working_unit": "unitless vegetation index",
        "model_role": "H1 greening evidence and productivity covariate",
        "uncertainty_source": "main vs strict QC; grassland mask sensitivity",
        "readiness": "ready_for_phase4_trend",
    },
    {
        "component": "historical_productivity",
        "dataset": "MOD17A3HGF grassland-masked NPP",
        "file_pattern": "data_processed/remote_sensing/grassland_masked/mod17_npp/valid_range/main_lc_type1_grass_*_{year}.tif",
        "temporal_coverage": "2001-2024 annual",
        "spatial_status": "1 km template-shape EASE-Grid; CRS string may be LOCAL_CS and must be explicitly treated as EPSG:6933",
        "variables": "NPP annual",
        "working_unit": "kgC m-2 yr-1 before final conversion",
        "model_role": "H1 carbon uptake baseline",
        "uncertainty_source": "NPP valid-range QC; later productivity model residuals",
        "readiness": "ready_for_phase4_trend; convert to tC km-2 yr-1 before NetC",
    },
    {
        "component": "historical_grassland_area",
        "dataset": "MCD12Q1 annual grassland fraction and binary mask",
        "file_pattern": "data_interim/landcover/mcd12q1_grassland_1km_epsg6933/{rule}/{fraction,binary}/*.tif",
        "temporal_coverage": "2001-2024 annual",
        "spatial_status": "1 km template-shape EASE-Grid",
        "variables": "grassland fraction; binary mask; area table; transition table",
        "working_unit": "fraction; km2",
        "model_role": "H1 area change and all grassland component masks",
        "uncertainty_source": "LC_Type1 main; LC_Type5 PFT; intersection; union; ESA/Dynamic World validation",
        "readiness": "ready_for_phase4_trend_and_masking",
    },
    {
        "component": "soil_carbon_baseline",
        "dataset": "SoilGrids depth aggregates",
        "file_pattern": "data_processed/soil/soilgrids_depth_aggregates_1km_epsg6933/**/*.tif",
        "temporal_coverage": "static baseline",
        "spatial_status": "1 km template-shape EASE-Grid",
        "variables": "SOC; BDOD; OCS; SCS; texture; pH; Q0.05/Q0.5/Q0.95/uncertainty layers",
        "working_unit": "property native units; SCS to be standardized to tC ha-1 or tC km-2",
        "model_role": "H2 grazing soil carbon loss baseline and uncertainty",
        "uncertainty_source": "SoilGrids quantiles and uncertainty layers",
        "readiness": "ready_for_phase5_after_unit_lock",
    },
    {
        "component": "livestock_activity_history",
        "dataset": "Province livestock inventory panel",
        "file_pattern": "data_processed/livestock/livestock_inventory_province_2001_2024_interim.csv",
        "temporal_coverage": "2001-2024 annual",
        "spatial_status": "province table; spatialization pending using GLW weights and grassland mask",
        "variables": "cattle; sheep; goat; sheep_goat; pigs; horses; large livestock stocks",
        "working_unit": "10k head; later head and livestock unit",
        "model_role": "H2 grazing intensity and H3 activity baseline",
        "uncertainty_source": "source combination; Inner Mongolia west allocation; livestock-unit conversion",
        "readiness": "ready_for_phase5_phase6_spatialization_design",
    },
    {
        "component": "livestock_statistics_history",
        "dataset": "Province livestock production/slaughter/economic panel",
        "file_pattern": "data_processed/livestock/livestock_statistics_province_2001_2024_interim.csv",
        "temporal_coverage": "2001-2024 annual but variable-level gaps remain",
        "spatial_status": "province table",
        "variables": "meat/milk production; slaughter; husbandry gross output",
        "working_unit": "10k tonnes; 10k head; 100m CNY",
        "model_role": "H3 validation and future livestock demand calibration",
        "uncertainty_source": "slaughter gaps after 2018/2020; husbandry gross output gaps in 2001-2009",
        "readiness": "partial; see livestock_statistics_gap_report.md",
    },
    {
        "component": "livestock_spatial_weights",
        "dataset": "FAO GLW4 2020 livestock density",
        "file_pattern": "data_raw/livestock/glw4/GLW4-2020.D-DA.*.tif",
        "temporal_coverage": "2020 static",
        "spatial_status": "10 km gridded density; needs projection/resampling and grassland allocation rule",
        "variables": "cattle; sheep; goats; pigs; buffalo; chicken",
        "working_unit": "head km-2",
        "model_role": "H2/H3 spatial allocation weights",
        "uncertainty_source": "static 2020 spatial pattern; missing horse layer; allocation sensitivity",
        "readiness": "ready_for_phase5_phase6_spatialization_design",
    },
    {
        "component": "emission_factors",
        "dataset": "China 2025 guideline + IPCC livestock emission factors",
        "file_pattern": "data_processed/emission_factors/livestock_emission_factors_interim.csv",
        "temporal_coverage": "static method table",
        "spatial_status": "not spatial",
        "variables": "enteric CH4; manure CH4; manure N2O by animal/process",
        "working_unit": "factor native units; convert to t gas yr-1",
        "model_role": "H3 livestock CH4/N2O accounting",
        "uncertainty_source": "China guideline main; IPCC sensitivity; GWP sensitivity",
        "readiness": "ready_for_phase6_accounting_design",
    },
    {
        "component": "external_emission_validation",
        "dataset": "EDGAR agriculture sector validation",
        "file_pattern": "data_processed/emissions/edgar_agriculture_validation_2001_2024.csv",
        "temporal_coverage": "2001-2024 annual",
        "spatial_status": "study-area aggregate validation table",
        "variables": "CH4/ENF; CH4/MNM; N2O/MNM; N2O/AGS; N2O/N2O",
        "working_unit": "EDGAR native emissions; table units documented in source",
        "model_role": "H3 external validation",
        "uncertainty_source": "EDGAR sector boundary and inventory uncertainty",
        "readiness": "ready_for_phase6_validation",
    },
    {
        "component": "future_climate",
        "dataset": "CMIP6 SSP climate",
        "file_pattern": "data_raw/cmip6/{ssp}/{variable}/{gcm}/*.nc",
        "temporal_coverage": "2030-2100 monthly",
        "spatial_status": "native CMIP6 grids; bias correction and 1km harmonization pending",
        "variables": "tas; pr; tasmax; tasmin; rsds",
        "working_unit": "native CMIP6 units; standardize in future climate processing",
        "model_role": "H4 future productivity forcing and GCM uncertainty",
        "uncertainty_source": "GCM ensemble; SSP370 has 7-GCM ensemble",
        "readiness": "download_complete; processing_pending",
    },
    {
        "component": "future_socieconomic_pressure",
        "dataset": "IAM annual series and livestock pressure scalers",
        "file_pattern": "data_interim/iam/*.csv",
        "temporal_coverage": "2030-2100 annual",
        "spatial_status": "regional/IAM table; spatial allocation pending",
        "variables": "population; GDP; pasture; livestock/agriculture activity; CH4/N2O/AFOLU variables where available",
        "working_unit": "native IAM units; selected pressure scalers are dimensionless 2020-indexed",
        "model_role": "H4 future livestock pressure and scenario uncertainty",
        "uncertainty_source": "IAM family/model/scenario availability; SSP370/SSP585 sample limits",
        "readiness": "ready_for_future_scenario_design",
    },
    {
        "component": "future_population_grid",
        "dataset": "WorldPop/FuturePop SSP population 1 km",
        "file_pattern": "data_raw/population/worldpop_futurepop_ssp_1km_v0_2/FuturePop_SSP*.zip",
        "temporal_coverage": "2025-2100 every 5 years",
        "spatial_status": "global 1 km zip; extraction/harmonization pending",
        "variables": "population count/density grids",
        "working_unit": "people per grid cell / source native",
        "model_role": "H4 future pressure allocation covariate",
        "uncertainty_source": "SSP demographic pathway; interpolation to annual",
        "readiness": "download_complete; extraction_pending",
    },
    {
        "component": "future_gdp_grid",
        "dataset": "Wang & Sun global gridded GDP SSP 1 km",
        "file_pattern": "data_raw/gdp/wang_sun_zenodo_7898409/SSP*.7z",
        "temporal_coverage": "future SSP; archive contents pending inspection",
        "spatial_status": "global 1 km archive; download in progress",
        "variables": "GDP grids",
        "working_unit": "source native GDP unit; define after archive inspection",
        "model_role": "H4 future socioeconomic pressure allocation covariate",
        "uncertainty_source": "SSP socioeconomic pathway; interpolation/downscaling assumptions",
        "readiness": "partial_downloading",
    },
    {
        "component": "future_land_use",
        "dataset": "Future LULC / SEDAC urban / LUH2 decision layer",
        "file_pattern": "outputs/checks/future_land_use_source_decision.md",
        "temporal_coverage": "source-dependent",
        "spatial_status": "source decision only",
        "variables": "future grassland/LULC; urban expansion; LUH2 fractions",
        "working_unit": "fraction/class",
        "model_role": "H4 future grassland area and land pressure sensitivity",
        "uncertainty_source": "fixed/low/high land-use sensitivity scenarios",
        "readiness": "source_decision_ready; download_or_fallback_pending",
    },
]


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    out = OUT / "model_ready_data_catalog.csv"
    with out.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=list(ROWS[0]))
        writer.writeheader()
        writer.writerows(ROWS)
    print(out)


if __name__ == "__main__":
    main()
