from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
TABLE_DIR = ROOT / "outputs" / "tables"
CHECK_DIR = ROOT / "outputs" / "checks"
CSV_OUT = TABLE_DIR / "table1_data_sources_variables_resolution_time_range.csv"
MD_OUT = TABLE_DIR / "table1_data_sources_variables_resolution_time_range.md"
REPORT = CHECK_DIR / "phase10_table1_data_sources_report.md"


def rows():
    return [
        {
            "theme": "Study area and grouping",
            "source": "Local study-area boundary",
            "version_or_reference": "User-provided WGS84 shapefile",
            "role_in_study": "Study mask and spatial clipping",
            "main_variables": "Northwest China study boundary",
            "native_resolution_or_unit": "Vector polygon",
            "processed_resolution": "1 km equal-area EPSG:6933 mask",
            "time_range": "Static",
            "key_local_inputs": "data_raw/study_area_shp/; data_interim/spatial_base/study_area_mask_1km_epsg6933.tif",
            "current_use": "Figures 1, spatial summaries",
            "boundary_or_limitation": "Cartographic province outlines/scale bar still need final polishing for submission maps.",
        },
        {
            "theme": "Study area and grouping",
            "source": "GADM 4.1 China administrative boundaries",
            "version_or_reference": "GADM v4.1",
            "role_in_study": "Province-level grouping and labels",
            "main_variables": "ADM1/ADM2/ADM3 boundaries",
            "native_resolution_or_unit": "Vector polygons",
            "processed_resolution": "Joined to 1 km study grid summaries where needed",
            "time_range": "Static",
            "key_local_inputs": "data_raw/admin_boundaries/gadm41_CHN.gpkg",
            "current_use": "Province summaries in Phase 5-7 and figures",
            "boundary_or_limitation": "Study uses west Inner Mongolia subset, not all Inner Mongolia.",
        },
        {
            "theme": "H1 climate forcing",
            "source": "ERA5-Land monthly reanalysis",
            "version_or_reference": "ERA5-Land monthly means",
            "role_in_study": "Historical climate covariates and H1 trend context",
            "main_variables": "2 m temperature, total precipitation, solar radiation, soil water layer 1",
            "native_resolution_or_unit": "0.1 degree monthly grid",
            "processed_resolution": "Annual/growing-season aggregates; 0.1 degree bbox, with 1 km harmonization in downstream models",
            "time_range": "2001-2024",
            "key_local_inputs": "data_processed/climate/era5_land_annual_growing_season_climate_2001_2024_nw_bbox.nc",
            "current_use": "Figure 2, NPP sample covariates, CMIP reference climatology",
            "boundary_or_limitation": "Figure 2 uses bbox area-weighted climate proxy; final grass-mask regridded climate statistic can be added later.",
        },
        {
            "theme": "H1 greenness",
            "source": "MOD13A3.061 vegetation indices",
            "version_or_reference": "NASA MODIS MOD13A3 Collection 061",
            "role_in_study": "Historical grassland greenness and NPP model predictors",
            "main_variables": "NDVI, EVI; annual and growing-season metrics",
            "native_resolution_or_unit": "1 km monthly sinusoidal MODIS tiles",
            "processed_resolution": "1 km EPSG:6933 grassland overlay summaries",
            "time_range": "2001-2024",
            "key_local_inputs": "data_raw/appeears_mod13a3/; outputs/checks/remote_sensing_grassland_overlay_summary.csv",
            "current_use": "Figure 2, Phase 4 historical NPP RF sample",
            "boundary_or_limitation": "Future NPP emulator intentionally excludes NDVI/EVI because future VI projections are not available.",
        },
        {
            "theme": "H1 production",
            "source": "MOD17A3HGF.061 annual NPP",
            "version_or_reference": "NASA MODIS MOD17A3HGF Collection 061",
            "role_in_study": "Historical production target for AI/ML NPP modeling and ΔCgrass proxy",
            "main_variables": "Annual NPP",
            "native_resolution_or_unit": "500 m annual MODIS product",
            "processed_resolution": "1 km EPSG:6933 grassland grid and annual summaries",
            "time_range": "2001-2024",
            "key_local_inputs": "data_raw/appeears_mod17/; outputs/phase4_grass_carbon/phase4_grass_carbon_allocation_year_summary.csv",
            "current_use": "Figures 2-3, Phase 4/8 NPP RF emulators",
            "boundary_or_limitation": "GPP is not modeled in the current core route; NPP is the production target.",
        },
        {
            "theme": "Grassland mask and area",
            "source": "MCD12Q1.061 land cover",
            "version_or_reference": "NASA MODIS MCD12Q1 Collection 061",
            "role_in_study": "Historical grassland mask, grassland area, mask sensitivity",
            "main_variables": "LC_Type1 grassland, LC_Type5 PFT grassland, union/intersection masks",
            "native_resolution_or_unit": "500 m annual land cover",
            "processed_resolution": "1 km EPSG:6933 grassland fraction/binary masks",
            "time_range": "2001-2024",
            "key_local_inputs": "data_raw/appeears_mcd12q1/; data_interim/landcover/mcd12q1_grassland_1km_epsg6933/",
            "current_use": "Figures 1-4, H1/H2/H3 spatial masks",
            "boundary_or_limitation": "Dynamic World remains a validation option for recent years, not the 2001-2024 main mask.",
        },
        {
            "theme": "H1 allocation",
            "source": "Sun et al. 2024 fBNPP-precipitation relationship",
            "version_or_reference": "Global Change Biology 30:e17404; DOI 10.1111/gcb.17404",
            "role_in_study": "Dynamic belowground allocation and ΔCgrass proxy",
            "main_variables": "fBNPP = BNPP/NPP as a function of May-October growing-season precipitation",
            "native_resolution_or_unit": "Literature regression coefficients",
            "processed_resolution": "Applied on annual 1 km grassland grid",
            "time_range": "Historical 2001-2024; future 2030/2050/2070/2100",
            "key_local_inputs": "config_fbnpp.yml; outputs/phase4_grass_carbon/phase4_delta_cgrass_proxy_year_summary.csv",
            "current_use": "Figures 2-5, uncertainty_config.yml",
            "boundary_or_limitation": "Table S4 long-term observational coefficients, SE, 95% CI, R2 and AIC are entered; Table S3 precipitation-gradient relationship remains supporting/sensitivity evidence.",
        },
        {
            "theme": "H2 soil baseline",
            "source": "SoilGrids SOC and bulk density",
            "version_or_reference": "SoilGrids 2.0 / ISRIC; Poggio et al. 2021 Soil 7:217-235; DOI 10.5194/soil-7-217-2021",
            "role_in_study": "Baseline soil-carbon stock for grazing-loss calculation",
            "main_variables": "SOC, BDOD, 0-5/5-15/15-30/30-60/60-100 cm depth layers, SCS 0-30 cm and 0-100 cm",
            "native_resolution_or_unit": "250 m global gridded soil predictions",
            "processed_resolution": "1 km EPSG:6933; 0-30 cm and 0-100 cm stocks",
            "time_range": "Static baseline",
            "key_local_inputs": "data_raw/soilgrids/; outputs/checks/phase5_soil_carbon_baseline_scs_summary.csv",
            "current_use": "Figures 3-6, H2 Monte Carlo",
            "boundary_or_limitation": "SoilGrids Q0.05/Q0.5/Q0.95 quantiles are available; current grassland means are 8.590 and 19.285 kgC m-2 for 0-30 and 0-100 cm.",
        },
        {
            "theme": "H2 grazing pressure",
            "source": "FAO GLW4 2020 livestock density",
            "version_or_reference": "GLW4 2020",
            "role_in_study": "Spatial weights for livestock downscaling",
            "main_variables": "Cattle, sheep, goats density; optional buffalo/pigs/chicken",
            "native_resolution_or_unit": "5 arc-min global density grids",
            "processed_resolution": "1 km EPSG:6933 grassland-weighted allocation",
            "time_range": "2020 baseline spatial pattern",
            "key_local_inputs": "data_raw/livestock/glw4/; outputs/checks/glw4_baseline_download_summary.csv",
            "current_use": "Figures 3-6, Phase 5/6 spatial livestock allocation",
            "boundary_or_limitation": "Historical years use province inventory totals downscaled by 2020 GLW spatial weights.",
        },
        {
            "theme": "H2/H3 livestock activity",
            "source": "Provincial statistical yearbooks and livestock inventory tables",
            "version_or_reference": "National Bureau of Statistics and provincial yearbook source family for Inner Mongolia, Xinjiang, Gansu, and Qinghai, 2001-2024; local AskCI/OweiData source manifests retained; official page-level audit waived on 2026-05-10",
            "role_in_study": "Historical livestock activity totals",
            "main_variables": "Cattle, sheep, goats, horses, pigs and related inventory variables",
            "native_resolution_or_unit": "Province-year head counts",
            "processed_resolution": "Province-year totals; sheep-unit conversion; 1 km downscaling",
            "time_range": "2001-2024",
            "key_local_inputs": "data_raw/livestock/; outputs/checks/livestock_inventory_interim_coverage.csv",
            "current_use": "Figures 3-6, Phase 5 grazing intensity and Phase 6 emissions",
            "boundary_or_limitation": "Main stock variables are usable; official page-level yearbook audit is not required for current closeout; slaughter and 2001-2009 husbandry-output gaps remain noncore/proxy issues; western Inner Mongolia uses/needs city-level or GLW/grassland weighting. Confirmed study-area scope uses Xinjiang, not Tibet.",
        },
        {
            "theme": "H2 grazing response",
            "source": "Ren et al. grazing response relationship",
            "version_or_reference": "Nature Climate Change 14:380-386 DOI 10.1038/s41558-024-01957-9; Figshare dataset DOI 10.6084/m9.figshare.21972521.v2",
            "role_in_study": "Translate grazing pressure into SOC loss",
            "main_variables": "Light/moderate/heavy grazing response multipliers",
            "native_resolution_or_unit": "Literature effect-size parameters",
            "processed_resolution": "Applied to 1 km grazing intensity and SCS",
            "time_range": "Historical 2001-2024; future scenarios",
            "key_local_inputs": "outputs/checks/phase5_ren2024_effect_size_summary.md; uncertainty_config.yml",
            "current_use": "Figures 3-6, dominant sensitivity source",
            "boundary_or_limitation": "Class/depth LRR effect sizes and quadratic meta-regression target are recorded; direct sheep-unit to biomass-consumption calibration or nonlinear GI coefficients remain the main response-model gap.",
        },
        {
            "theme": "H3 emission factors",
            "source": "China 2025 Provincial GHG Inventory Guidelines and IPCC 2019 Refinement",
            "version_or_reference": "China provincial GHG inventory guideline 2025 edition; IPCC 2006 Guidelines Vol.4 Ch.10; IPCC 2019 Refinement Vol.4 Ch.10; Wang et al. 2025 DOI 10.1016/j.envres.2025.122209 as CEI context only",
            "role_in_study": "CH4/N2O livestock emissions accounting",
            "main_variables": "Animal type, process, gas, emission factor, N excretion factors",
            "native_resolution_or_unit": "kg gas head-1 yr-1 or process-specific factors",
            "processed_resolution": "Province-year emissions and 1 km spatial allocation",
            "time_range": "Applied to 2001-2024; future intensity multipliers",
            "key_local_inputs": "data_raw/emission_factors/; outputs/checks/livestock_emission_factors_interim_summary.csv",
            "current_use": "Figures 3-6, Phase 6 H3 accounting",
            "boundary_or_limitation": "Main EF values are aggregated for current screening; formal page-level factor audit is not required for current closeout. Wang et al. 2025 is cited as livestock-emission intensity context, not as a direct replacement for mass-balance EF.",
        },
        {
            "theme": "H3 validation",
            "source": "EDGAR agriculture CH4/N2O gridmaps",
            "version_or_reference": "EDGAR agriculture gridmaps inventory",
            "role_in_study": "External emissions validation/check",
            "main_variables": "Agricultural CH4 and N2O emissions",
            "native_resolution_or_unit": "0.1 degree gridded emissions",
            "processed_resolution": "Comparison to province/year and future validation pathway",
            "time_range": "Historical EDGAR available years in local inventory",
            "key_local_inputs": "data_raw/edgar/; outputs/checks/edgar_agriculture_gridmaps_inventory.csv",
            "current_use": "Phase 6 validation diagnostics",
            "boundary_or_limitation": "Spatial pixel-level validation remains a refinement item after reprojection.",
        },
        {
            "theme": "Future climate",
            "source": "CMIP6 ScenarioMIP GCM ensemble",
            "version_or_reference": "CDS/CMIP6 SSP126/245/370/585; 7-8 GCM ensemble; historical-CMIP6/ERA5-Land delta mapping",
            "role_in_study": "Future climate drivers for NPP proxy and fBNPP",
            "main_variables": "tas, pr, tasmax, tasmin, rsds",
            "native_resolution_or_unit": "Native GCM grids, monthly/annual depending on source",
            "processed_resolution": "Snapshot metrics for 2030, 2050, 2070, 2100; project 1 km covariate bridge",
            "time_range": "2030-2100 snapshots",
            "key_local_inputs": "data_raw/cmip6/; outputs/checks/cmip6_gcm_ensemble_inventory.csv; outputs/checks/phase8_cmip6_future_climate_snapshot_ensemble_summary_delta_corrected.csv",
            "current_use": "Figures 5-6, future-compatible NPP RF",
            "boundary_or_limitation": "Model-specific ERA5-Land delta mapping is complete for current screening; stronger gridded quantile mapping remains optional.",
        },
        {
            "theme": "Future land use",
            "source": "Global LULC Projection Dataset under SSP-RCP Scenarios at 1-km Resolution",
            "version_or_reference": "DOI 10.3974/geodb.2024.01.05.V1",
            "role_in_study": "Future grassland area and urban-pressure replacement covariate",
            "main_variables": "LULC class 3 grassland, class 4 urban/rural/industrial/mining/residential",
            "native_resolution_or_unit": "1 km snapshots",
            "processed_resolution": "1 km EPSG:6933, SSP126/245/370/585",
            "time_range": "2020, 2030, 2050, 2070, 2100",
            "key_local_inputs": "data_raw/future_lulc/; outputs/checks/phase8_future_lulc_grass_urban_area_summary.csv",
            "current_use": "Figures 5-6, Phase 8 future H1/H4 screening",
            "boundary_or_limitation": "SEDAC urban source was dropped; LULC class 4 is the documented urban-pressure replacement.",
        },
        {
            "theme": "Future socioeconomic pressure",
            "source": "SSP GDP and population covariates",
            "version_or_reference": "Downloaded SSP gridded covariates and project bridge",
            "role_in_study": "Socioeconomic pressure covariates for future livestock scenarios",
            "main_variables": "GDP, population, urban-pressure layer",
            "native_resolution_or_unit": "Dataset-specific gridded SSP products",
            "processed_resolution": "1 km EPSG:6933 templates/summaries",
            "time_range": "2030, 2050, 2070, 2100",
            "key_local_inputs": "data_raw/gdp/; data_raw/population/; outputs/checks/phase8_future_gdp_covariate_summary.csv; outputs/checks/phase8_future_population_covariate_summary.csv",
            "current_use": "Phase 8 future covariate bridge and activity scenario design",
            "boundary_or_limitation": "GDP proxy sums are scenario covariates, not conservative economic totals.",
        },
        {
            "theme": "Future livestock scenarios",
            "source": "IIASA AR6 Scenario Explorer / IAMC AR6 database",
            "version_or_reference": "AR6 public scenario database",
            "role_in_study": "Future livestock pressure and emissions activity scalers",
            "main_variables": "Population, GDP, pasture/land cover, livestock demand/production, agricultural CH4/N2O",
            "native_resolution_or_unit": "IAM region/model/scenario/year time series",
            "processed_resolution": "SSP-specific P05/P50/P95 activity envelopes",
            "time_range": "2000-2100 source; 2030-2100 selected outputs",
            "key_local_inputs": "data_raw/iam/; outputs/checks/iam_ar6_source_verification.md; outputs/checks/iam_livestock_pressure_scalers_summary.csv",
            "current_use": "Figures 5-6, future H2/H3 activity uncertainty",
            "boundary_or_limitation": "IAM livestock variable coverage is uneven; scenarios are explicit self-built envelopes, not observations.",
        },
        {
            "theme": "Uncertainty",
            "source": "Project uncertainty configuration",
            "version_or_reference": "Working-prior uncertainty_config.yml",
            "role_in_study": "Monte Carlo and sensitivity parameter distributions",
            "main_variables": "NPP/fBNPP, SOC/BD, grazing response, emission factors, GWP, livestock activity scenarios",
            "native_resolution_or_unit": "Parameter distributions",
            "processed_resolution": "Total-level and 1 km raster MC outputs",
            "time_range": "Historical 2001-2024; future 2030-2100",
            "key_local_inputs": "uncertainty_config.yml; outputs/uncertainty/; outputs/checks/phase9_*",
            "current_use": "Figure 6, H5 evidence",
            "boundary_or_limitation": "Working priors must be rerun after final parameter locking.",
        },
    ]


def to_markdown_table(df: pd.DataFrame) -> str:
    compact_cols = [
        "theme",
        "source",
        "main_variables",
        "native_resolution_or_unit",
        "processed_resolution",
        "time_range",
        "current_use",
        "boundary_or_limitation",
    ]
    compact = df[compact_cols].copy()
    def clean(value) -> str:
        text = str(value).replace("\n", " ").replace("|", "/")
        return text

    lines = []
    lines.append("| " + " | ".join(compact_cols) + " |")
    lines.append("| " + " | ".join(["---"] * len(compact_cols)) + " |")
    for _, row in compact.iterrows():
        lines.append("| " + " | ".join(clean(row[col]) for col in compact_cols) + " |")
    return "\n".join(lines)


def main() -> None:
    TABLE_DIR.mkdir(parents=True, exist_ok=True)
    CHECK_DIR.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(rows())
    df.insert(0, "table_row", range(1, len(df) + 1))
    df.to_csv(CSV_OUT, index=False, encoding="utf-8-sig")

    md = [
        "# Table 1. Data sources, variables, resolution, and time range",
        "",
        "This table is aligned with the fixed storyline: H1 positive grassland carbon-sink inputs are tracked separately from H2 grazing soil-carbon loss, H3 livestock CH4/N2O emissions, H4 SSP futures, and H5 uncertainty propagation.",
        "",
        to_markdown_table(df),
        "",
        "Notes: rows marked as working-prior or screening inputs should not be described as final calibrated products. SEDAC urban expansion was dropped from the active workflow; future LULC class 4 is used as the documented urban-pressure replacement. MOD09A1/LSWI remains optional sensitivity material and is not part of the current core evidence chain.",
    ]
    MD_OUT.write_text("\n".join(md) + "\n", encoding="utf-8")

    report = [
        "# Phase 10 Table 1 Data Sources Report",
        "",
        f"Rows written: {len(df)}",
        "",
        "Outputs:",
        f"- `{CSV_OUT.relative_to(ROOT)}`",
        f"- `{MD_OUT.relative_to(ROOT)}`",
        "",
        "Coverage by theme:",
    ]
    for theme, n in df["theme"].value_counts().sort_index().items():
        report.append(f"- {theme}: {n}")
    report += [
        "",
        "Boundary: this is a draft manuscript data-source table. It records active data sources and current limitations, but final submission should add formal citations/DOIs for every product and remove optional sources not used in the final analysis.",
    ]
    REPORT.write_text("\n".join(report) + "\n", encoding="utf-8")
    print(f"Wrote {CSV_OUT}")
    print(f"Wrote {MD_OUT}")
    print(f"Wrote {REPORT}")


if __name__ == "__main__":
    main()
