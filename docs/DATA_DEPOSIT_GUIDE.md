# Recommended Zenodo data deposit

Do not upload the large public raw datasets to GitHub. For publication, create a Zenodo record with the processed products that directly support the paper.

Recommended files:

1. `tables/annual_provincial_netc_2001_2024.csv` and related regional NetC summary tables.
2. `tables/future_ssp_netc_2030_2100.csv` with SSP126, SSP245, SSP370 and SSP585 outputs.
3. `tables/uncertainty_summaries.csv` and sensitivity-analysis tables.
4. `spatial/study_region_boundary.*` and analysis masks or metadata needed to reproduce the spatial domain.
5. `rasters/` selected gridded NetC products used for the main maps, such as 2024 and selected SSP years, if redistribution rights permit.
6. `README_data.md` documenting variable names, units, CRS, resolution, nodata values and source-data provenance.

Public source datasets should be cited and linked rather than redistributed unless their licenses explicitly allow redistribution.
