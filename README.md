# Net climate-balance analysis for Northwest China dryland grasslands

This repository contains the publication-oriented analysis code for the manuscript **Grazing offsets the net climate benefits of dryland grassland greening in Northwest China**.

The code rebuilds the manuscript-facing workflow for data preprocessing, spatial harmonization, vegetation carbon inputs, grazing-related SOC deficits, livestock CH4/N2O emissions, historical and future net climate-balance calculations, uncertainty analysis, SSP screening and figure/table generation.

## What is included

- `src/`: Python and JavaScript scripts used for downloading public datasets, preprocessing, modelling, NetC calculations, uncertainty analysis and manuscript figure/table generation.
- `config/`: YAML configuration files and uncertainty assumptions.
- `outputs/tables/`, `outputs/checks/`, `outputs/uncertainty/`: small tabular outputs that support the manuscript tables and key figure inputs.
- `docs/`: project notes on data naming, research boundary and pipeline order.

## What is not included

Large source datasets and large derived rasters are not stored in this GitHub repository. They should be obtained from the original providers listed in the manuscript and Supplementary Table 1, or deposited in a separate archival repository such as Zenodo.

Excluded from GitHub by design:

- raw ERA5-Land, CMIP6, MODIS, SoilGrids, GLW4, EDGAR, WorldPop/FuturePop, SSP GDP and IIASA/IAMC data;
- API credentials such as `.cdsapirc` and Earthdata passwords;
- local Python package caches, local absolute paths, Word drafts and rendering artifacts;
- large GeoTIFF/NetCDF/shapefile intermediates.

## Credentials

Some downloader scripts require external accounts. Provide credentials through environment variables or each provider's standard local configuration. Do not commit credentials.

Set the standard provider environment variables before running downloader scripts. Keep the values outside Git and do not paste them into tracked files.

```bash
export CDSAPI_URL
export CDSAPI_KEY
export EARTHDATA_USERNAME
export EARTHDATA_PASSWORD
```

## Environment

A minimal Python environment can be created with:

```bash
conda env create -f environment.yml
conda activate netc-gcb
```

or with pip:

```bash
python -m venv .venv
. .venv/bin/activate
pip install -r requirements.txt
```

## Reproduction order

After downloading the public source datasets and placing them under the expected `data/raw`, `data/interim` and `data/processed` paths, run:

```bash
python src/run_all_core.py
```

The runner rebuilds manuscript-facing tables and figures from already-downloaded and preprocessed inputs. Individual scripts can also be run separately following the phase numbers in their filenames.

## Data release recommendation

For peer review and publication, deposit the processed data package separately in Zenodo. The recommended Zenodo package should include annual provincial NetC tables, uncertainty summaries, scenario outputs, study-region boundary files and selected gridded NetC products required to reproduce the manuscript's main figures.

## Privacy and publishing notes

This package was curated for public release. Local absolute paths, local runtime-cache paths and credentials were removed or replaced with environment-variable based paths. Before pushing to GitHub, run:

```bash
python tools/privacy_scan.py .
```

