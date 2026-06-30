from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
PKG = ROOT / ".python_packages"
if PKG.exists():
    sys.path.insert(0, str(PKG))

import cdsapi  # noqa: E402


AREA_NWSE = [54, 73, 31, 127]
MONTHS = [f"{m:02d}" for m in range(1, 13)]

VARIABLES = [
    "2m_temperature",
    "total_precipitation",
    "surface_solar_radiation_downwards",
    "volumetric_soil_water_layer_1",
]

VARIABLE_SLUGS = {
    "2m_temperature": "t2m",
    "total_precipitation": "tp",
    "surface_solar_radiation_downwards": "ssrd",
    "volumetric_soil_water_layer_1": "swvl1",
}


def require_cds_credentials() -> None:
    """Require CDS credentials through environment variables for public releases."""
    if "CDSAPI_URL" not in os.environ or "CDSAPI_KEY" not in os.environ:
        raise RuntimeError("Set CDSAPI_URL and CDSAPI_KEY as environment variables before downloading ERA5-Land.")


def build_request(years: list[str], months: list[str], variables: list[str]) -> dict:
    return {
        "product_type": ["monthly_averaged_reanalysis"],
        "variable": variables,
        "year": years,
        "month": months,
        "time": ["00:00"],
        "data_format": "netcdf",
        "download_format": "unarchived",
        "area": AREA_NWSE,
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Download ERA5-Land monthly means for the Northwest grassland carbon project."
    )
    parser.add_argument("--start-year", type=int, default=2001)
    parser.add_argument("--end-year", type=int, default=2001)
    parser.add_argument(
        "--variables",
        nargs="+",
        default=VARIABLES,
        choices=VARIABLES,
        help="ERA5-Land variables to download.",
    )
    parser.add_argument("--test", action="store_true", help="Download only Jan 2001 temperature and precipitation.")
    args = parser.parse_args()

    require_cds_credentials()

    out_dir = ROOT / "data_raw" / "era5_land_monthly"
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.test:
        years = ["2001"]
        months = ["01"]
        variables = ["2m_temperature", "total_precipitation"]
        target = out_dir / "era5_land_monthly_test_2001_01_t2m_tp.nc"
    else:
        years = [str(y) for y in range(args.start_year, args.end_year + 1)]
        months = MONTHS
        variables = args.variables
        year_tag = f"{args.start_year}_{args.end_year}"
        slug = "_".join(VARIABLE_SLUGS[v] for v in variables)
        target = out_dir / f"era5_land_monthly_{slug}_{year_tag}_nw_bbox.nc"

    request = build_request(years, months, variables)
    client = cdsapi.Client()
    client.retrieve("reanalysis-era5-land-monthly-means", request).download(str(target))
    print(target)


if __name__ == "__main__":
    main()
