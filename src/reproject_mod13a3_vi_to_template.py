from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, os.path.abspath(".python_packages"))
proj_data = Path(".python_packages/rasterio/proj_data").resolve()
if proj_data.exists():
    os.environ.setdefault("PROJ_LIB", str(proj_data))
    os.environ.setdefault("PROJ_DATA", str(proj_data))
import rasterio
from rasterio.crs import CRS
from rasterio.warp import Resampling, reproject


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Reproject processed MOD13A3 VI GeoTIFFs to the 1 km study-area template."
    )
    parser.add_argument(
        "--in-root",
        default="data_interim/remote_sensing/mod13a3_vi",
        help="Root directory containing main/ and strict/ processed MOD13A3 GeoTIFFs.",
    )
    parser.add_argument(
        "--template",
        default="data_interim/spatial_base/study_area_mask_1km_epsg6933.tif",
        help="Study-area 1 km template raster.",
    )
    parser.add_argument(
        "--out-root",
        default="data_interim/remote_sensing/mod13a3_vi_1km_epsg6933",
        help="Output root for reprojected GeoTIFFs.",
    )
    parser.add_argument("--modes", nargs="+", default=["main", "strict"])
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def reproject_one(src_path: Path, dst_path: Path, template_profile: dict, study_mask: np.ndarray) -> None:
    if dst_path.exists():
        return
    with rasterio.open(src_path) as src:
        src_array = src.read(1)
        dst_array = np.full((template_profile["height"], template_profile["width"]), np.nan, dtype="float32")
        reproject(
            source=src_array,
            destination=dst_array,
            src_transform=src.transform,
            src_crs=src.crs,
            src_nodata=src.nodata,
            dst_transform=template_profile["transform"],
            dst_crs=template_profile["crs"],
            dst_nodata=np.nan,
            resampling=Resampling.bilinear,
        )
    dst_array[study_mask == 0] = np.nan
    profile = template_profile.copy()
    profile.update(dtype="float32", count=1, nodata=np.nan, compress="deflate")
    dst_path.parent.mkdir(parents=True, exist_ok=True)
    with rasterio.open(dst_path, "w", **profile) as dst:
        dst.write(dst_array, 1)


def main() -> None:
    args = parse_args()
    in_root = Path(args.in_root)
    out_root = Path(args.out_root)
    with rasterio.open(args.template) as template:
        template_profile = template.profile.copy()
        template_profile["crs"] = CRS.from_epsg(6933)
        study_mask = template.read(1)

    for mode in args.modes:
        files = sorted((in_root / mode).glob("*.tif"))
        if not files:
            raise RuntimeError(f"No input GeoTIFFs found for mode {mode}")
        for i, src_path in enumerate(files, start=1):
            out_name = src_path.name.replace("_wgs84.tif", "_epsg6933_1km.tif")
            dst_path = out_root / mode / out_name
            if args.overwrite and dst_path.exists():
                dst_path.unlink()
            reproject_one(src_path, dst_path, template_profile, study_mask)
            if i % 12 == 0 or i == len(files):
                print(f"{mode}: {i}/{len(files)}")


if __name__ == "__main__":
    main()
