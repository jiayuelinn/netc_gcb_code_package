import json
import math
import os
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
LOCAL_PACKAGES = PROJECT_ROOT / ".python_packages"
if LOCAL_PACKAGES.exists():
    sys.path.insert(0, str(LOCAL_PACKAGES))
    rasterio_proj = LOCAL_PACKAGES / "rasterio" / "proj_data"
    if rasterio_proj.exists():
        os.environ.setdefault("PROJ_LIB", str(rasterio_proj))
        os.environ.setdefault("PROJ_DATA", str(rasterio_proj))

import numpy as np
import rasterio
from rasterio.features import rasterize
from rasterio.transform import from_origin
import shapefile
from shapely.geometry import shape, mapping
from shapely.ops import transform, unary_union
from pyproj import Transformer


RAW_BOUNDARY = PROJECT_ROOT / "data_raw" / "study_area_shp" / "Export_Output.shp"
OUT_DIR = PROJECT_ROOT / "data_interim" / "spatial_base"
OUT_DIR.mkdir(parents=True, exist_ok=True)

TARGET_CRS = "EPSG:6933"
RESOLUTION = 1000


def read_boundary(path: Path):
    reader = shapefile.Reader(str(path))
    geoms = []
    for shp in reader.shapes():
        geoms.append(shape(shp.__geo_interface__))
    return unary_union(geoms)


def main():
    boundary_wgs84 = read_boundary(RAW_BOUNDARY)
    transformer = Transformer.from_crs("EPSG:4326", TARGET_CRS, always_xy=True)
    boundary_proj = transform(transformer.transform, boundary_wgs84)

    minx, miny, maxx, maxy = boundary_proj.bounds
    minx = math.floor(minx / RESOLUTION) * RESOLUTION
    miny = math.floor(miny / RESOLUTION) * RESOLUTION
    maxx = math.ceil(maxx / RESOLUTION) * RESOLUTION
    maxy = math.ceil(maxy / RESOLUTION) * RESOLUTION

    width = int((maxx - minx) / RESOLUTION)
    height = int((maxy - miny) / RESOLUTION)
    transform_affine = from_origin(minx, maxy, RESOLUTION, RESOLUTION)

    mask = rasterize(
        [(mapping(boundary_proj), 1)],
        out_shape=(height, width),
        transform=transform_affine,
        fill=0,
        dtype="uint8",
        all_touched=False,
    )

    mask_path = OUT_DIR / "study_area_mask_1km_epsg6933.tif"
    profile = {
        "driver": "GTiff",
        "height": height,
        "width": width,
        "count": 1,
        "dtype": "uint8",
        "crs": TARGET_CRS,
        "transform": transform_affine,
        "compress": "lzw",
        "nodata": 0,
    }
    with rasterio.open(mask_path, "w", **profile) as dst:
        dst.write(mask, 1)

    geojson_path = OUT_DIR / "study_area_boundary_epsg6933.geojson"
    feature_collection = {
        "type": "FeatureCollection",
        "name": "study_area_boundary_epsg6933",
        "crs": {"type": "name", "properties": {"name": TARGET_CRS}},
        "features": [
            {
                "type": "Feature",
                "properties": {"source": "data_raw/study_area_shp/Export_Output.shp"},
                "geometry": mapping(boundary_proj),
            }
        ],
    }
    geojson_path.write_text(json.dumps(feature_collection), encoding="utf-8")

    summary = {
        "target_crs": TARGET_CRS,
        "resolution_m": RESOLUTION,
        "width": width,
        "height": height,
        "bbox_epsg6933": [minx, miny, maxx, maxy],
        "pixels_total": int(mask.size),
        "pixels_inside": int(mask.sum()),
        "area_inside_km2": float(mask.sum()),
        "mask_path": str(mask_path.relative_to(PROJECT_ROOT)),
        "boundary_geojson": str(geojson_path.relative_to(PROJECT_ROOT)),
    }
    summary_path = OUT_DIR / "spatial_base_summary.json"
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
