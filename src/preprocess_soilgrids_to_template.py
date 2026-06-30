from __future__ import annotations

import argparse
import csv
import os
import re
from pathlib import Path

import numpy as np

proj_data = Path(".python_packages/rasterio/proj_data").resolve()
if proj_data.exists():
    os.environ.setdefault("PROJ_LIB", str(proj_data))
    os.environ.setdefault("PROJ_DATA", str(proj_data))

import rasterio
from rasterio.crs import CRS
from rasterio.merge import merge
from rasterio.warp import Resampling, reproject


TILE_RE = re.compile(r"^(?P<coverage>.+)_nw_bbox_250m_x[12]\.tif$")
SOILGRIDS_SOURCE_CRS = CRS.from_string("+proj=igh +datum=WGS84 +no_defs +towgs84=0,0,0")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Mosaic SoilGrids WCS tiles and reproject them to the 1 km EPSG:6933 study template."
    )
    parser.add_argument("--raw-root", default="data_raw/soilgrids")
    parser.add_argument("--template", default="data_interim/spatial_base/study_area_mask_1km_epsg6933.tif")
    parser.add_argument("--out-root", default="data_interim/soilgrids/soilgrids_1km_epsg6933")
    parser.add_argument("--summary", default="outputs/checks/soilgrids_1km_preprocess_summary.csv")
    parser.add_argument(
        "--properties",
        nargs="+",
        default=["soc", "ocs", "bdod", "phh2o", "sand", "silt", "clay"],
    )
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def collect_coverages(raw_root: Path, prop: str) -> dict[str, list[Path]]:
    prop_dir = raw_root / prop
    coverages: dict[str, list[Path]] = {}
    if not prop_dir.exists():
        return coverages
    for path in sorted(prop_dir.glob("*.tif")):
        match = TILE_RE.match(path.name)
        if not match:
            continue
        coverages.setdefault(match.group("coverage"), []).append(path)
    return coverages


def open_sources(paths: list[Path]):
    sources = []
    for path in paths:
        src = rasterio.open(path)
        # SoilGrids WCS tiles are georeferenced but do not carry the custom IGBP Homolosine CRS.
        src._crs = SOILGRIDS_SOURCE_CRS
        sources.append(src)
    return sources


def mosaic_tiles(paths: list[Path]) -> tuple[np.ndarray, rasterio.Affine]:
    if len(paths) != 2:
        raise RuntimeError(f"Expected 2 tiles, found {len(paths)}: {paths}")
    sources = open_sources(paths)
    try:
        array, transform = merge(sources)
    finally:
        for src in sources:
            src.close()
    data = array[0].astype("float32")
    return data, transform


def reproject_to_template(
    data: np.ndarray,
    src_transform,
    template_profile: dict,
    study_mask: np.ndarray,
) -> np.ndarray:
    destination = np.full((template_profile["height"], template_profile["width"]), np.nan, dtype="float32")
    reproject(
        source=data,
        destination=destination,
        src_transform=src_transform,
        src_crs=SOILGRIDS_SOURCE_CRS,
        src_nodata=None,
        dst_transform=template_profile["transform"],
        dst_crs=template_profile["crs"],
        dst_nodata=np.nan,
        resampling=Resampling.average,
    )
    destination[study_mask == 0] = np.nan
    return destination


def write_tif(path: Path, data: np.ndarray, template_profile: dict) -> None:
    profile = template_profile.copy()
    profile.update(dtype="float32", count=1, nodata=np.nan, compress="deflate")
    path.parent.mkdir(parents=True, exist_ok=True)
    with rasterio.open(path, "w", **profile) as dst:
        dst.write(data.astype("float32"), 1)


def summarize(prop: str, coverage: str, out_path: Path, data: np.ndarray) -> dict[str, object]:
    valid = np.isfinite(data)
    if np.any(valid):
        values = data[valid]
        mean = float(np.nanmean(values))
        p05 = float(np.nanpercentile(values, 5))
        p95 = float(np.nanpercentile(values, 95))
    else:
        mean = p05 = p95 = np.nan
    return {
        "property": prop,
        "coverage": coverage,
        "path": str(out_path),
        "valid_pixels": int(np.sum(valid)),
        "mean_raw": mean,
        "p05_raw": p05,
        "p95_raw": p95,
    }


def main() -> None:
    args = parse_args()
    raw_root = Path(args.raw_root)
    out_root = Path(args.out_root)
    rows: list[dict[str, object]] = []

    with rasterio.open(args.template) as template:
        template_profile = template.profile.copy()
        template_profile["crs"] = CRS.from_epsg(6933)
        study_mask = template.read(1)

    for prop in args.properties:
        coverages = collect_coverages(raw_root, prop)
        if not coverages:
            print(f"{prop}: no input files")
            continue
        for coverage, paths in sorted(coverages.items()):
            out_path = out_root / prop / f"{coverage}_epsg6933_1km.tif"
            if out_path.exists() and not args.overwrite:
                with rasterio.open(out_path) as ds:
                    data = ds.read(1)
                rows.append(summarize(prop, coverage, out_path, data))
                continue
            mosaic, src_transform = mosaic_tiles(paths)
            data = reproject_to_template(mosaic, src_transform, template_profile, study_mask)
            write_tif(out_path, data, template_profile)
            rows.append(summarize(prop, coverage, out_path, data))
            print(f"{prop} {coverage}")

    summary = Path(args.summary)
    summary.parent.mkdir(parents=True, exist_ok=True)
    with summary.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=["property", "coverage", "path", "valid_pixels", "mean_raw", "p05_raw", "p95_raw"],
        )
        writer.writeheader()
        writer.writerows(rows)
    print(f"wrote {summary}")


if __name__ == "__main__":
    main()
