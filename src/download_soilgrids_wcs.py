from __future__ import annotations

import argparse
import csv
import os
import time
from pathlib import Path
from urllib.parse import urlencode

import requests

proj_data = Path(".python_packages/rasterio/proj_data").resolve()
if proj_data.exists():
    os.environ.setdefault("PROJ_LIB", str(proj_data))
    os.environ.setdefault("PROJ_DATA", str(proj_data))

import rasterio


PROPERTIES = {
    "soc": {
        "map": "/map/soc.map",
        "out_dir": "soc",
        "unit_note": "Soil organic carbon concentration; SoilGrids scale factor is documented separately.",
    },
    "ocs": {
        "map": "/map/ocs.map",
        "out_dir": "ocs",
        "unit_note": "Organic carbon stocks for 0-30 cm.",
    },
    "bdod": {
        "map": "/map/bdod.map",
        "out_dir": "bdod",
        "unit_note": "Bulk density of the fine earth fraction.",
    },
    "phh2o": {
        "map": "/map/phh2o.map",
        "out_dir": "phh2o",
        "unit_note": "Soil pH in H2O.",
    },
    "sand": {
        "map": "/map/sand.map",
        "out_dir": "sand",
        "unit_note": "Sand content in the fine earth fraction.",
    },
    "silt": {
        "map": "/map/silt.map",
        "out_dir": "silt",
        "unit_note": "Silt content in the fine earth fraction.",
    },
    "clay": {
        "map": "/map/clay.map",
        "out_dir": "clay",
        "unit_note": "Clay content in the fine earth fraction.",
    },
}

DEFAULT_DEPTHS = ["0-5cm", "5-15cm", "15-30cm"]
DEFAULT_STATS = ["mean", "Q0.05", "Q0.5", "Q0.95", "uncertainty"]
TILES = [
    ("x1", 6497905, 9478390, 3517763, 5880936),
    ("x2", 9478390, 12448876, 3517763, 5880936),
]
WCS_ENDPOINT = "https://maps.isric.org/mapserv"
CRS_IGBP = "http://www.opengis.net/def/crs/EPSG/0/152160"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Download SoilGrids WCS tiles for the northwest China study area.")
    parser.add_argument("--properties", nargs="+", default=["soc"], choices=sorted(PROPERTIES))
    parser.add_argument("--depths", nargs="+", default=DEFAULT_DEPTHS)
    parser.add_argument("--stats", nargs="+", default=DEFAULT_STATS)
    parser.add_argument("--out-root", default="data_raw/soilgrids")
    parser.add_argument("--inventory", default="data_raw/soilgrids/soilgrids_wcs_inventory.csv")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--sleep", type=float, default=1.0, help="Seconds to pause between requests.")
    return parser.parse_args()


def build_url(prop: str, depth: str, stat: str, tile: tuple[str, int, int, int, int]) -> tuple[str, str]:
    tile_name, xmin, xmax, ymin, ymax = tile
    coverage = f"{prop}_{depth}_{stat}"
    params = {
        "map": PROPERTIES[prop]["map"],
        "SERVICE": "WCS",
        "VERSION": "2.0.1",
        "REQUEST": "GetCoverage",
        "COVERAGEID": coverage,
        "FORMAT": "GEOTIFF_INT16",
        "SUBSET": [f"X({xmin},{xmax})", f"Y({ymin},{ymax})"],
        "SUBSETTINGCRS": CRS_IGBP,
        "OUTPUTCRS": CRS_IGBP,
    }
    # urlencode needs doseq=True to preserve the two SUBSET parameters.
    url = f"{WCS_ENDPOINT}?{urlencode(params, doseq=True)}"
    return coverage, url


def validate_tif(path: Path) -> dict[str, object]:
    with rasterio.open(path) as ds:
        return {
            "width": ds.width,
            "height": ds.height,
            "dtype": ds.dtypes[0],
            "nodata": ds.nodata,
            "transform": str(ds.transform),
            "crs": str(ds.crs),
        }


def download(url: str, out_path: Path, overwrite: bool) -> dict[str, object]:
    if out_path.exists() and not overwrite:
        info = validate_tif(out_path)
        info["status"] = "exists"
        return info
    tmp_path = out_path.with_suffix(out_path.suffix + ".part")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    if tmp_path.exists():
        tmp_path.unlink()
    with requests.get(url, stream=True, timeout=(30, 900)) as response:
        response.raise_for_status()
        with tmp_path.open("wb") as f:
            for chunk in response.iter_content(chunk_size=1024 * 1024):
                if chunk:
                    f.write(chunk)
    tmp_path.replace(out_path)
    info = validate_tif(out_path)
    info["status"] = "downloaded"
    return info


def main() -> None:
    args = parse_args()
    rows: list[dict[str, object]] = []
    for prop in args.properties:
        prop_meta = PROPERTIES[prop]
        for depth in args.depths:
            for stat in args.stats:
                for tile in TILES:
                    tile_name = tile[0]
                    coverage, url = build_url(prop, depth, stat, tile)
                    out_path = Path(args.out_root) / prop_meta["out_dir"] / f"{coverage}_nw_bbox_250m_{tile_name}.tif"
                    print(f"{coverage} {tile_name}")
                    started = time.time()
                    try:
                        info = download(url, out_path, args.overwrite)
                        error = ""
                    except Exception as exc:  # keep inventory useful after partial failures
                        info = {"status": "failed", "width": "", "height": "", "dtype": "", "nodata": "", "transform": "", "crs": ""}
                        error = repr(exc)
                    rows.append(
                        {
                            "property": prop,
                            "depth": depth,
                            "stat": stat,
                            "coverage": coverage,
                            "tile": tile_name,
                            "path": str(out_path),
                            "bytes": out_path.stat().st_size if out_path.exists() else 0,
                            "seconds": round(time.time() - started, 2),
                            "status": info["status"],
                            "width": info["width"],
                            "height": info["height"],
                            "dtype": info["dtype"],
                            "nodata": info["nodata"],
                            "crs": info["crs"],
                            "transform": info["transform"],
                            "url": url,
                            "error": error,
                        }
                    )
                    if error:
                        print(f"failed {coverage} {tile_name}: {error}")
                    time.sleep(args.sleep)

    inventory = Path(args.inventory)
    inventory.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "property",
        "depth",
        "stat",
        "coverage",
        "tile",
        "path",
        "bytes",
        "seconds",
        "status",
        "width",
        "height",
        "dtype",
        "nodata",
        "crs",
        "transform",
        "url",
        "error",
    ]
    with inventory.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    print(f"wrote {inventory}")


if __name__ == "__main__":
    main()
