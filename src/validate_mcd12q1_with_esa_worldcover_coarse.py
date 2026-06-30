from __future__ import annotations

import argparse
import csv
import json
import math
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
from rasterio.enums import Resampling
import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry
from pyproj import Transformer


ESA_STAC = "https://planetarycomputer.microsoft.com/api/stac/v1/search"
PC_SIGN = "https://planetarycomputer.microsoft.com/api/sas/v1/sign"
ESA_GRASS_CLASS = 30


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Validate MCD12Q1 2021 mask against ESA WorldCover 2021 using coarse tile reads."
    )
    parser.add_argument(
        "--mcd12-mask",
        default=(
            "data_interim/landcover/mcd12q1_grassland_1km_epsg6933/"
            "main_lc_type1_grass/binary/mcd12q1_main_lc_type1_grass_binary_2021_epsg6933_1km.tif"
        ),
    )
    parser.add_argument("--tile-size", type=int, default=360, help="Downsample each 3-degree ESA tile to N x N.")
    parser.add_argument("--max-tiles", type=int, default=0, help="Optional limit for quick tests; 0 means all tiles.")
    parser.add_argument("--out-dir", default="outputs/checks/esa_worldcover_validation")
    return parser.parse_args()


def fetch_esa_items() -> list[dict]:
    cache_path = Path("data_interim/landcover/esa_worldcover_2021_items_nw_bbox.json")
    if cache_path.exists():
        return json.loads(cache_path.read_text(encoding="utf-8"))
    session = requests.Session()
    retry = Retry(
        total=8,
        connect=8,
        read=8,
        backoff_factor=2,
        status_forcelist=[429, 500, 502, 503, 504],
        allowed_methods=["GET", "POST"],
    )
    session.mount("https://", HTTPAdapter(max_retries=retry))
    payload = {
        "collections": ["esa-worldcover"],
        "bbox": [73.4, 31.5, 126.2, 53.4],
        "datetime": "2021-01-01/2021-12-31",
        "limit": 500,
    }
    items: list[dict] = []
    while True:
        response = session.post(ESA_STAC, json=payload, timeout=120)
        response.raise_for_status()
        data = response.json()
        items.extend(data.get("features", []))
        next_links = [link for link in data.get("links", []) if link.get("rel") == "next"]
        if not next_links:
            break
        payload = next_links[0]["body"]
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    cache_path.write_text(json.dumps(items, ensure_ascii=False), encoding="utf-8")
    return items


def sign_url(href: str) -> str:
    response = requests.get(PC_SIGN, params={"href": href}, timeout=60)
    response.raise_for_status()
    return response.json()["href"]


def summarize_counts(counts: dict[str, int]) -> dict[str, object]:
    tp = counts["tp"]
    tn = counts["tn"]
    fp = counts["fp"]
    fn = counts["fn"]
    total = tp + tn + fp + fn
    return {
        "valid_cells": total,
        "tp_mcd12_grass_esa_grass": tp,
        "tn_mcd12_non_grass_esa_non_grass": tn,
        "fp_mcd12_grass_esa_non_grass": fp,
        "fn_mcd12_non_grass_esa_grass": fn,
        "overall_agreement": (tp + tn) / total if total else None,
        "mcd12_grass_precision_vs_esa": tp / (tp + fp) if tp + fp else None,
        "mcd12_grass_recall_vs_esa": tp / (tp + fn) if tp + fn else None,
    }


def main() -> None:
    args = parse_args()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    items = fetch_esa_items()
    if args.max_tiles:
        items = items[: args.max_tiles]

    with rasterio.open(args.mcd12_mask) as mcd:
        mcd_mask = mcd.read(1)
        mcd_transform = mcd.transform
        mcd_crs = mcd.crs
        mcd_height, mcd_width = mcd.height, mcd.width

    transformer = Transformer.from_crs("EPSG:4326", mcd_crs, always_xy=True)
    counts = {"tp": 0, "tn": 0, "fp": 0, "fn": 0}
    tile_rows: list[dict[str, object]] = []

    for n, item in enumerate(items, start=1):
        href = sign_url(item["assets"]["map"]["href"])
        with rasterio.open(href) as ds:
            out_h = min(args.tile_size, ds.height)
            out_w = min(args.tile_size, ds.width)
            esa = ds.read(1, out_shape=(out_h, out_w), resampling=Resampling.mode)
            scale_x = ds.width / out_w
            scale_y = ds.height / out_h
            out_transform = ds.transform * ds.transform.scale(scale_x, scale_y)

        rows = np.arange(out_h, dtype="float64")
        cols = np.arange(out_w, dtype="float64")
        col_grid, row_grid = np.meshgrid(cols + 0.5, rows + 0.5)
        lon = out_transform.c + out_transform.a * col_grid
        lat = out_transform.f + out_transform.e * row_grid
        x, y = transformer.transform(lon, lat)
        mcd_col = np.floor((x - mcd_transform.c) / mcd_transform.a).astype("int64")
        mcd_row = np.floor((y - mcd_transform.f) / mcd_transform.e).astype("int64")
        valid = (
            (mcd_row >= 0)
            & (mcd_row < mcd_height)
            & (mcd_col >= 0)
            & (mcd_col < mcd_width)
            & (esa != 0)
        )
        if not np.any(valid):
            continue
        mcd_values = mcd_mask[mcd_row[valid], mcd_col[valid]]
        esa_values = esa[valid]
        mcd_grass = mcd_values == 1
        esa_grass = esa_values == ESA_GRASS_CLASS

        tile_counts = {
            "tp": int(np.sum(mcd_grass & esa_grass)),
            "tn": int(np.sum((~mcd_grass) & (~esa_grass))),
            "fp": int(np.sum(mcd_grass & (~esa_grass))),
            "fn": int(np.sum((~mcd_grass) & esa_grass)),
        }
        for key, value in tile_counts.items():
            counts[key] += value
        tile_summary = summarize_counts(tile_counts)
        tile_summary.update({"item_id": item["id"], "bbox": item["bbox"]})
        tile_rows.append(tile_summary)
        print(f"{n}/{len(items)} {item['id']} valid={tile_summary['valid_cells']}")

    summary = summarize_counts(counts)
    summary["esa_items_processed"] = len(items)
    summary["tile_size"] = args.tile_size

    summary_path = out_dir / "mcd12q1_vs_esa_worldcover_2021_coarse_summary.json"
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    tile_path = out_dir / "mcd12q1_vs_esa_worldcover_2021_coarse_by_tile.csv"
    with tile_path.open("w", encoding="utf-8", newline="") as f:
        fieldnames = [
            "item_id",
            "bbox",
            "valid_cells",
            "tp_mcd12_grass_esa_grass",
            "tn_mcd12_non_grass_esa_non_grass",
            "fp_mcd12_grass_esa_non_grass",
            "fn_mcd12_non_grass_esa_grass",
            "overall_agreement",
            "mcd12_grass_precision_vs_esa",
            "mcd12_grass_recall_vs_esa",
        ]
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(tile_rows)
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
