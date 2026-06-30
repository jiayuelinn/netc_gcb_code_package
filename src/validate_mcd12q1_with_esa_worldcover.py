from __future__ import annotations

import argparse
import csv
import json
import math
import os
import random
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, os.path.abspath(".python_packages"))
proj_data = Path(".python_packages/rasterio/proj_data").resolve()
if proj_data.exists():
    os.environ.setdefault("PROJ_LIB", str(proj_data))
    os.environ.setdefault("PROJ_DATA", str(proj_data))

import rasterio
import requests
from pyproj import Transformer


ESA_STAC = "https://planetarycomputer.microsoft.com/api/stac/v1/search?sign=true"
PC_SIGN = "https://planetarycomputer.microsoft.com/api/sas/v1/sign"
ESA_GRASS_CLASS = 30


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Validate MCD12Q1 grassland mask against ESA WorldCover 2021 by point sampling."
    )
    parser.add_argument(
        "--mcd12-mask",
        default=(
            "data_interim/landcover/mcd12q1_grassland_1km_epsg6933/"
            "main_lc_type1_grass/binary/mcd12q1_main_lc_type1_grass_binary_2021_epsg6933_1km.tif"
        ),
    )
    parser.add_argument("--samples-per-class", type=int, default=5000)
    parser.add_argument("--seed", type=int, default=20260501)
    parser.add_argument("--out-dir", default="outputs/checks/esa_worldcover_validation")
    return parser.parse_args()


def fetch_esa_items() -> list[dict]:
    payload = {
        "collections": ["esa-worldcover"],
        "bbox": [73.4, 31.5, 126.2, 53.4],
        "datetime": "2021-01-01/2021-12-31",
        "limit": 500,
    }
    items: list[dict] = []
    while True:
        response = requests.post(ESA_STAC, json=payload, timeout=120)
        response.raise_for_status()
        data = response.json()
        items.extend(data.get("features", []))
        next_links = [link for link in data.get("links", []) if link.get("rel") == "next"]
        if not next_links:
            break
        payload = next_links[0]["body"]
    return items


def item_lookup(items: list[dict]) -> dict[tuple[int, int], str]:
    lookup: dict[tuple[int, int], str] = {}
    for item in items:
        minx, miny, maxx, maxy = item["bbox"]
        lon0 = int(math.floor(minx))
        lat0 = int(math.floor(miny))
        href = item["assets"]["map"]["href"]
        lookup[(lon0, lat0)] = href
    return lookup


def tile_key(lon: float, lat: float) -> tuple[int, int]:
    lon0 = int(math.floor(lon / 3.0) * 3)
    lat0 = int(math.floor(lat / 3.0) * 3)
    return lon0, lat0


def sample_pixels(mask_path: str, samples_per_class: int, seed: int) -> list[dict[str, object]]:
    rng = random.Random(seed)
    with rasterio.open(mask_path) as ds:
        mask = ds.read(1)
        transform = ds.transform
        crs = ds.crs
    rows, cols = np.where(mask == 1)
    grass_idx = list(range(len(rows)))
    rng.shuffle(grass_idx)
    grass_idx = grass_idx[:samples_per_class]

    nrows, ncols = mask.shape
    non_rows, non_cols = np.where(mask == 0)
    non_idx = list(range(len(non_rows)))
    rng.shuffle(non_idx)
    non_idx = non_idx[:samples_per_class]

    transformer = Transformer.from_crs(crs, "EPSG:4326", always_xy=True)
    samples: list[dict[str, object]] = []
    for idx in grass_idx:
        r, c = int(rows[idx]), int(cols[idx])
        x, y = rasterio.transform.xy(transform, r, c, offset="center")
        lon, lat = transformer.transform(x, y)
        samples.append({"row": r, "col": c, "mcd12_grass": 1, "lon": lon, "lat": lat})
    for idx in non_idx:
        r, c = int(non_rows[idx]), int(non_cols[idx])
        x, y = rasterio.transform.xy(transform, r, c, offset="center")
        lon, lat = transformer.transform(x, y)
        samples.append({"row": r, "col": c, "mcd12_grass": 0, "lon": lon, "lat": lat})
    rng.shuffle(samples)
    return samples


def read_esa_values(samples: list[dict[str, object]], lookup: dict[tuple[int, int], str]) -> list[dict[str, object]]:
    grouped: dict[tuple[int, int], list[int]] = {}
    for i, sample in enumerate(samples):
        key = tile_key(float(sample["lon"]), float(sample["lat"]))
        grouped.setdefault(key, []).append(i)

    out = samples
    signed_cache: dict[str, str] = {}
    for key, indices in grouped.items():
        href = lookup.get(key)
        if href is None:
            for i in indices:
                out[i]["esa_class"] = None
                out[i]["esa_grass"] = None
            continue
        if href not in signed_cache:
            response = requests.get(PC_SIGN, params={"href": href}, timeout=60)
            response.raise_for_status()
            signed_cache[href] = response.json()["href"]
        signed_href = signed_cache[href]
        with rasterio.open(signed_href) as ds:
            coords = [(float(out[i]["lon"]), float(out[i]["lat"])) for i in indices]
            values = [int(v[0]) for v in ds.sample(coords)]
        for i, value in zip(indices, values):
            out[i]["esa_class"] = value
            out[i]["esa_grass"] = int(value == ESA_GRASS_CLASS)
            out[i]["esa_href"] = href
    return out


def summarize(rows: list[dict[str, object]]) -> dict[str, object]:
    valid = [r for r in rows if r.get("esa_grass") is not None]
    tp = sum(1 for r in valid if r["mcd12_grass"] == 1 and r["esa_grass"] == 1)
    tn = sum(1 for r in valid if r["mcd12_grass"] == 0 and r["esa_grass"] == 0)
    fp = sum(1 for r in valid if r["mcd12_grass"] == 1 and r["esa_grass"] == 0)
    fn = sum(1 for r in valid if r["mcd12_grass"] == 0 and r["esa_grass"] == 1)
    total = len(valid)
    return {
        "valid_samples": total,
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
    lookup = item_lookup(items)
    samples = sample_pixels(args.mcd12_mask, args.samples_per_class, args.seed)
    rows = read_esa_values(samples, lookup)
    summary = summarize(rows)
    summary["esa_items_intersecting_bbox"] = len(items)
    summary["samples_per_class_requested"] = args.samples_per_class

    sample_path = out_dir / "mcd12q1_vs_esa_worldcover_2021_samples.csv"
    with sample_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=["row", "col", "mcd12_grass", "lon", "lat", "esa_class", "esa_grass", "esa_href"],
        )
        writer.writeheader()
        writer.writerows(rows)

    summary_path = out_dir / "mcd12q1_vs_esa_worldcover_2021_summary.json"
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
