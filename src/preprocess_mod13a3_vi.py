from __future__ import annotations

import argparse
import csv
import os
import re
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, os.path.abspath(".python_packages"))
import rasterio


DATE_RE = re.compile(r"_(\d{4})(\d{2})\d{2}T")
LAYERS = {
    "NDVI": "_1_km_monthly_NDVI_",
    "EVI": "_1_km_monthly_EVI_",
    "pixel_reliability": "_1_km_monthly_pixel_reliability_",
    "VI_Quality": "_1_km_monthly_VI_Quality_",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Apply MOD13A3 quality control and aggregate monthly NDVI/EVI."
    )
    parser.add_argument(
        "--raw-dirs",
        nargs="+",
        default=["data_raw/appeears_mod13a3_test", "data_raw/appeears_mod13a3"],
        help="Directories containing AppEEARS MOD13A3 GeoTIFF bundles.",
    )
    parser.add_argument(
        "--out-dir",
        default="data_interim/remote_sensing/mod13a3_vi",
        help="Output directory for annual/growing-season GeoTIFFs and QC summaries.",
    )
    parser.add_argument(
        "--years",
        nargs="+",
        type=int,
        default=list(range(2001, 2025)),
        help="Years to process.",
    )
    parser.add_argument(
        "--qc-mode",
        choices=["main", "strict"],
        default="main",
        help="main keeps pixel reliability 0/1 plus VI_Quality screening; strict keeps only reliability 0.",
    )
    return parser.parse_args()


def collect_files(raw_dirs: list[str]) -> dict[int, dict[int, dict[str, Path]]]:
    index: dict[int, dict[int, dict[str, Path]]] = defaultdict(lambda: defaultdict(dict))
    for raw_dir in raw_dirs:
        root = Path(raw_dir)
        if not root.exists():
            continue
        for path in root.rglob("*.tif"):
            match = DATE_RE.search(path.name)
            if not match:
                continue
            year = int(match.group(1))
            month = int(match.group(2))
            for layer, token in LAYERS.items():
                if token in path.name:
                    index[year][month][layer] = path
                    break
    return index


def find_lookup(raw_dirs: list[str]) -> Path | None:
    for raw_dir in raw_dirs:
        root = Path(raw_dir)
        if not root.exists():
            continue
        matches = sorted(root.rglob("*VI-Quality-lookup.csv"))
        if matches:
            return matches[0]
    return None


def allowed_vi_quality_values(lookup_path: Path | None) -> set[int] | None:
    if lookup_path is None:
        return None
    allowed: set[int] = set()
    with lookup_path.open("r", encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            modland = row.get("MODLAND", "")
            if "most probably cloudy" in modland:
                continue
            if row.get("Mixed Clouds") != "No":
                continue
            if row.get("Possible snow/ice") != "No":
                continue
            if row.get("Possible shadow") != "No":
                continue
            land_water = row.get("Land/Water Mask", "")
            if "Land" not in land_water:
                continue
            allowed.add(int(row["Value"]))
    return allowed


def read_band(path: Path) -> tuple[np.ndarray, dict]:
    with rasterio.open(path) as ds:
        array = ds.read(1)
        profile = ds.profile.copy()
    return array, profile


def valid_vi(raw: np.ndarray) -> np.ndarray:
    return (raw > -3000) & (raw < 10000)


def monthly_valid_mask(
    reliability_path: Path,
    vi_quality_path: Path,
    qc_mode: str,
    allowed_vi_values: set[int] | None,
) -> np.ndarray:
    reliability, _ = read_band(reliability_path)
    if qc_mode == "strict":
        mask = reliability == 0
    else:
        mask = (reliability == 0) | (reliability == 1)
    if allowed_vi_values is not None:
        vi_quality, _ = read_band(vi_quality_path)
        mask &= np.isin(vi_quality, list(allowed_vi_values))
    return mask


def nanmean_stack(stack: list[np.ndarray]) -> np.ndarray:
    data = np.stack(stack, axis=0)
    valid_count = np.sum(np.isfinite(data), axis=0)
    total = np.nansum(data, axis=0, dtype="float64")
    out = np.full(data.shape[1:], np.nan, dtype="float32")
    np.divide(total, valid_count, out=out, where=valid_count > 0)
    return out


def nanmax_stack(stack: list[np.ndarray]) -> np.ndarray:
    data = np.stack(stack, axis=0)
    all_nan = np.all(~np.isfinite(data), axis=0)
    safe = np.where(np.isfinite(data), data, -np.inf)
    out = np.max(safe, axis=0).astype("float32")
    out[all_nan] = np.nan
    return out


def write_float_tif(path: Path, array: np.ndarray, profile: dict) -> None:
    out_profile = profile.copy()
    out_profile.update(dtype="float32", count=1, nodata=np.nan, compress="deflate")
    path.parent.mkdir(parents=True, exist_ok=True)
    with rasterio.open(path, "w", **out_profile) as ds:
        ds.write(array.astype("float32"), 1)


def process_year(
    year: int,
    year_files: dict[int, dict[str, Path]],
    out_dir: Path,
    qc_mode: str,
    allowed_vi_values: set[int] | None,
) -> list[dict[str, object]]:
    missing = [
        (month, layer)
        for month in range(1, 13)
        for layer in LAYERS
        if layer not in year_files.get(month, {})
    ]
    if missing:
        raise RuntimeError(f"{year} has missing layer files: {missing[:10]}")

    summaries: list[dict[str, object]] = []
    cached_masks: dict[int, np.ndarray] = {}
    profile_ref: dict | None = None
    for variable in ["NDVI", "EVI"]:
        monthly: list[np.ndarray] = []
        growing: list[np.ndarray] = []
        for month in range(1, 13):
            files = year_files[month]
            raw, profile = read_band(files[variable])
            profile_ref = profile
            mask = cached_masks.get(month)
            if mask is None:
                mask = monthly_valid_mask(
                    files["pixel_reliability"],
                    files["VI_Quality"],
                    qc_mode,
                    allowed_vi_values,
                )
                cached_masks[month] = mask
            value = raw.astype("float32") * 0.0001
            value[~(mask & valid_vi(raw))] = np.nan
            monthly.append(value)
            if 4 <= month <= 10:
                growing.append(value)
            summaries.append(
                {
                    "year": year,
                    "month": month,
                    "variable": variable,
                    "qc_mode": qc_mode,
                    "valid_fraction": float(np.isfinite(value).mean()),
                }
            )

        assert profile_ref is not None
        outputs = {
            "annual_mean": nanmean_stack(monthly),
            "growing_mean": nanmean_stack(growing),
            "growing_max": nanmax_stack(growing),
        }
        for metric, array in outputs.items():
            out_path = out_dir / qc_mode / f"mod13a3_{variable.lower()}_{metric}_{year}_wgs84.tif"
            write_float_tif(out_path, array, profile_ref)
    return summaries


def main() -> None:
    args = parse_args()
    out_dir = Path(args.out_dir)
    index = collect_files(args.raw_dirs)
    lookup_path = find_lookup(args.raw_dirs)
    allowed_values = allowed_vi_quality_values(lookup_path)

    all_summaries: list[dict[str, object]] = []
    for year in args.years:
        summaries = process_year(year, index.get(year, {}), out_dir, args.qc_mode, allowed_values)
        all_summaries.extend(summaries)
        print(f"processed {year} ({args.qc_mode})")

    summary_path = out_dir / f"mod13a3_valid_fraction_{args.qc_mode}.csv"
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    with summary_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=["year", "month", "variable", "qc_mode", "valid_fraction"],
        )
        writer.writeheader()
        writer.writerows(all_summaries)
    print(f"wrote {summary_path}")


if __name__ == "__main__":
    main()
