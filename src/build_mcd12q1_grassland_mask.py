from __future__ import annotations

import argparse
import csv
import os
import re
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


DATE_RE = re.compile(r"_(\d{4})\d{4}T")
RULES = {
    "main_lc_type1_grass": "LC_Type1 == 10",
    "pft_lc_type5_grass": "LC_Type5 == 6",
    "intersection": "LC_Type1 == 10 AND LC_Type5 == 6",
    "union": "LC_Type1 == 10 OR LC_Type5 == 6",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build annual 1 km grassland masks from MCD12Q1.")
    parser.add_argument(
        "--raw-dirs",
        nargs="+",
        default=["data_raw/appeears_mcd12q1_test", "data_raw/appeears_mcd12q1"],
    )
    parser.add_argument(
        "--template",
        default="data_interim/spatial_base/study_area_mask_1km_epsg6933.tif",
    )
    parser.add_argument(
        "--out-dir",
        default="data_interim/landcover/mcd12q1_grassland_1km_epsg6933",
    )
    parser.add_argument("--threshold", type=float, default=0.5)
    return parser.parse_args()


def collect_files(raw_dirs: list[str]) -> dict[int, dict[str, Path]]:
    index: dict[int, dict[str, Path]] = {}
    for raw_dir in raw_dirs:
        root = Path(raw_dir)
        if not root.exists():
            continue
        for path in root.rglob("*.tif"):
            match = DATE_RE.search(path.name)
            if not match:
                continue
            year = int(match.group(1))
            index.setdefault(year, {})
            if "LC_Type1" in path.name:
                index[year]["LC_Type1"] = path
            elif "LC_Type5" in path.name:
                index[year]["LC_Type5"] = path
            elif "_QC_" in path.name:
                index[year]["QC"] = path
            elif "LC_Prop1_Assessment" in path.name:
                index[year]["LC_Prop1_Assessment"] = path
    return index


def read_layer(path: Path) -> tuple[np.ndarray, dict]:
    with rasterio.open(path) as ds:
        array = ds.read(1)
        profile = ds.profile.copy()
        profile["transform"] = ds.transform
        profile["crs"] = ds.crs
    return array, profile


def make_source_masks(lc1: np.ndarray, lc5: np.ndarray) -> dict[str, np.ndarray]:
    main = lc1 == 10
    pft = lc5 == 6
    valid = (lc1 != 255) & (lc5 != 255)
    masks = {
        "main_lc_type1_grass": main,
        "pft_lc_type5_grass": pft,
        "intersection": main & pft,
        "union": main | pft,
    }
    out: dict[str, np.ndarray] = {}
    for name, mask in masks.items():
        array = np.full(lc1.shape, np.nan, dtype="float32")
        array[valid] = 0.0
        array[mask & valid] = 1.0
        out[name] = array
    return out


def reproject_fraction(
    source: np.ndarray,
    source_profile: dict,
    template_profile: dict,
    study_mask: np.ndarray,
) -> np.ndarray:
    destination = np.full((template_profile["height"], template_profile["width"]), np.nan, dtype="float32")
    reproject(
        source=source,
        destination=destination,
        src_transform=source_profile["transform"],
        src_crs=source_profile["crs"],
        src_nodata=np.nan,
        dst_transform=template_profile["transform"],
        dst_crs=template_profile["crs"],
        dst_nodata=np.nan,
        resampling=Resampling.average,
    )
    destination[study_mask == 0] = np.nan
    destination = np.clip(destination, 0, 1)
    return destination.astype("float32")


def write_tif(path: Path, array: np.ndarray, template_profile: dict, dtype: str, nodata) -> None:
    profile = template_profile.copy()
    profile.update(dtype=dtype, count=1, nodata=nodata, compress="deflate")
    path.parent.mkdir(parents=True, exist_ok=True)
    with rasterio.open(path, "w", **profile) as ds:
        ds.write(array.astype(dtype), 1)


def main() -> None:
    args = parse_args()
    out_dir = Path(args.out_dir)
    index = collect_files(args.raw_dirs)
    years = list(range(2001, 2025))
    missing = [year for year in years if "LC_Type1" not in index.get(year, {}) or "LC_Type5" not in index.get(year, {})]
    if missing:
        raise RuntimeError(f"Missing LC_Type1/LC_Type5 files for years: {missing}")

    with rasterio.open(args.template) as template:
        template_profile = template.profile.copy()
        template_profile["crs"] = CRS.from_epsg(6933)
        study_mask = template.read(1)

    area_rows: list[dict[str, object]] = []
    previous_binary: dict[str, np.ndarray] = {}
    transition_rows: list[dict[str, object]] = []

    for year in years:
        lc1, lc1_profile = read_layer(index[year]["LC_Type1"])
        lc5, _ = read_layer(index[year]["LC_Type5"])
        source_masks = make_source_masks(lc1, lc5)
        for rule_name, source_mask in source_masks.items():
            fraction = reproject_fraction(source_mask, lc1_profile, template_profile, study_mask)
            binary = np.where(np.isfinite(fraction) & (fraction >= args.threshold), 1, 0).astype("uint8")
            binary[study_mask == 0] = 0

            fraction_path = out_dir / rule_name / "fraction" / f"mcd12q1_{rule_name}_fraction_{year}_epsg6933_1km.tif"
            binary_path = out_dir / rule_name / "binary" / f"mcd12q1_{rule_name}_binary_{year}_epsg6933_1km.tif"
            write_tif(fraction_path, fraction, template_profile, "float32", np.nan)
            write_tif(binary_path, binary, template_profile, "uint8", 0)

            area_rows.append(
                {
                    "year": year,
                    "rule": rule_name,
                    "rule_expression": RULES[rule_name],
                    "threshold": args.threshold,
                    "fraction_area_km2": float(np.nansum(fraction)),
                    "binary_area_km2": int(np.sum(binary == 1)),
                }
            )

            if rule_name in previous_binary:
                prev = previous_binary[rule_name]
                valid = study_mask == 1
                gain = int(np.sum((prev == 0) & (binary == 1) & valid))
                loss = int(np.sum((prev == 1) & (binary == 0) & valid))
                stable_grass = int(np.sum((prev == 1) & (binary == 1) & valid))
                stable_non_grass = int(np.sum((prev == 0) & (binary == 0) & valid))
                transition_rows.append(
                    {
                        "from_year": year - 1,
                        "to_year": year,
                        "rule": rule_name,
                        "gain_km2": gain,
                        "loss_km2": loss,
                        "stable_grass_km2": stable_grass,
                        "stable_non_grass_km2": stable_non_grass,
                        "net_change_km2": gain - loss,
                    }
                )
            previous_binary[rule_name] = binary
        print(f"processed {year}")

    out_dir.mkdir(parents=True, exist_ok=True)
    with (out_dir / "mcd12q1_grassland_area_by_year.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "year",
                "rule",
                "rule_expression",
                "threshold",
                "fraction_area_km2",
                "binary_area_km2",
            ],
        )
        writer.writeheader()
        writer.writerows(area_rows)
    with (out_dir / "mcd12q1_grassland_transition_by_year.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "from_year",
                "to_year",
                "rule",
                "gain_km2",
                "loss_km2",
                "stable_grass_km2",
                "stable_non_grass_km2",
                "net_change_km2",
            ],
        )
        writer.writeheader()
        writer.writerows(transition_rows)
    print(f"wrote {out_dir}")


if __name__ == "__main__":
    main()
