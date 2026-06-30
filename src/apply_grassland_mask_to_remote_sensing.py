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
from rasterio.warp import Resampling, reproject


MOD13_YEAR_RE = re.compile(r"_(\d{4})_epsg6933_1km\.tif$")
MOD17_YEAR_RE = re.compile(r"_(\d{4})0101T")
MOD13_NAME_RE = re.compile(r"mod13a3_(ndvi|evi)_(annual_mean|growing_mean|growing_max)_(\d{4})")
MASK_NAME = "mcd12q1_{rule}_binary_{year}_epsg6933_1km.tif"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Overlay annual grassland masks on MOD13A3 VI and MOD17A3HGF NPP products."
    )
    parser.add_argument(
        "--template",
        default="data_interim/spatial_base/study_area_mask_1km_epsg6933.tif",
        help="1 km study-area template raster.",
    )
    parser.add_argument(
        "--mask-root",
        default="data_interim/landcover/mcd12q1_grassland_1km_epsg6933",
        help="Root containing annual MCD12Q1 grassland masks.",
    )
    parser.add_argument(
        "--mod13-root",
        default="data_interim/remote_sensing/mod13a3_vi_1km_epsg6933",
        help="Root containing reprojected MOD13A3 annual products.",
    )
    parser.add_argument(
        "--mod17-raw-dirs",
        nargs="+",
        default=["data_raw/appeears_mod17"],
        help="Directories containing AppEEARS MOD17A3HGF GeoTIFF bundles.",
    )
    parser.add_argument(
        "--mod17-interim-root",
        default="data_interim/remote_sensing/mod17_npp_1km_epsg6933",
        help="Output root for reprojected MOD17 NPP.",
    )
    parser.add_argument(
        "--out-root",
        default="data_processed/remote_sensing/grassland_masked",
        help="Output root for grassland-masked remote-sensing products.",
    )
    parser.add_argument(
        "--summary",
        default="outputs/checks/remote_sensing_grassland_overlay_summary.csv",
        help="CSV summary of masked pixels and simple annual statistics.",
    )
    parser.add_argument("--years", nargs="+", type=int, default=list(range(2001, 2025)))
    parser.add_argument("--mask-rules", nargs="+", default=["main_lc_type1_grass"])
    parser.add_argument("--mod13-modes", nargs="+", default=["main", "strict"])
    parser.add_argument(
        "--mod17-max-filled-qc",
        type=int,
        default=None,
        help=(
            "Optional maximum allowed MOD17A3HGF Npp_QC value. "
            "Npp_QC is percent gap-filled LAI/FPAR days, so lower is better. "
            "By default, the main run keeps valid NPP values and records QC as a diagnostic."
        ),
    )
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def read_template(path: str) -> tuple[dict, np.ndarray]:
    with rasterio.open(path) as ds:
        profile = ds.profile.copy()
        profile["crs"] = CRS.from_epsg(6933)
        study_mask = ds.read(1)
    return profile, study_mask


def read_mask(mask_root: Path, rule: str, year: int) -> np.ndarray:
    path = mask_root / rule / "binary" / MASK_NAME.format(rule=rule, year=year)
    if not path.exists():
        raise FileNotFoundError(f"Missing grassland mask: {path}")
    with rasterio.open(path) as ds:
        return ds.read(1) == 1


def write_float_tif(path: Path, array: np.ndarray, profile: dict, overwrite: bool) -> None:
    if path.exists() and not overwrite:
        return
    out_profile = profile.copy()
    out_profile.update(dtype="float32", count=1, nodata=np.nan, compress="deflate")
    path.parent.mkdir(parents=True, exist_ok=True)
    with rasterio.open(path, "w", **out_profile) as ds:
        ds.write(array.astype("float32"), 1)


def summarize(
    dataset: str,
    variable: str,
    metric: str,
    qc_mode: str,
    rule: str,
    year: int,
    array: np.ndarray,
    grass_mask: np.ndarray,
) -> dict[str, object]:
    valid = np.isfinite(array)
    values = array[valid]
    if values.size:
        mean = float(np.nanmean(values))
        median = float(np.nanmedian(values))
        p05 = float(np.nanpercentile(values, 5))
        p95 = float(np.nanpercentile(values, 95))
    else:
        mean = median = p05 = p95 = np.nan
    return {
        "dataset": dataset,
        "variable": variable,
        "metric": metric,
        "qc_mode": qc_mode,
        "mask_rule": rule,
        "year": year,
        "grass_pixels": int(np.sum(grass_mask)),
        "valid_grass_pixels": int(np.sum(valid)),
        "valid_fraction_in_grass": float(np.sum(valid) / np.sum(grass_mask)) if np.sum(grass_mask) else np.nan,
        "mean": mean,
        "median": median,
        "p05": p05,
        "p95": p95,
    }


def process_mod13(
    mod13_root: Path,
    out_root: Path,
    mask_root: Path,
    template_profile: dict,
    years: list[int],
    modes: list[str],
    rules: list[str],
    overwrite: bool,
) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    for mode in modes:
        files = sorted((mod13_root / mode).glob("*.tif"))
        if not files:
            raise RuntimeError(f"No MOD13A3 files found in {mod13_root / mode}")
        for src_path in files:
            year_match = MOD13_YEAR_RE.search(src_path.name)
            name_match = MOD13_NAME_RE.search(src_path.name)
            if not year_match or not name_match:
                continue
            year = int(year_match.group(1))
            if year not in years:
                continue
            variable, metric, _ = name_match.groups()
            with rasterio.open(src_path) as ds:
                data = ds.read(1).astype("float32")
            for rule in rules:
                grass_mask = read_mask(mask_root, rule, year)
                masked = data.copy()
                masked[~grass_mask] = np.nan
                out_path = (
                    out_root
                    / "mod13a3_vi"
                    / mode
                    / rule
                    / src_path.name.replace("_epsg6933_1km.tif", f"_{rule}_grassland.tif")
                )
                write_float_tif(out_path, masked, template_profile, overwrite)
                rows.append(summarize("MOD13A3.061", variable, metric, mode, rule, year, masked, grass_mask))
        print(f"MOD13A3 {mode}: done")
    return rows


def collect_mod17_files(raw_dirs: list[str]) -> dict[int, dict[str, Path]]:
    index: dict[int, dict[str, Path]] = {}
    for raw_dir in raw_dirs:
        root = Path(raw_dir)
        if not root.exists():
            continue
        for path in root.rglob("*.tif"):
            match = MOD17_YEAR_RE.search(path.name)
            if not match:
                continue
            year = int(match.group(1))
            index.setdefault(year, {})
            if "_Npp_500m_" in path.name:
                index[year]["npp"] = path
            elif "_Npp_QC_500m_" in path.name:
                index[year]["qc"] = path
    return index


def reproject_mod17_year(
    npp_path: Path,
    qc_path: Path,
    template_profile: dict,
    study_mask: np.ndarray,
    max_filled_qc: int | None,
) -> np.ndarray:
    with rasterio.open(npp_path) as npp_ds, rasterio.open(qc_path) as qc_ds:
        npp_raw = npp_ds.read(1)
        qc = qc_ds.read(1)
        npp = npp_raw.astype("float32") * 0.0001
        valid = (npp_raw != npp_ds.nodata) & (npp_raw >= -30000) & (npp_raw <= 32700)
        if max_filled_qc is not None:
            valid &= (qc != qc_ds.nodata) & (qc <= max_filled_qc)
        npp[~valid] = np.nan
        destination = np.full((template_profile["height"], template_profile["width"]), np.nan, dtype="float32")
        reproject(
            source=npp,
            destination=destination,
            src_transform=npp_ds.transform,
            src_crs=npp_ds.crs,
            src_nodata=np.nan,
            dst_transform=template_profile["transform"],
            dst_crs=template_profile["crs"],
            dst_nodata=np.nan,
            resampling=Resampling.average,
        )
    destination[study_mask == 0] = np.nan
    return destination.astype("float32")


def process_mod17(
    raw_dirs: list[str],
    interim_root: Path,
    out_root: Path,
    mask_root: Path,
    template_profile: dict,
    study_mask: np.ndarray,
    years: list[int],
    rules: list[str],
    max_filled_qc: int | None,
    overwrite: bool,
) -> list[dict[str, object]]:
    index = collect_mod17_files(raw_dirs)
    missing = [year for year in years if "npp" not in index.get(year, {}) or "qc" not in index.get(year, {})]
    if missing:
        raise RuntimeError(f"Missing MOD17 NPP/QC files for years: {missing}")
    rows: list[dict[str, object]] = []
    qc_mode = "valid_range" if max_filled_qc is None else f"qc_le{max_filled_qc}"
    for year in years:
        interim_path = interim_root / qc_mode / f"mod17a3hgf_npp_{qc_mode}_{year}_epsg6933_1km.tif"
        if interim_path.exists() and not overwrite:
            with rasterio.open(interim_path) as ds:
                npp = ds.read(1).astype("float32")
        else:
            npp = reproject_mod17_year(
                index[year]["npp"],
                index[year]["qc"],
                template_profile,
                study_mask,
                max_filled_qc,
            )
            write_float_tif(interim_path, npp, template_profile, overwrite=True)
        for rule in rules:
            grass_mask = read_mask(mask_root, rule, year)
            masked = npp.copy()
            masked[~grass_mask] = np.nan
            out_path = out_root / "mod17_npp" / qc_mode / rule / f"mod17a3hgf_npp_{qc_mode}_{year}_{rule}_grassland.tif"
            write_float_tif(out_path, masked, template_profile, overwrite)
            rows.append(summarize("MOD17A3HGF.061", "npp", "annual", qc_mode, rule, year, masked, grass_mask))
        print(f"MOD17A3HGF {year}: done")
    return rows


def write_summary(path: Path, rows: list[dict[str, object]]) -> None:
    fieldnames = [
        "dataset",
        "variable",
        "metric",
        "qc_mode",
        "mask_rule",
        "year",
        "grass_pixels",
        "valid_grass_pixels",
        "valid_fraction_in_grass",
        "mean",
        "median",
        "p05",
        "p95",
    ]
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    args = parse_args()
    template_profile, study_mask = read_template(args.template)
    mask_root = Path(args.mask_root)
    out_root = Path(args.out_root)
    years = sorted(set(args.years))

    rows: list[dict[str, object]] = []
    rows.extend(
        process_mod13(
            Path(args.mod13_root),
            out_root,
            mask_root,
            template_profile,
            years,
            args.mod13_modes,
            args.mask_rules,
            args.overwrite,
        )
    )
    rows.extend(
        process_mod17(
            args.mod17_raw_dirs,
            Path(args.mod17_interim_root),
            out_root,
            mask_root,
            template_profile,
            study_mask,
            years,
            args.mask_rules,
            args.mod17_max_filled_qc,
            args.overwrite,
        )
    )
    write_summary(Path(args.summary), rows)
    print(f"wrote {args.summary}")


if __name__ == "__main__":
    main()
