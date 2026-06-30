from __future__ import annotations

import argparse
import csv
import os
from pathlib import Path

import numpy as np

proj_data = Path(".python_packages/rasterio/proj_data").resolve()
if proj_data.exists():
    os.environ.setdefault("PROJ_LIB", str(proj_data))
    os.environ.setdefault("PROJ_DATA", str(proj_data))

import rasterio


DEPTHS = {
    "0-5cm": 5,
    "5-15cm": 10,
    "15-30cm": 15,
    "30-60cm": 30,
    "60-100cm": 40,
}
DEPTH_SETS = {
    "0_30cm": ["0-5cm", "5-15cm", "15-30cm"],
    "0_100cm": ["0-5cm", "5-15cm", "15-30cm", "30-60cm", "60-100cm"],
}
STATS = ["mean", "Q0.05", "Q0.5", "Q0.95", "uncertainty"]
CONVERSION_FACTORS = {
    "soc": 10.0,  # dg/kg -> g/kg
    "bdod": 100.0,  # cg/cm3 -> kg/dm3
    "phh2o": 10.0,  # pH x 10 -> pH
    "sand": 10.0,  # g/kg -> %
    "silt": 10.0,
    "clay": 10.0,
    "ocs": 10.0,  # t/ha -> kg/m2
}
DEPTH_WEIGHTED_PROPERTIES = ["soc", "bdod", "phh2o", "sand", "silt", "clay"]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build 0-30 cm and 0-100 cm SoilGrids depth aggregates.")
    parser.add_argument("--in-root", default="data_interim/soilgrids/soilgrids_1km_epsg6933")
    parser.add_argument("--out-root", default="data_processed/soil/soilgrids_depth_aggregates_1km_epsg6933")
    parser.add_argument("--summary", default="outputs/checks/soilgrids_depth_aggregate_summary.csv")
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def read_layer(path: Path) -> tuple[np.ndarray, dict]:
    with rasterio.open(path) as ds:
        return ds.read(1).astype("float32"), ds.profile.copy()


def write_tif(path: Path, data: np.ndarray, profile: dict, overwrite: bool) -> None:
    if path.exists() and not overwrite:
        return
    out_profile = profile.copy()
    out_profile.update(dtype="float32", count=1, nodata=np.nan, compress="deflate")
    path.parent.mkdir(parents=True, exist_ok=True)
    with rasterio.open(path, "w", **out_profile) as dst:
        dst.write(data.astype("float32"), 1)


def convert(prop: str, raw: np.ndarray) -> np.ndarray:
    return raw / CONVERSION_FACTORS[prop]


def find_layer(in_root: Path, prop: str, depth: str, stat: str) -> Path:
    path = in_root / prop / f"{prop}_{depth}_{stat}_epsg6933_1km.tif"
    if not path.exists():
        raise FileNotFoundError(path)
    return path


def weighted_depth_mean(in_root: Path, prop: str, stat: str, depth_set: str) -> tuple[np.ndarray, dict]:
    arrays: list[np.ndarray] = []
    weights: list[float] = []
    profile: dict | None = None
    for depth in DEPTH_SETS[depth_set]:
        arr, profile = read_layer(find_layer(in_root, prop, depth, stat))
        arrays.append(convert(prop, arr))
        weights.append(float(DEPTHS[depth]))
    stack = np.stack(arrays, axis=0)
    w = np.array(weights, dtype="float32")[:, None, None]
    valid = np.isfinite(stack)
    numerator = np.nansum(np.where(valid, stack * w, np.nan), axis=0)
    denominator = np.sum(np.where(valid, w, 0), axis=0)
    out = np.full(stack.shape[1:], np.nan, dtype="float32")
    np.divide(numerator, denominator, out=out, where=denominator > 0)
    assert profile is not None
    return out, profile


def derived_scs(in_root: Path, stat: str, depth_set: str) -> tuple[np.ndarray, dict]:
    parts: list[np.ndarray] = []
    profile: dict | None = None
    for depth in DEPTH_SETS[depth_set]:
        soc_raw, profile = read_layer(find_layer(in_root, "soc", depth, stat))
        bdod_raw, _ = read_layer(find_layer(in_root, "bdod", depth, stat))
        soc_g_kg = convert("soc", soc_raw)
        bd_kg_dm3 = convert("bdod", bdod_raw)
        depth_m = DEPTHS[depth] / 100.0
        # kg C m-2 = (g C kg-1 / 1000) * (kg soil m-3) * depth_m.
        # SoilGrids bdod conventional unit kg dm-3 equals 1000 kg m-3.
        stock = (soc_g_kg / 1000.0) * (bd_kg_dm3 * 1000.0) * depth_m
        parts.append(stock.astype("float32"))
    stack = np.stack(parts, axis=0)
    out = np.nansum(stack, axis=0).astype("float32")
    out[np.all(~np.isfinite(stack), axis=0)] = np.nan
    assert profile is not None
    return out, profile


def summarize(path: Path, data: np.ndarray, variable: str, unit: str) -> dict[str, object]:
    valid = np.isfinite(data)
    values = data[valid]
    return {
        "variable": variable,
        "unit": unit,
        "path": str(path),
        "valid_pixels": int(values.size),
        "mean": float(np.nanmean(values)) if values.size else np.nan,
        "p05": float(np.nanpercentile(values, 5)) if values.size else np.nan,
        "p95": float(np.nanpercentile(values, 95)) if values.size else np.nan,
    }


def main() -> None:
    args = parse_args()
    in_root = Path(args.in_root)
    out_root = Path(args.out_root)
    rows: list[dict[str, object]] = []

    units = {
        "soc": "g kg-1",
        "bdod": "kg dm-3",
        "phh2o": "pH",
        "sand": "%",
        "silt": "%",
        "clay": "%",
        "scs": "kg C m-2",
        "ocs": "kg C m-2",
    }

    for prop in DEPTH_WEIGHTED_PROPERTIES:
        for depth_set in DEPTH_SETS:
            for stat in STATS:
                data, profile = weighted_depth_mean(in_root, prop, stat, depth_set)
                variable = f"{prop}_{depth_set}_{stat}"
                out_path = out_root / prop / f"{variable}_epsg6933_1km.tif"
                write_tif(out_path, data, profile, args.overwrite)
                unit = "SoilGrids uncertainty index (raw/10)" if stat == "uncertainty" else units[prop]
                rows.append(summarize(out_path, data, variable, unit))
                print(variable)

    for stat in ["mean", "Q0.05", "Q0.5", "Q0.95"]:
        for depth_set in DEPTH_SETS:
            data, profile = derived_scs(in_root, stat, depth_set)
            variable = f"scs_soc_bdod_derived_{depth_set}_{stat}"
            out_path = out_root / "scs_derived" / f"{variable}_epsg6933_1km.tif"
            write_tif(out_path, data, profile, args.overwrite)
            rows.append(summarize(out_path, data, variable, units["scs"]))
            print(variable)

    for stat in STATS:
        data, profile = read_layer(in_root / "ocs" / f"ocs_0-30cm_{stat}_epsg6933_1km.tif")
        data = convert("ocs", data)
        variable = f"ocs_direct_0_30cm_{stat}"
        out_path = out_root / "ocs_direct" / f"{variable}_epsg6933_1km.tif"
        write_tif(out_path, data, profile, args.overwrite)
        unit = "SoilGrids uncertainty index (raw/10)" if stat == "uncertainty" else units["ocs"]
        rows.append(summarize(out_path, data, variable, unit))
        print(variable)

    summary = Path(args.summary)
    summary.parent.mkdir(parents=True, exist_ok=True)
    with summary.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["variable", "unit", "path", "valid_pixels", "mean", "p05", "p95"])
        writer.writeheader()
        writer.writerows(rows)
    print(f"wrote {summary}")


if __name__ == "__main__":
    main()
