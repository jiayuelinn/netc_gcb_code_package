from __future__ import annotations

import csv
import json
import math
import re
import sys
import tempfile
import zipfile
from dataclasses import dataclass
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / ".python_packages_hdf"))

import h5py
import numpy as np


ROOT = Path(__file__).resolve().parents[1]
SECTOR_SCREENING = ROOT / "outputs" / "checks" / "edgar_agriculture_sector_screening.csv"
STUDY_AREA_WGS84 = ROOT / "data_interim" / "spatial_base" / "study_area_for_appeears_wgs84.geojson"
OUT_DIR = ROOT / "data_processed" / "emissions"
CHECK_DIR = ROOT / "outputs" / "checks"
OUT_TABLE = OUT_DIR / "edgar_agriculture_validation_2001_2024.csv"
OUT_SUMMARY = CHECK_DIR / "edgar_agriculture_validation_summary.csv"
YEARS = range(2001, 2025)


@dataclass(frozen=True)
class Sector:
    release: str
    substance: str
    sector_code: str
    zip_path: Path
    screening_role: str
    netc_use: str


def load_sectors() -> list[Sector]:
    with SECTOR_SCREENING.open(newline="", encoding="utf-8-sig") as fh:
        rows = list(csv.DictReader(fh))
    sectors = []
    for row in rows:
        sectors.append(
            Sector(
                release=row["release"],
                substance=row["substance"],
                sector_code=row["sector_code"],
                zip_path=Path(row["zip_path"]),
                screening_role=row["screening_role"],
                netc_use=row["netc_use"],
            )
        )
    return sectors


def iter_rings(geometry: dict) -> list[list[tuple[float, float]]]:
    rings: list[list[tuple[float, float]]] = []
    gtype = geometry["type"]
    coords = geometry["coordinates"]
    if gtype == "Polygon":
        polygons = [coords]
    elif gtype == "MultiPolygon":
        polygons = coords
    else:
        raise ValueError(f"Unsupported geometry type: {gtype}")
    for polygon in polygons:
        for ring in polygon:
            rings.append([(float(x), float(y)) for x, y, *_ in ring])
    return rings


def load_geometry() -> tuple[list[list[tuple[float, float]]], tuple[float, float, float, float]]:
    obj = json.loads(STUDY_AREA_WGS84.read_text(encoding="utf-8"))
    geoms = []
    if obj["type"] == "FeatureCollection":
        geoms = [feature["geometry"] for feature in obj["features"]]
    elif obj["type"] == "Feature":
        geoms = [obj["geometry"]]
    else:
        geoms = [obj]
    rings: list[list[tuple[float, float]]] = []
    for geom in geoms:
        rings.extend(iter_rings(geom))
    xs = [x for ring in rings for x, _ in ring]
    ys = [y for ring in rings for _, y in ring]
    return rings, (min(xs), min(ys), max(xs), max(ys))


def point_in_ring(xs: np.ndarray, ys: np.ndarray, ring: list[tuple[float, float]]) -> np.ndarray:
    # Vectorized ray casting. Ring is expected to be closed; works either way.
    rx = np.asarray([p[0] for p in ring], dtype="float64")
    ry = np.asarray([p[1] for p in ring], dtype="float64")
    if rx[0] != rx[-1] or ry[0] != ry[-1]:
        rx = np.r_[rx, rx[0]]
        ry = np.r_[ry, ry[0]]
    inside = np.zeros(xs.shape, dtype=bool)
    for i in range(len(rx) - 1):
        x1, y1 = rx[i], ry[i]
        x2, y2 = rx[i + 1], ry[i + 1]
        if y1 == y2:
            continue
        crosses = ((y1 > ys) != (y2 > ys)) & (xs < (x2 - x1) * (ys - y1) / (y2 - y1) + x1)
        inside ^= crosses
    return inside


def build_mask(lon: np.ndarray, lat: np.ndarray, bbox: tuple[float, float, float, float], rings: list[list[tuple[float, float]]]):
    minx, miny, maxx, maxy = bbox
    lon_idx = np.where((lon >= minx) & (lon <= maxx))[0]
    lat_idx = np.where((lat >= miny) & (lat <= maxy))[0]
    sub_lon = lon[lon_idx]
    sub_lat = lat[lat_idx]
    xx, yy = np.meshgrid(sub_lon, sub_lat)
    flat_x = xx.ravel()
    flat_y = yy.ravel()

    # Most study-area files here are dissolved polygons without holes. If holes exist,
    # even-odd aggregation across rings still gives the right result.
    inside_flat = np.zeros(flat_x.shape, dtype=bool)
    for ring in rings:
        rxs = [p[0] for p in ring]
        rys = [p[1] for p in ring]
        if max(rxs) < minx or min(rxs) > maxx or max(rys) < miny or min(rys) > maxy:
            continue
        inside_flat ^= point_in_ring(flat_x, flat_y, ring)
    mask = inside_flat.reshape((len(lat_idx), len(lon_idx)))
    return lat_idx, lon_idx, mask


def read_nc_from_zip(zip_path: Path, member: str) -> Path:
    with zipfile.ZipFile(zip_path) as zf:
        data = zf.read(member)
    tmp = tempfile.NamedTemporaryFile(delete=False, suffix=".nc")
    tmp.write(data)
    tmp.close()
    return Path(tmp.name)


def dataset_array(h5: h5py.File, candidates: tuple[str, ...]) -> np.ndarray:
    lower = {name.lower(): name for name in h5.keys()}
    for cand in candidates:
        if cand in lower:
            return np.asarray(h5[lower[cand]][:])
    raise KeyError(f"Cannot find any of {candidates}; available root datasets: {list(h5.keys())}")


def find_emission_dataset(h5: h5py.File, lat_len: int, lon_len: int) -> tuple[str, h5py.Dataset]:
    skip = {"lat", "latitude", "lon", "longitude", "time"}
    candidates = []
    for name, obj in h5.items():
        if not isinstance(obj, h5py.Dataset) or name.lower() in skip:
            continue
        shape = tuple(obj.shape)
        if shape == (lat_len, lon_len) or shape == (lon_len, lat_len) or shape == (1, lat_len, lon_len):
            candidates.append((name, obj))
    if len(candidates) != 1:
        detail = {name: getattr(obj, "shape", None) for name, obj in h5.items() if isinstance(obj, h5py.Dataset)}
        raise ValueError(f"Expected one emission dataset, found {len(candidates)}. Datasets: {detail}")
    return candidates[0]


def attr_to_text(value) -> str:
    if isinstance(value, bytes):
        return value.decode("utf-8", errors="replace")
    if isinstance(value, np.ndarray):
        if value.shape == ():
            return attr_to_text(value.item())
        return "|".join(attr_to_text(v) for v in value.tolist())
    return str(value)


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    CHECK_DIR.mkdir(parents=True, exist_ok=True)
    sectors = load_sectors()
    rings, bbox = load_geometry()
    rows = []
    mask_cache = None
    units_by_sector: dict[str, str] = {}
    cell_count = None

    for sector in sectors:
        with zipfile.ZipFile(sector.zip_path) as zf:
            members = {
                int(match.group(1)): name
                for name in zf.namelist()
                if (match := re.search(
                    rf"EDGAR_2025_GHG_{sector.substance}_(\d{{4}})_{sector.sector_code}_emi\.nc$", name
                ))
            }
        for year in YEARS:
            member = members.get(year)
            if member is None:
                raise FileNotFoundError(f"Missing {year} in {sector.zip_path}")
            nc_path = read_nc_from_zip(sector.zip_path, member)
            try:
                with h5py.File(nc_path, "r") as h5:
                    lon = dataset_array(h5, ("lon", "longitude"))
                    lat = dataset_array(h5, ("lat", "latitude"))
                    name, ds = find_emission_dataset(h5, len(lat), len(lon))
                    if mask_cache is None:
                        mask_cache = build_mask(lon, lat, bbox, rings)
                        cell_count = int(mask_cache[2].sum())
                    lat_idx, lon_idx, mask = mask_cache
                    lat_slice = slice(int(lat_idx.min()), int(lat_idx.max()) + 1)
                    lon_slice = slice(int(lon_idx.min()), int(lon_idx.max()) + 1)
                    arr = np.asarray(ds[lat_slice, lon_slice], dtype="float64")
                    fill_value = ds.attrs.get("_FillValue")
                    if fill_value is not None:
                        arr[arr == float(np.asarray(fill_value).reshape(-1)[0])] = np.nan
                    total = float(np.nansum(np.where(mask, arr, np.nan)))
                    units = attr_to_text(ds.attrs.get("units", "ton substance per cell per year"))
                    units_by_sector[f"{sector.substance}/{sector.sector_code}"] = units
                    rows.append(
                        {
                            "release": sector.release,
                            "substance": sector.substance,
                            "sector_code": sector.sector_code,
                            "year": year,
                            "emission_tonnes_substance": f"{total:.6f}",
                            "edgar_units": units,
                            "study_area_cells_0p1deg": cell_count,
                            "screening_role": sector.screening_role,
                            "netc_use": sector.netc_use,
                            "source_zip": str(sector.zip_path),
                            "source_member": member,
                            "emission_dataset": name,
                        }
                    )
            finally:
                try:
                    nc_path.unlink()
                except OSError:
                    pass

    with OUT_TABLE.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    summary = []
    for key in sorted({(r["substance"], r["sector_code"]) for r in rows}):
        sub, sector_code = key
        vals = [float(r["emission_tonnes_substance"]) for r in rows if r["substance"] == sub and r["sector_code"] == sector_code]
        summary.append(
            {
                "substance": sub,
                "sector_code": sector_code,
                "n_years": len(vals),
                "start_year": min(int(r["year"]) for r in rows if r["substance"] == sub and r["sector_code"] == sector_code),
                "end_year": max(int(r["year"]) for r in rows if r["substance"] == sub and r["sector_code"] == sector_code),
                "mean_tonnes_substance": f"{float(np.mean(vals)):.6f}",
                "min_tonnes_substance": f"{float(np.min(vals)):.6f}",
                "max_tonnes_substance": f"{float(np.max(vals)):.6f}",
                "edgar_units": units_by_sector[f"{sub}/{sector_code}"],
                "study_area_cells_0p1deg": cell_count,
            }
        )
    with OUT_SUMMARY.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(summary[0].keys()))
        writer.writeheader()
        writer.writerows(summary)

    print(f"wrote {OUT_TABLE}")
    print(f"wrote {OUT_SUMMARY}")


if __name__ == "__main__":
    main()
