from __future__ import annotations

import argparse
import csv
import json
import os
import sys
from dataclasses import dataclass
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / ".python_packages_cds"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / ".python_packages"))

import cdsapi


ROOT = Path(__file__).resolve().parents[1]
STUDY_AREA_WGS84 = ROOT / "data_interim" / "spatial_base" / "study_area_for_appeears_wgs84.geojson"
RAW_DIR = ROOT / "data_raw" / "cmip6" / "cds"
CHECK_DIR = ROOT / "outputs" / "checks"
STATUS_CSV = CHECK_DIR / "cmip6_cds_download_status.csv"


MODELS_TIER1 = [
    "hadgem3_gc31_ll",
    "inm_cm5_0",
    "inm_cm4_8",
    "ipsl_cm6a_lr",
    "miroc_es2l",
    "mpi_esm1_2_lr",
    "ukesm1_0_ll",
    "gfdl_esm4",
]

VARIABLES_CORE = [
    "near_surface_air_temperature",
    "precipitation",
    "daily_maximum_near_surface_air_temperature",
    "daily_minimum_near_surface_air_temperature",
    "surface_downwelling_shortwave_radiation",
]

VARIABLES_OPTIONAL = [
    # Available for too few selected GCMs in SSP126 to support the main ensemble.
    "near_surface_relative_humidity",
]

EXPERIMENT_MAP = {
    "historical": "historical",
    "ssp126": "ssp126",
    "ssp245": "ssp245",
    "ssp370": "ssp370",
    "ssp585": "ssp585",
}


@dataclass
class Task:
    experiment_label: str
    experiment: str
    model: str
    variable: str
    start_year: int
    end_year: int
    out_path: Path


def iter_rings(geometry: dict):
    gtype = geometry["type"]
    coords = geometry["coordinates"]
    polygons = [coords] if gtype == "Polygon" else coords
    for polygon in polygons:
        for ring in polygon:
            yield [(float(x), float(y)) for x, y, *_ in ring]


def study_area_bbox(buffer_deg: float = 1.0) -> list[float]:
    obj = json.loads(STUDY_AREA_WGS84.read_text(encoding="utf-8"))
    geoms = [f["geometry"] for f in obj["features"]] if obj["type"] == "FeatureCollection" else [obj.get("geometry", obj)]
    xs, ys = [], []
    for geom in geoms:
        for ring in iter_rings(geom):
            xs.extend(x for x, _ in ring)
            ys.extend(y for _, y in ring)
    west = max(-180.0, min(xs) - buffer_deg)
    east = min(180.0, max(xs) + buffer_deg)
    south = max(-90.0, min(ys) - buffer_deg)
    north = min(90.0, max(ys) + buffer_deg)
    return [north, west, south, east]


def build_tasks(experiment_label: str, variables: list[str], models: list[str], start: int, end: int, chunk_years: int, limit: int | None):
    experiment = EXPERIMENT_MAP.get(experiment_label, experiment_label)
    tasks: list[Task] = []
    for variable in variables:
        for model in models:
            y0 = start
            while y0 <= end:
                y1 = min(end, y0 + chunk_years - 1)
                out_dir = RAW_DIR / experiment_label / variable / model
                out_name = f"cmip6_monthly_{experiment_label}_{model}_{variable}_{y0}-{y1}.zip"
                tasks.append(Task(experiment_label, experiment, model, variable, y0, y1, out_dir / out_name))
                y0 = y1 + 1
    return tasks[:limit] if limit else tasks


def append_status(row: dict) -> None:
    CHECK_DIR.mkdir(parents=True, exist_ok=True)
    exists = STATUS_CSV.exists()
    with STATUS_CSV.open("a", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(row.keys()))
        if not exists:
            writer.writeheader()
        writer.writerow(row)


def make_client():
    url = os.environ.get("CDSAPI_URL")
    key = os.environ.get("CDSAPI_KEY")
    if url and key:
        return cdsapi.Client(url=url, key=key)
    return cdsapi.Client()


def run_task(client, task: Task, area: list[float]) -> dict:
    task.out_path.parent.mkdir(parents=True, exist_ok=True)
    if task.out_path.exists() and task.out_path.stat().st_size > 0:
        return {
            "status": "exists",
            "experiment_label": task.experiment_label,
            "experiment": task.experiment,
            "model": task.model,
            "variable": task.variable,
            "start_year": task.start_year,
            "end_year": task.end_year,
            "path": str(task.out_path),
            "bytes": task.out_path.stat().st_size,
            "error": "",
        }
    request = {
        "download_format": "zip",
        "temporal_resolution": "monthly",
        "experiment": task.experiment,
        "level": "single_levels",
        "variable": task.variable,
        "model": task.model,
        "year": [str(year) for year in range(task.start_year, task.end_year + 1)],
        "month": [f"{month:02d}" for month in range(1, 13)],
        "area": area,
    }
    try:
        client.retrieve("projections-cmip6", request, str(task.out_path))
        status = "downloaded"
        error = ""
    except Exception as exc:
        status = "failed"
        error = repr(exc)
    return {
        "status": status,
        "experiment_label": task.experiment_label,
        "experiment": task.experiment,
        "model": task.model,
        "variable": task.variable,
        "start_year": task.start_year,
        "end_year": task.end_year,
        "path": str(task.out_path),
        "bytes": task.out_path.stat().st_size if task.out_path.exists() else 0,
        "error": error,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--experiment", default="ssp126", choices=sorted(EXPERIMENT_MAP))
    parser.add_argument("--start", type=int, default=2030)
    parser.add_argument("--end", type=int, default=2100)
    parser.add_argument("--chunk-years", type=int, default=10)
    parser.add_argument("--models", nargs="*", default=MODELS_TIER1)
    parser.add_argument("--variables", nargs="*", default=VARIABLES_CORE)
    parser.add_argument("--limit", type=int, default=None, help="Run only the first N tasks for API testing.")
    args = parser.parse_args()

    area = study_area_bbox()
    tasks = build_tasks(args.experiment, args.variables, args.models, args.start, args.end, args.chunk_years, args.limit)
    client = make_client()
    for task in tasks:
        row = run_task(client, task, area)
        append_status(row)
        print(json.dumps(row, ensure_ascii=False))


if __name__ == "__main__":
    main()
