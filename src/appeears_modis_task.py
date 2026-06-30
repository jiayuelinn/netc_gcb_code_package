from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path
from typing import Any


ROOT = Path.cwd()
PKG = ROOT / ".python_packages"
if PKG.exists():
    sys.path.insert(0, str(PKG))

import requests  # noqa: E402
from requests.auth import HTTPBasicAuth  # noqa: E402
from requests.adapters import HTTPAdapter  # noqa: E402
from urllib3.util.retry import Retry  # noqa: E402


BASE = "https://appeears.earthdatacloud.nasa.gov/api"
BBOX = [73.0, 31.0, 127.0, 54.0]
DEFAULT_GEOJSON = ROOT / "data_interim" / "spatial_base" / "study_area_for_appeears_wgs84.geojson"


def session() -> requests.Session:
    retry = Retry(
        total=8,
        connect=8,
        read=8,
        backoff_factor=2,
        status_forcelist=[429, 500, 502, 503, 504],
        allowed_methods=["GET", "POST"],
    )
    s = requests.Session()
    s.mount("https://", HTTPAdapter(max_retries=retry))
    return s


def login() -> str:
    username = os.environ.get("EARTHDATA_USERNAME")
    password = os.environ.get("EARTHDATA_PASSWORD")
    if not username or not password:
        raise RuntimeError("Set EARTHDATA_USERNAME and EARTHDATA_PASSWORD.")
    response = session().post(f"{BASE}/login", auth=HTTPBasicAuth(username, password), timeout=60)
    response.raise_for_status()
    return response.json()["token"]


def bbox_geojson() -> dict[str, Any]:
    west, south, east, north = BBOX
    return {
        "type": "FeatureCollection",
        "features": [
            {
                "type": "Feature",
                "properties": {"id": "northwest_bbox"},
                "geometry": {
                    "type": "Polygon",
                    "coordinates": [
                        [
                            [west, south],
                            [east, south],
                            [east, north],
                            [west, north],
                            [west, south],
                        ]
                    ],
                },
            }
        ],
    }


def load_geojson(path: Path | None = None) -> dict[str, Any]:
    path = path or DEFAULT_GEOJSON
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    return bbox_geojson()


def submit_mod17(token: str, start_year: int, end_year: int, task_name: str, geojson_path: Path | None = None) -> dict[str, Any]:
    payload = {
        "task_type": "area",
        "task_name": task_name,
        "params": {
            "dates": [{"startDate": f"01-01-{start_year}", "endDate": f"12-31-{end_year}"}],
            "layers": [
                {"product": "MOD17A3HGF.061", "layer": "Npp_500m"},
                {"product": "MOD17A3HGF.061", "layer": "Npp_QC_500m"},
            ],
            "geo": load_geojson(geojson_path),
            "output": {
                "format": {"type": "geotiff", "filename_date": "calendar"},
                "projection": "geographic",
            },
        },
    }
    headers = {"Authorization": f"Bearer {token}", "Content-Type": "application/json"}
    response = session().post(f"{BASE}/task", headers=headers, json=payload, timeout=120)
    if response.status_code >= 400:
        print(json.dumps(payload, ensure_ascii=False, indent=2))
        print(response.text)
    response.raise_for_status()
    return response.json()


def status(token: str, task_id: str) -> dict[str, Any]:
    response = session().get(f"{BASE}/task/{task_id}", headers={"Authorization": f"Bearer {token}"}, timeout=60)
    response.raise_for_status()
    return response.json()


def bundle(token: str, task_id: str) -> dict[str, Any]:
    response = session().get(f"{BASE}/bundle/{task_id}", headers={"Authorization": f"Bearer {token}"}, timeout=120)
    response.raise_for_status()
    return response.json()


def download_bundle(token: str, task_id: str, out_dir: Path) -> None:
    info = bundle(token, task_id)
    out_dir.mkdir(parents=True, exist_ok=True)
    manifest = out_dir / f"{task_id}_bundle_manifest.json"
    manifest.write_text(json.dumps(info, ensure_ascii=False, indent=2), encoding="utf-8")
    headers = {"Authorization": f"Bearer {token}"}
    for item in info.get("files", []):
        file_id = item["file_id"]
        file_name = item["file_name"]
        target = out_dir / file_name
        target.parent.mkdir(parents=True, exist_ok=True)
        if target.exists() and target.stat().st_size == item.get("file_size"):
            print(f"exists {target}")
            continue
        response = session().get(f"{BASE}/bundle/{task_id}/{file_id}", headers=headers, timeout=300, stream=True)
        response.raise_for_status()
        with target.open("wb") as f:
            for chunk in response.iter_content(chunk_size=1024 * 1024):
                if chunk:
                    f.write(chunk)
        expected = item.get("sha256")
        if expected:
            digest = hashlib.sha256(target.read_bytes()).hexdigest()
            if digest != expected:
                raise RuntimeError(f"Checksum mismatch for {target}: {digest} != {expected}")
        print(target)


def wait(token: str, task_id: str, poll_seconds: int = 60, max_polls: int = 120) -> dict[str, Any]:
    current: dict[str, Any] = {}
    for _ in range(max_polls):
        current = status(token, task_id)
        state = current.get("status")
        print(f"status={state}")
        if state in {"done", "error"}:
            return current
        time.sleep(poll_seconds)
    return current


def main() -> None:
    parser = argparse.ArgumentParser(description="Submit or monitor AppEEARS MODIS tasks.")
    parser.add_argument("--start-year", type=int, default=2001)
    parser.add_argument("--end-year", type=int, default=2001)
    parser.add_argument("--task-name", default=None)
    parser.add_argument("--geojson", default=None)
    parser.add_argument("--wait", action="store_true")
    parser.add_argument("--task-id", default=None)
    parser.add_argument("--download", action="store_true")
    parser.add_argument("--out-dir", default="data_raw/appeears")
    args = parser.parse_args()

    token = login()
    if args.task_id:
        if args.download:
            download_bundle(token, args.task_id, ROOT / args.out_dir / args.task_id)
        else:
            result = wait(token, args.task_id) if args.wait else status(token, args.task_id)
            print(json.dumps(result, indent=2))
        return

    task_name = args.task_name or f"nw_mod17a3hgf_{args.start_year}_{args.end_year}"
    result = submit_mod17(token, args.start_year, args.end_year, task_name, Path(args.geojson) if args.geojson else None)
    print(json.dumps(result, indent=2))
    if args.wait:
        final = wait(token, result["task_id"])
        print(json.dumps(final, indent=2))


if __name__ == "__main__":
    main()
