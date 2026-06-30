from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path


ROOT = Path.cwd()
PKG = ROOT / ".python_packages"
if PKG.exists():
    sys.path.insert(0, str(PKG))

from appeears_modis_task import BASE, download_bundle, load_geojson, login, session, status, wait  # noqa: E402


LAYERS = [
    {"product": "MCD12Q1.061", "layer": "LC_Type1"},
    {"product": "MCD12Q1.061", "layer": "LC_Type5"},
    {"product": "MCD12Q1.061", "layer": "QC"},
    {"product": "MCD12Q1.061", "layer": "LC_Prop1_Assessment"},
]


def submit_mcd12q1(token: str, start_year: int, end_year: int, task_name: str) -> dict:
    payload = {
        "task_type": "area",
        "task_name": task_name,
        "params": {
            "dates": [{"startDate": f"01-01-{start_year}", "endDate": f"12-31-{end_year}"}],
            "layers": LAYERS,
            "geo": load_geojson(),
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


def main() -> None:
    parser = argparse.ArgumentParser(description="Submit/monitor/download MCD12Q1 AppEEARS tasks.")
    parser.add_argument("--start-year", type=int, default=2001)
    parser.add_argument("--end-year", type=int, default=2001)
    parser.add_argument("--task-name", default=None)
    parser.add_argument("--task-id", default=None)
    parser.add_argument("--wait", action="store_true")
    parser.add_argument("--download", action="store_true")
    parser.add_argument("--out-dir", default="data_raw/appeears_mcd12q1")
    args = parser.parse_args()

    token = login()
    if args.task_id:
        if args.download:
            download_bundle(token, args.task_id, ROOT / args.out_dir / args.task_id)
        else:
            result = wait(token, args.task_id) if args.wait else status(token, args.task_id)
            print(json.dumps(result, indent=2))
        return

    task_name = args.task_name or f"nw_mcd12q1_landcover_{args.start_year}_{args.end_year}"
    result = submit_mcd12q1(token, args.start_year, args.end_year, task_name)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
