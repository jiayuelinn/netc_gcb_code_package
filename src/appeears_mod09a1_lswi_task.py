from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Any


ROOT = Path.cwd()
PKG = ROOT / ".python_packages"
if PKG.exists():
    sys.path.insert(0, str(PKG))

from appeears_modis_task import BASE, download_bundle, load_geojson, login, session, status, wait  # noqa: E402


LAYERS = [
    {"product": "MOD09A1.061", "layer": "sur_refl_b02"},
    {"product": "MOD09A1.061", "layer": "sur_refl_b06"},
    {"product": "MOD09A1.061", "layer": "sur_refl_state_500m"},
    {"product": "MOD09A1.061", "layer": "sur_refl_qc_500m"},
]
STATUS_PATH = ROOT / "outputs" / "checks" / "mod09a1_lswi_appeears_tasks.json"


def submit_mod09a1(token: str, start_year: int, end_year: int, task_name: str) -> dict[str, Any]:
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


def write_records(records: list[dict[str, Any]]) -> None:
    STATUS_PATH.parent.mkdir(parents=True, exist_ok=True)
    STATUS_PATH.write_text(json.dumps(records, ensure_ascii=False, indent=2), encoding="utf-8")


def load_records() -> list[dict[str, Any]]:
    if not STATUS_PATH.exists():
        return []
    raw = json.loads(STATUS_PATH.read_text(encoding="utf-8"))
    if isinstance(raw, list):
        return [r for r in raw if isinstance(r, dict)]
    if isinstance(raw, dict) and raw.get("status") == "blocked_missing_earthdata_credentials":
        return []
    raise RuntimeError(f"Unexpected AppEEARS status file format in {STATUS_PATH}")


def default_chunks() -> list[tuple[int, int]]:
    return [(2001, 2003), (2004, 2006), (2007, 2009), (2010, 2012), (2013, 2015), (2016, 2018), (2019, 2021), (2022, 2024)]


def submit_chunks() -> None:
    token = login()
    records = load_records()
    done_chunks = {(int(r["start_year"]), int(r["end_year"])) for r in records if r.get("task_id")}
    for start_year, end_year in default_chunks():
        if (start_year, end_year) in done_chunks:
            continue
        task_name = f"nw_mod09a1_lswi_inputs_{start_year}_{end_year}"
        result = submit_mod09a1(token, start_year, end_year, task_name)
        record = {
            "task_name": task_name,
            "task_id": result.get("task_id"),
            "start_year": start_year,
            "end_year": end_year,
            "product": "MOD09A1.061",
            "layers": LAYERS,
            "purpose": "LSWI sensitivity input: LSWI = (sur_refl_b02 - sur_refl_b06) / (sur_refl_b02 + sur_refl_b06)",
            "status": result.get("status", "submitted"),
            "raw_response": result,
        }
        records.append(record)
        write_records(records)
        print(json.dumps(record, ensure_ascii=False, indent=2))


def refresh_status(download: bool = False) -> None:
    token = login()
    records = load_records()
    if not records:
        raise RuntimeError("No submitted AppEEARS MOD09A1/LSWI tasks found. Run with --submit first.")
    for record in records:
        task_id = record["task_id"]
        current = status(token, task_id)
        record["status"] = current.get("status")
        record["status_response"] = current
        if download and current.get("status") == "done":
            out_dir = ROOT / "data_raw" / "appeears_mod09a1_lswi" / task_id
            download_bundle(token, task_id, out_dir)
            record["download_dir"] = str(out_dir)
    write_records(records)
    print(json.dumps(records, ensure_ascii=False, indent=2))


def cancel_tasks() -> None:
    token = login()
    records = load_records()
    if not records:
        raise RuntimeError("No submitted AppEEARS MOD09A1/LSWI tasks found.")
    headers = {"Authorization": f"Bearer {token}"}
    for record in records:
        task_id = record.get("task_id")
        if not task_id:
            continue
        response = session().delete(f"{BASE}/task/{task_id}", headers=headers, timeout=120)
        record["cancel_response_status_code"] = response.status_code
        if response.status_code in {200, 202, 204}:
            record["status"] = "cancel_requested"
            record["cancel_note"] = "DELETE /task/{task_id} accepted by AppEEARS API"
        else:
            record["cancel_note"] = response.text
        write_records(records)
        print(
            json.dumps(
                {
                    "task_name": record.get("task_name"),
                    "task_id": task_id,
                    "status_code": response.status_code,
                    "note": record.get("cancel_note"),
                },
                ensure_ascii=False,
                indent=2,
            )
        )


def main() -> None:
    parser = argparse.ArgumentParser(description="Submit/monitor/download MOD09A1 LSWI-input AppEEARS tasks.")
    parser.add_argument("--submit", action="store_true")
    parser.add_argument("--status", action="store_true")
    parser.add_argument("--download-done", action="store_true")
    parser.add_argument("--cancel-all", action="store_true")
    args = parser.parse_args()
    if args.submit:
        submit_chunks()
    elif args.status or args.download_done:
        refresh_status(download=args.download_done)
    elif args.cancel_all:
        cancel_tasks()
    else:
        parser.error("Use --submit, --status, --download-done, or --cancel-all.")


if __name__ == "__main__":
    main()
