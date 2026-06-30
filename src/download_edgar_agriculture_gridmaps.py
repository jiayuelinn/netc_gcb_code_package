from __future__ import annotations

import csv
import json
import time
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Iterable

import requests


ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT / "data_raw" / "edgar" / "EDGAR_2025_GHG" / "sector_gridmaps"
CHECK_DIR = ROOT / "outputs" / "checks"
STATUS_PATH = CHECK_DIR / "edgar_agriculture_gridmaps_download_status.json"
INVENTORY_PATH = CHECK_DIR / "edgar_agriculture_gridmaps_inventory.csv"

BASE = "https://jeodpp.jrc.ec.europa.eu/ftp/jrc-opendata/EDGAR/datasets/EDGAR_2025_GHG"


@dataclass(frozen=True)
class Target:
    substance: str
    sector_code: str
    sector_label: str
    file_kind: str
    url: str
    expected_name: str
    analysis_role: str


TARGETS = [
    Target(
        substance="CH4",
        sector_code="ENF",
        sector_label="Enteric fermentation",
        file_kind="NETCDF emissions",
        url=f"{BASE}/CH4/ENF/ENF_emi_nc.zip",
        expected_name="ENF_emi_nc.zip",
        analysis_role="external validation for enteric CH4",
    ),
    Target(
        substance="CH4",
        sector_code="MNM",
        sector_label="Manure management",
        file_kind="NETCDF emissions",
        url=f"{BASE}/CH4/MNM/MNM_emi_nc.zip",
        expected_name="MNM_emi_nc.zip",
        analysis_role="external validation for manure CH4",
    ),
    Target(
        substance="N2O",
        sector_code="MNM",
        sector_label="Manure management",
        file_kind="NETCDF emissions",
        url=f"{BASE}/N2O/MNM/MNM_emi_nc.zip",
        expected_name="MNM_emi_nc.zip",
        analysis_role="external validation for manure N2O",
    ),
    Target(
        substance="N2O",
        sector_code="AGS",
        sector_label="Agricultural soils",
        file_kind="NETCDF emissions",
        url=f"{BASE}/N2O/AGS/AGS_emi_nc.zip",
        expected_name="AGS_emi_nc.zip",
        analysis_role="external validation for soil and grazing-deposited N2O boundary",
    ),
    Target(
        substance="N2O",
        sector_code="N2O",
        sector_label="Indirect N2O emissions from agriculture",
        file_kind="NETCDF emissions",
        url=f"{BASE}/N2O/N2O/N2O_emi_nc.zip",
        expected_name="N2O_emi_nc.zip",
        analysis_role="external validation for indirect agricultural N2O",
    ),
]


def load_status() -> dict:
    if STATUS_PATH.exists():
        return json.loads(STATUS_PATH.read_text(encoding="utf-8"))
    return {"started_at": time.strftime("%Y-%m-%d %H:%M:%S"), "files": {}}


def save_status(status: dict) -> None:
    CHECK_DIR.mkdir(parents=True, exist_ok=True)
    status["updated_at"] = time.strftime("%Y-%m-%d %H:%M:%S")
    STATUS_PATH.write_text(json.dumps(status, indent=2, ensure_ascii=False), encoding="utf-8")


def get_remote_size(session: requests.Session, url: str) -> int | None:
    try:
        resp = session.head(url, allow_redirects=True, timeout=60)
        resp.raise_for_status()
        length = resp.headers.get("content-length")
        return int(length) if length else None
    except Exception:
        return None


def stream_download(session: requests.Session, target: Target, status: dict) -> dict:
    out_dir = RAW_DIR / target.substance / target.sector_code
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / target.expected_name
    part_path = out_path.with_suffix(out_path.suffix + ".part")

    remote_size = get_remote_size(session, target.url)
    if out_path.exists() and remote_size is not None and out_path.stat().st_size == remote_size:
        result = {
            **asdict(target),
            "path": str(out_path),
            "bytes_remote": remote_size,
            "bytes_local": out_path.stat().st_size,
            "status": "exists",
            "error": "",
        }
        status["files"][f"{target.substance}_{target.sector_code}"] = result
        save_status(status)
        return result

    headers = {}
    mode = "wb"
    existing = part_path.stat().st_size if part_path.exists() else 0
    if existing > 0:
        headers["Range"] = f"bytes={existing}-"
        mode = "ab"

    result = {
        **asdict(target),
        "path": str(out_path),
        "bytes_remote": remote_size,
        "bytes_local": existing,
        "status": "downloading",
        "error": "",
    }
    status["files"][f"{target.substance}_{target.sector_code}"] = result
    save_status(status)

    with session.get(target.url, headers=headers, stream=True, timeout=(60, 300)) as resp:
        if resp.status_code == 416:
            part_path.replace(out_path)
        else:
            # If the server ignores Range, restart rather than appending duplicate bytes.
            if existing > 0 and resp.status_code == 200:
                mode = "wb"
                existing = 0
            resp.raise_for_status()
            downloaded = existing
            with part_path.open(mode + "") as fh:
                for chunk in resp.iter_content(chunk_size=1024 * 1024):
                    if not chunk:
                        continue
                    fh.write(chunk)
                    downloaded += len(chunk)
                    result["bytes_local"] = downloaded
                    status["files"][f"{target.substance}_{target.sector_code}"] = result
                    save_status(status)
            part_path.replace(out_path)

    result["bytes_local"] = out_path.stat().st_size
    result["status"] = "downloaded"
    status["files"][f"{target.substance}_{target.sector_code}"] = result
    save_status(status)
    return result


def write_inventory(rows: Iterable[dict]) -> None:
    rows = list(rows)
    if not rows:
        return
    CHECK_DIR.mkdir(parents=True, exist_ok=True)
    fieldnames = list(rows[0].keys())
    with INVENTORY_PATH.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    CHECK_DIR.mkdir(parents=True, exist_ok=True)
    status = load_status()
    status["release"] = "EDGAR_2025_GHG"
    status["source_page"] = "https://edgar.jrc.ec.europa.eu/dataset_ghg2025"
    status["source_note"] = (
        "Sector-specific annual gridmaps, 1970-2024, NetCDF emissions. "
        "Units are ton substance per 0.1 degree x 0.1 degree per year."
    )
    save_status(status)

    rows = []
    session = requests.Session()
    session.headers.update({"User-Agent": "NetC-research-data-downloader/0.1"})
    for target in TARGETS:
        try:
            rows.append(stream_download(session, target, status))
        except Exception as exc:
            result = {
                **asdict(target),
                "path": str(RAW_DIR / target.substance / target.sector_code / target.expected_name),
                "bytes_remote": get_remote_size(session, target.url),
                "bytes_local": 0,
                "status": "failed",
                "error": repr(exc),
            }
            status["files"][f"{target.substance}_{target.sector_code}"] = result
            save_status(status)
            rows.append(result)
    write_inventory(rows)


if __name__ == "__main__":
    main()
