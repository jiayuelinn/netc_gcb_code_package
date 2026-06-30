from __future__ import annotations

import hashlib
import json
import subprocess
import time
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "data_raw" / "gdp" / "wang_sun_zenodo_7898409"
STATUS_PATH = ROOT / "outputs" / "checks" / "ssp_gdp_zenodo_download_status.json"

FILES = [
    {
        "target_scenario": "ssp126",
        "socioeconomic_ssp": "SSP1",
        "filename": "SSP1.7z",
        "url": "https://zenodo.org/api/records/7898409/files/SSP1.7z/content",
        "expected": 7167098604,
        "md5": "6c810b7d56d153b45a7bfb33eb89084f",
    },
    {
        "target_scenario": "ssp245",
        "socioeconomic_ssp": "SSP2",
        "filename": "SSP2.7z",
        "url": "https://zenodo.org/api/records/7898409/files/SSP2.7z/content",
        "expected": 7184692983,
        "md5": "c48dcffbab76e1e9b2a5c46bca7d1daf",
    },
    {
        "target_scenario": "ssp370",
        "socioeconomic_ssp": "SSP3",
        "filename": "SSP3.7z",
        "url": "https://zenodo.org/api/records/7898409/files/SSP3.7z/content",
        "expected": 7195911354,
        "md5": "6828afbf5d8967bbab57ebca6e9e7b3a",
    },
    {
        "target_scenario": "ssp585",
        "socioeconomic_ssp": "SSP5",
        "filename": "SSP5.7z",
        "url": "https://zenodo.org/api/records/7898409/files/SSP5.7z/content",
        "expected": 7169271713,
        "md5": "19cf9b0d433c805b5b5784e62433fff9",
    },
]


def md5sum(path: Path, chunk_size: int = 16 * 1024 * 1024) -> str:
    h = hashlib.md5()
    with path.open("rb") as f:
        while True:
            chunk = f.read(chunk_size)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def write_status(records: list[dict]) -> None:
    STATUS_PATH.parent.mkdir(parents=True, exist_ok=True)
    STATUS_PATH.write_text(json.dumps(records, ensure_ascii=False, indent=2), encoding="utf-8")


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    records: list[dict] = []
    for item in FILES:
        final = OUT_DIR / item["filename"]
        part = OUT_DIR / f"{item['filename']}.part"
        record = {
            **item,
            "path": str(final),
            "status": "pending",
            "bytes": final.stat().st_size if final.exists() else part.stat().st_size if part.exists() else 0,
            "download_phase": "pending",
            "elapsed_s": None,
            "md5_actual": None,
        }
        records.append(record)

    write_status(records)

    for record in records:
        final = Path(record["path"])
        part = final.with_suffix(final.suffix + ".part")

        if final.exists() and final.stat().st_size == record["expected"]:
            actual = md5sum(final)
            record.update(
                status="downloaded" if actual == record["md5"] else "md5_mismatch",
                bytes=final.stat().st_size,
                download_phase="complete",
                md5_actual=actual,
            )
            write_status(records)
            continue

        start = time.time()
        record["download_phase"] = "downloading"
        record["status"] = "running"
        write_status(records)

        cmd = [
            "curl.exe",
            "-L",
            "-C",
            "-",
            "--retry",
            "20",
            "--retry-delay",
            "30",
            "--retry-all-errors",
            "--speed-limit",
            "1024",
            "--speed-time",
            "600",
            "-A",
            "Mozilla/5.0 research-data-download",
            "-o",
            str(part),
            record["url"],
        ]
        completed = subprocess.run(cmd, cwd=str(ROOT), check=False)
        record["elapsed_s"] = round(time.time() - start, 1)
        record["bytes"] = part.stat().st_size if part.exists() else final.stat().st_size if final.exists() else 0

        if completed.returncode != 0:
            record["status"] = f"curl_failed_{completed.returncode}"
            record["download_phase"] = "failed"
            write_status(records)
            break

        if not part.exists() or part.stat().st_size != record["expected"]:
            record["status"] = "size_mismatch"
            record["download_phase"] = "failed"
            write_status(records)
            break

        actual = md5sum(part)
        record["md5_actual"] = actual
        if actual != record["md5"]:
            record["status"] = "md5_mismatch"
            record["download_phase"] = "failed"
            write_status(records)
            break

        part.replace(final)
        record["bytes"] = final.stat().st_size
        record["status"] = "downloaded"
        record["download_phase"] = "complete"
        write_status(records)


if __name__ == "__main__":
    main()
