from __future__ import annotations

import argparse
import csv
import json
import shutil
import subprocess
import time
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen


ROOT = Path(__file__).resolve().parents[1]
MANIFEST = ROOT / "outputs" / "checks" / "ssp_population_worldpop_download_manifest.csv"
OUT_DIR = ROOT / "data_raw" / "population" / "worldpop_futurepop_ssp_1km_v0_2"
STATUS_JSON = ROOT / "outputs" / "checks" / "ssp_population_worldpop_download_status.json"


def load_manifest() -> list[dict[str, str]]:
    with MANIFEST.open("r", encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def head(url: str, timeout: int = 60) -> dict[str, str]:
    req = Request(url, method="HEAD", headers={"User-Agent": "NetC-research-pipeline/1.0"})
    with urlopen(req, timeout=timeout) as resp:
        return {
            "status": str(resp.status),
            "content_length": resp.headers.get("Content-Length", ""),
            "last_modified": resp.headers.get("Last-Modified", ""),
            "accept_ranges": resp.headers.get("Accept-Ranges", ""),
        }


def with_retries(label: str, func, attempts: int = 4, sleep_s: int = 20):
    last_exc: Exception | None = None
    for attempt in range(1, attempts + 1):
        try:
            return func()
        except Exception as exc:  # noqa: BLE001 - remote download failures need retry context.
            last_exc = exc
            if attempt < attempts:
                time.sleep(sleep_s * attempt)
    raise RuntimeError(f"{label} failed after {attempts} attempts: {last_exc}") from last_exc


def download(row: dict[str, str], chunk_size: int = 1024 * 1024, timeout: int = 120) -> dict[str, object]:
    url = row["url"]
    filename = row["filename"]
    expected = int(row["size_bytes"])
    target = OUT_DIR / filename
    tmp = target.with_suffix(target.suffix + ".part")
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    if target.exists() and target.stat().st_size == expected:
        return {"filename": filename, "status": "already_complete", "bytes": expected}

    curl = shutil.which("curl.exe") or shutil.which("curl")
    t0 = time.time()
    if curl:
        cmd = [
            curl,
            "--ssl-no-revoke",
            "-L",
            "--fail",
            "--retry",
            "5",
            "--retry-delay",
            "30",
            "--connect-timeout",
            "60",
            "--speed-time",
            "300",
            "--speed-limit",
            "1000",
            "-o",
            str(tmp),
            url,
        ]
        result = subprocess.run(cmd, check=False)
        bytes_now = tmp.stat().st_size if tmp.exists() else 0
        if result.returncode == 0 and bytes_now == expected:
            tmp.replace(target)
            return {"filename": filename, "status": "downloaded", "bytes": expected, "expected": expected, "elapsed_s": round(time.time() - t0, 1)}
        return {"filename": filename, "status": "partial_or_error", "bytes": bytes_now, "expected": expected, "returncode": result.returncode, "elapsed_s": round(time.time() - t0, 1)}

    # Fallback for non-Windows environments without curl.
    req = Request(url, headers={"User-Agent": "NetC-research-pipeline/1.0"})
    downloaded = tmp.stat().st_size if tmp.exists() else 0
    try:
        with urlopen(req, timeout=timeout) as resp, tmp.open("ab") as f:
            while True:
                block = resp.read(chunk_size)
                if not block:
                    break
                f.write(block)
                downloaded += len(block)
        bytes_now = tmp.stat().st_size
        if bytes_now == expected:
            tmp.replace(target)
            status = "downloaded"
        else:
            status = "partial"
        return {"filename": filename, "status": status, "bytes": bytes_now, "expected": expected, "elapsed_s": round(time.time() - t0, 1)}
    except (HTTPError, URLError, TimeoutError) as exc:
        return {"filename": filename, "status": "error", "bytes": downloaded, "expected": expected, "error": str(exc)}


def write_status(items: list[dict[str, object]]) -> None:
    STATUS_JSON.parent.mkdir(parents=True, exist_ok=True)
    STATUS_JSON.write_text(json.dumps(items, ensure_ascii=False, indent=2), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Download WorldPop/FuturePop SSP 1 km population zip files.")
    parser.add_argument("--scenarios", nargs="*", default=["ssp126", "ssp245", "ssp370", "ssp585"])
    parser.add_argument("--verify-only", action="store_true")
    args = parser.parse_args()

    wanted = {s.lower() for s in args.scenarios}
    rows = [r for r in load_manifest() if r["target_scenario"].lower() in wanted]
    results: list[dict[str, object]] = []

    for row in rows:
        item: dict[str, object] = {
            "target_scenario": row["target_scenario"],
            "demographic_ssp": row["demographic_ssp"],
            "filename": row["filename"],
            "url": row["url"],
        }
        try:
            item.update(with_retries(f"HEAD {row['filename']}", lambda: head(row["url"])))
        except Exception as exc:  # noqa: BLE001 - status file should capture any remote failure.
            item.update({"status": "head_error", "error": str(exc)})
            results.append(item)
            write_status(results)
            continue

        if not args.verify_only:
            item["download_phase"] = "downloading"
            write_status(results + [item])
            item.update(with_retries(f"download {row['filename']}", lambda: download(row), attempts=3, sleep_s=30))
        results.append(item)
        write_status(results)

    print(json.dumps(results, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
