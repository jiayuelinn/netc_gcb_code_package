from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path


ROOT = Path.cwd()
PKG = ROOT / ".python_packages"
if PKG.exists():
    sys.path.insert(0, str(PKG))

import earthaccess  # noqa: E402


BBOX = (73, 31, 127, 54)
OUT_DIR = ROOT / "data_raw" / "modis" / "MOD17A3HGF_061"


def login() -> None:
    if not os.environ.get("EARTHDATA_USERNAME") or not os.environ.get("EARTHDATA_PASSWORD"):
        raise RuntimeError("Set EARTHDATA_USERNAME and EARTHDATA_PASSWORD before running this script.")
    earthaccess.login(strategy="environment", persist=False)


def search(start_year: int, end_year: int, count: int | None = None):
    temporal = (f"{start_year}-01-01", f"{end_year}-12-31")
    return earthaccess.search_data(
        short_name="MOD17A3HGF",
        version="061",
        bounding_box=BBOX,
        temporal=temporal,
        count=count or 10000,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Download MOD17A3HGF v061 annual GPP/NPP granules.")
    parser.add_argument("--start-year", type=int, default=2001)
    parser.add_argument("--end-year", type=int, default=2024)
    parser.add_argument("--limit", type=int, default=None, help="Download only the first N granules for testing.")
    args = parser.parse_args()

    login()
    results = search(args.start_year, args.end_year, args.limit)
    if args.limit:
        results = results[: args.limit]

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    print(f"granules={len(results)}")
    paths = earthaccess.download(results, local_path=str(OUT_DIR), threads=4)
    for path in paths:
        print(path)


if __name__ == "__main__":
    main()
