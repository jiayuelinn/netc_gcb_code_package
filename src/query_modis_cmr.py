from __future__ import annotations

import os
import sys
from pathlib import Path


ROOT = Path.cwd()
PKG = ROOT / ".python_packages"
if PKG.exists():
    sys.path.insert(0, str(PKG))

import earthaccess  # noqa: E402


BBOX = (73, 31, 127, 54)


def summarize(short_name: str, temporal: tuple[str, str], count: int) -> None:
    results = earthaccess.search_data(
        short_name=short_name,
        version="061",
        bounding_box=BBOX,
        temporal=temporal,
        count=count,
    )
    tiles = sorted({g["umm"]["GranuleUR"].split(".")[2] for g in results})
    print(short_name)
    print("granules", len(results))
    print("tiles", len(tiles), ",".join(tiles))
    for granule in results[:3]:
        print(granule["umm"]["GranuleUR"])
        print(granule.data_links(access="direct")[:2])


def main() -> None:
    summarize("MOD17A3HGF", ("2001-01-01", "2001-12-31"), 500)
    summarize("MOD13Q1", ("2001-01-01", "2001-12-31"), 2000)


if __name__ == "__main__":
    main()
