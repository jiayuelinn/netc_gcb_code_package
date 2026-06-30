"""
Download FAO GLW4 2020 livestock density rasters used for the baseline.

Main analysis species:
- cattle (CTL)
- sheep (SHP)
- goats (GTS)

Optional GLW4 layers are also downloaded for scope checks:
- buffalo (BFL)
- pigs (PGS)
- chicken (CHK)

Horses are not exposed by this GLW4 2020 package. If horses are included
later, they will need statistical activity data and a separate spatial proxy.
"""

from __future__ import annotations

import csv
import json
import time
import urllib.request
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "data_raw" / "livestock" / "glw4"
CHECK_DIR = ROOT / "outputs" / "checks"

PACKAGE_ID = "9d1e149b-d63f-4213-978b-317a8eb42d02"
PACKAGE_API = (
    "https://data.apps.fao.org/catalog/api/3/action/package_show?id="
    f"{PACKAGE_ID}"
)

SELECTED_SPECIES = {
    "cattle": {"code": "CTL", "scope": "main"},
    "sheep": {"code": "SHP", "scope": "main"},
    "goats": {"code": "GTS", "scope": "main"},
    "buffalo": {"code": "BFL", "scope": "optional"},
    "pigs": {"code": "PGS", "scope": "optional"},
    "chicken": {"code": "CHK", "scope": "optional"},
}


def download(url: str, path: Path, retries: int = 4) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".part")
    if path.exists() and path.stat().st_size > 0:
        return
    if tmp.exists():
        tmp.unlink()

    request = urllib.request.Request(
        url,
        headers={"User-Agent": "Mozilla/5.0 (research data download)"},
    )
    last_error: Exception | None = None
    for attempt in range(1, retries + 1):
        try:
            with urllib.request.urlopen(request, timeout=180) as response:
                with tmp.open("wb") as fh:
                    while True:
                        chunk = response.read(1024 * 1024)
                        if not chunk:
                            break
                        fh.write(chunk)
            if tmp.stat().st_size == 0:
                raise RuntimeError("downloaded file is empty")
            tmp.replace(path)
            return
        except Exception as exc:  # noqa: BLE001
            last_error = exc
            if tmp.exists():
                tmp.unlink()
            if attempt < retries:
                time.sleep(5 * attempt)
    raise RuntimeError(f"failed to download {url}: {last_error}")


def read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def save_resource_inventory(package: dict, path: Path) -> list[dict]:
    resources = package["result"]["resources"]
    fields = [
        "name",
        "format",
        "url",
        "size",
        "created",
        "last_modified",
        "description",
    ]
    with path.open("w", newline="", encoding="utf-8-sig") as fh:
        writer = csv.DictWriter(fh, fieldnames=fields)
        writer.writeheader()
        for item in resources:
            writer.writerow({field: item.get(field, "") for field in fields})
    return resources


def find_resource(resources: list[dict], species_name: str) -> dict:
    needle = f"{species_name.title()}: metadata"
    for resource in resources:
        if resource.get("name") == needle:
            return resource
    raise KeyError(f"metadata resource not found: {needle}")


def find_density_url(resources: list[dict], code: str) -> str:
    suffix = f"GLW4-2020.D-DA.{code}.tif"
    for resource in resources:
        url = resource.get("url") or ""
        if url.endswith(suffix):
            return url
    raise KeyError(f"density raster resource not found: {suffix}")


def raster_summary(path: Path) -> dict:
    try:
        import rasterio

        with rasterio.open(path) as src:
            return {
                "file": path.name,
                "status": "readable",
                "width": src.width,
                "height": src.height,
                "crs": str(src.crs),
                "dtype": ",".join(src.dtypes),
                "nodata": src.nodata,
                "bounds": tuple(round(v, 6) for v in src.bounds),
                "size_bytes": path.stat().st_size,
            }
    except Exception as exc:  # noqa: BLE001
        return {
            "file": path.name,
            "status": f"failed: {exc}",
            "width": "",
            "height": "",
            "crs": "",
            "dtype": "",
            "nodata": "",
            "bounds": "",
            "size_bytes": path.stat().st_size if path.exists() else "",
        }


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    CHECK_DIR.mkdir(parents=True, exist_ok=True)

    package_path = OUT_DIR / "glw4_package_2020.json"
    download(PACKAGE_API, package_path)
    package = read_json(package_path)
    resources = save_resource_inventory(
        package, OUT_DIR / "glw4_2020_resource_inventory.csv"
    )

    rows = []
    for species, spec in SELECTED_SPECIES.items():
        code = spec["code"]
        density_url = find_density_url(resources, code)
        density_path = OUT_DIR / f"GLW4-2020.D-DA.{code}.tif"
        download(density_url, density_path)

        metadata_resource = find_resource(resources, species)
        metadata_path = OUT_DIR / f"{species}_metadata.html"
        download(metadata_resource["url"], metadata_path)

        summary = raster_summary(density_path)
        rows.append(
            {
                "species": species,
                "code": code,
                "analysis_scope": spec["scope"],
                "density_url": density_url,
                "density_file": str(density_path.relative_to(ROOT)),
                "metadata_url": metadata_resource["url"],
                "metadata_file": str(metadata_path.relative_to(ROOT)),
                **summary,
            }
        )

    fields = [
        "species",
        "code",
        "analysis_scope",
        "density_url",
        "density_file",
        "metadata_url",
        "metadata_file",
        "file",
        "status",
        "width",
        "height",
        "crs",
        "dtype",
        "nodata",
        "bounds",
        "size_bytes",
    ]
    with (CHECK_DIR / "glw4_baseline_download_summary.csv").open(
        "w", newline="", encoding="utf-8-sig"
    ) as fh:
        writer = csv.DictWriter(fh, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
