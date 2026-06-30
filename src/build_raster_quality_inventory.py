from __future__ import annotations

import csv
from pathlib import Path

import numpy as np
import rasterio


ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "outputs" / "checks"

SCAN_DIRS = [
    ROOT / "data_interim" / "spatial_base",
    ROOT / "data_interim" / "landcover",
    ROOT / "data_interim" / "remote_sensing",
    ROOT / "data_interim" / "future_lulc" / "global_1km_lulc_ssp_rcp_2020_2100_epsg6933",
    ROOT / "data_interim" / "gdp" / "wang_sun_zenodo_7898409_epsg6933",
    ROOT / "data_interim" / "population" / "worldpop_futurepop_ssp_1km_epsg6933",
    ROOT / "data_processed" / "soil",
    ROOT / "data_raw" / "livestock" / "glw4",
]


def summarize(path: Path) -> dict:
    with rasterio.open(path) as ds:
        bounds = ds.bounds
        template_shape = ds.width == 5074 and ds.height == 2046
        template_res = 990 <= abs(ds.transform.a) <= 1010 and 990 <= abs(ds.transform.e) <= 1010
        template_like = template_shape and template_res
        rec = {
            "path": str(path.relative_to(ROOT)),
            "width": ds.width,
            "height": ds.height,
            "count": ds.count,
            "dtype": ",".join(ds.dtypes),
            "crs": str(ds.crs),
            "transform": tuple(round(v, 8) for v in ds.transform)[:6],
            "nodata": ds.nodata,
            "left": round(bounds.left, 6),
            "bottom": round(bounds.bottom, 6),
            "right": round(bounds.right, 6),
            "top": round(bounds.top, 6),
            "res_x": round(abs(ds.transform.a), 6),
            "res_y": round(abs(ds.transform.e), 6),
            "is_template_shape_1km": "yes" if template_like else "no",
            "is_template_crs_exact_epsg6933": "yes" if str(ds.crs) == "EPSG:6933" else "no",
        }

        # Sample only band 1 at a coarse stride. This keeps the report light while
        # still catching all-nodata or obviously broken rasters.
        band = ds.read(1, out_shape=(max(1, min(ds.height, 256)), max(1, min(ds.width, 256))), masked=True)
        valid = np.ma.count(band)
        total = band.size
        rec["sample_valid_fraction"] = round(float(valid / total), 6) if total else None
        if valid:
            rec["sample_min"] = float(np.ma.min(band))
            rec["sample_max"] = float(np.ma.max(band))
        else:
            rec["sample_min"] = None
            rec["sample_max"] = None
        return rec


def main() -> None:
    paths: list[Path] = []
    for d in SCAN_DIRS:
        if d.exists():
            paths.extend(sorted(d.rglob("*.tif")))
            paths.extend(sorted(d.rglob("*.tiff")))

    rows = []
    for path in paths:
        try:
            rows.append(summarize(path))
        except Exception as exc:
            rows.append({"path": str(path.relative_to(ROOT)), "error": repr(exc)})

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out_csv = OUT_DIR / "raster_quality_inventory.csv"
    fieldnames = sorted({k for row in rows for k in row})
    with out_csv.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    total = len(rows)
    errors = sum(1 for r in rows if "error" in r)
    template_like = sum(1 for r in rows if r.get("is_template_shape_1km") == "yes")
    template_crs = sum(1 for r in rows if r.get("is_template_crs_exact_epsg6933") == "yes")
    crs_counts = {}
    for r in rows:
        crs = r.get("crs", "ERROR")
        crs_counts[crs] = crs_counts.get(crs, 0) + 1

    out_md = OUT_DIR / "raster_quality_inventory_summary.md"
    lines = [
        "# Raster quality inventory summary",
        "",
        f"- Rasters scanned: {total}",
        f"- Open/read errors: {errors}",
        f"- Template-shape 1 km rasters: {template_like}",
        f"- Exact `EPSG:6933` CRS rasters: {template_crs}",
        "",
        "## CRS counts",
        "",
    ]
    for crs, n in sorted(crs_counts.items(), key=lambda x: str(x[0])):
        lines.append(f"- `{crs}`: {n}")
    lines.extend(
        [
            "",
            "## How to use this report",
            "",
            "This is a metadata and sampled-value inventory. It does not replace full preprocessing. It is meant to catch projection, extent, nodata and all-empty raster problems before the NetC model combines layers.",
            "",
            "Note: several project rasters are template-aligned but carry a `LOCAL_CS` CRS string for EASE-Grid 2.0. Treat `is_template_shape_1km = yes` as a processing-readiness flag, and fix/override CRS explicitly in model scripts where needed.",
        ]
    )
    out_md.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(out_csv)
    print(out_md)


if __name__ == "__main__":
    main()
