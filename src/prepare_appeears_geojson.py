from __future__ import annotations

import json
import sys
from pathlib import Path


ROOT = Path.cwd()
PKG = ROOT / ".python_packages"
if PKG.exists():
    sys.path.insert(0, str(PKG))

import shapefile  # noqa: E402
from shapely.geometry import shape, mapping  # noqa: E402
from shapely.ops import unary_union  # noqa: E402


SRC = ROOT / "data_raw" / "study_area_shp" / "Export_Output.shp"
OUT = ROOT / "data_interim" / "spatial_base" / "study_area_for_appeears_wgs84.geojson"


def main() -> None:
    reader = shapefile.Reader(str(SRC))
    geoms = [shape(s.__geo_interface__) for s in reader.shapes()]
    union = unary_union(geoms)
    # Keep enough boundary detail for subsetting while shrinking the payload.
    simplified = union.simplify(0.01, preserve_topology=True)
    feature = {
        "type": "Feature",
        "properties": {"id": "northwest_study_area_simplified_0p01deg"},
        "geometry": mapping(simplified),
    }
    collection = {"type": "FeatureCollection", "features": [feature]}
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(collection, ensure_ascii=False), encoding="utf-8")
    print(OUT)
    print("geometry_type", simplified.geom_type)
    print("bounds", simplified.bounds)
    print("vertices_approx", len(json.dumps(collection)))


if __name__ == "__main__":
    main()
