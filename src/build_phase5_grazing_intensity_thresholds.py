from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import rasterio
import yaml


ROOT = Path(__file__).resolve().parents[1]
IN_RASTER = ROOT / "data_processed" / "livestock" / "grazing_intensity_sheep_unit_per_grassland_km2_2020.tif"
OUT_DIR = ROOT / "data_processed" / "livestock"
CHECKS_DIR = ROOT / "outputs" / "checks"
CONFIG_PATH = ROOT / "config_grazing_intensity_thresholds.yml"


def read_values() -> tuple[np.ndarray, dict]:
    with rasterio.open(IN_RASTER) as src:
        arr = src.read(1).astype("float64")
        profile = src.profile.copy()
        nodata = src.nodata
    valid = np.isfinite(arr)
    if nodata is not None:
        valid &= arr != nodata
    valid &= arr > 0
    values = arr[valid]
    if values.size == 0:
        raise ValueError("No positive finite grazing-intensity values found.")
    return values, {"profile": profile, "array": arr, "valid": valid}


def classify(arr: np.ndarray, valid: np.ndarray, light_max: float, moderate_max: float) -> np.ndarray:
    out = np.zeros(arr.shape, dtype="uint8")
    out[valid & (arr <= light_max)] = 1
    out[valid & (arr > light_max) & (arr <= moderate_max)] = 2
    out[valid & (arr > moderate_max)] = 3
    return out


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    CHECKS_DIR.mkdir(parents=True, exist_ok=True)
    values, meta = read_values()
    q = np.nanpercentile(values, [5, 25, 33.333333, 50, 66.666667, 75, 95])
    light_max = float(q[2])
    moderate_max = float(q[4])

    classified = classify(meta["array"], meta["valid"], light_max, moderate_max)
    profile = meta["profile"]
    profile.update(dtype="uint8", nodata=0, compress="deflate")
    class_path = OUT_DIR / "grazing_intensity_class_light_moderate_heavy_2020.tif"
    with rasterio.open(class_path, "w", **profile) as dst:
        dst.write(classified, 1)

    counts = pd.Series(classified[classified > 0]).value_counts().sort_index()
    summary = pd.DataFrame(
        [
            {"class_id": 1, "class_name": "light", "min_su_km2": 0.0, "max_su_km2": light_max, "pixels": int(counts.get(1, 0))},
            {
                "class_id": 2,
                "class_name": "moderate",
                "min_su_km2": light_max,
                "max_su_km2": moderate_max,
                "pixels": int(counts.get(2, 0)),
            },
            {
                "class_id": 3,
                "class_name": "heavy",
                "min_su_km2": moderate_max,
                "max_su_km2": float(np.nanmax(values)),
                "pixels": int(counts.get(3, 0)),
            },
        ]
    )
    summary["area_km2_binary_pixel_count"] = summary["pixels"]
    summary.to_csv(OUT_DIR / "grazing_intensity_thresholds_2020.csv", index=False, encoding="utf-8-sig")

    config = {
        "version": "2026-05-07",
        "source_raster": str(IN_RASTER.as_posix()),
        "unit": "sheep unit per grassland km2",
        "method": "data_driven_terciles_from_2020_study_area_grassland_pixels",
        "status": "initial thresholds; replace or sensitivity-test with literature thresholds before final H2 inference",
        "thresholds": {
            "light": {"class_id": 1, "min": 0.0, "max": light_max},
            "moderate": {"class_id": 2, "min": light_max, "max": moderate_max},
            "heavy": {"class_id": 3, "min": moderate_max, "max": float(np.nanmax(values))},
        },
        "quantiles": {
            "p05": float(q[0]),
            "p25": float(q[1]),
            "p33": light_max,
            "p50": float(q[3]),
            "p67": moderate_max,
            "p75": float(q[5]),
            "p95": float(q[6]),
        },
        "guardrail": "Grazing intensity classes support H2 soil-carbon-loss modeling only; they do not by themselves prove net climate benefit or loss.",
    }
    CONFIG_PATH.write_text(yaml.safe_dump(config, sort_keys=False, allow_unicode=False), encoding="utf-8")

    lines = [
        "# Phase 5.1 grazing intensity thresholds",
        "",
        "Initial light/moderate/heavy grazing classes are derived from 2020 study-area grassland pixels using terciles of sheep-unit intensity.",
        "",
        "## Thresholds",
        "",
        f"- Light: <= {light_max:.3f} sheep unit km-2 grassland",
        f"- Moderate: > {light_max:.3f} and <= {moderate_max:.3f} sheep unit km-2 grassland",
        f"- Heavy: > {moderate_max:.3f} sheep unit km-2 grassland",
        "",
        "## Distribution",
        "",
        f"- Valid pixels: {values.size:,}",
        f"- Median: {float(q[3]):.3f} sheep unit km-2 grassland",
        f"- P95: {float(q[6]):.3f} sheep unit km-2 grassland",
        "",
        "## Outputs",
        "",
        "- `config_grazing_intensity_thresholds.yml`",
        "- `data_processed/livestock/grazing_intensity_thresholds_2020.csv`",
        "- `data_processed/livestock/grazing_intensity_class_light_moderate_heavy_2020.tif`",
        "",
        "## Guardrail",
        "",
        "These are data-driven initial classes for H2. Final soil-carbon-loss inference should test sensitivity to literature or management-standard thresholds.",
    ]
    (CHECKS_DIR / "phase5_grazing_intensity_thresholds_2020.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(CHECKS_DIR / "phase5_grazing_intensity_thresholds_2020.md")


if __name__ == "__main__":
    main()
