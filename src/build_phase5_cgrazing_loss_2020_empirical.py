from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

PROJ_DATA = Path(".python_packages/rasterio/proj_data").resolve()
if PROJ_DATA.exists():
    os.environ.setdefault("PROJ_LIB", str(PROJ_DATA))
    os.environ.setdefault("PROJ_DATA", str(PROJ_DATA))

import rasterio


ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "config_grazing_response.yml"
CLASS_RASTER = ROOT / "data_processed" / "livestock" / "grazing_intensity_class_light_moderate_heavy_2020.tif"
GRASS_FRACTION = (
    ROOT
    / "data_interim"
    / "landcover"
    / "mcd12q1_grassland_1km_epsg6933"
    / "main_lc_type1_grass"
    / "fraction"
    / "mcd12q1_main_lc_type1_grass_fraction_2020_epsg6933_1km.tif"
)
SCS_DIR = ROOT / "data_processed" / "soil" / "soilgrids_depth_aggregates_1km_epsg6933" / "scs_derived"
OUT_DIR = ROOT / "data_processed" / "grazing_loss"
CHECK_DIR = ROOT / "outputs" / "checks"

DEPTHS = {
    "topsoil_0_30cm": "scs_soc_bdod_derived_0_30cm_mean_epsg6933_1km.tif",
    "one_meter_0_100cm": "scs_soc_bdod_derived_0_100cm_mean_epsg6933_1km.tif",
}
CLASS_NAMES = {1: "light", 2: "moderate", 3: "heavy"}


def read_raster(path: Path) -> tuple[np.ndarray, dict]:
    with rasterio.open(path) as src:
        arr = src.read(1).astype("float64")
        profile = src.profile.copy()
        nodata = src.nodata
    if nodata is not None:
        arr[arr == nodata] = np.nan
    return arr, profile


def write_tif(path: Path, arr: np.ndarray, profile: dict) -> None:
    out_profile = profile.copy()
    out_profile.update(dtype="float32", nodata=-9999.0, compress="deflate", predictor=2)
    out = np.where(np.isfinite(arr), arr, -9999.0).astype("float32")
    path.parent.mkdir(parents=True, exist_ok=True)
    with rasterio.open(path, "w", **out_profile) as dst:
        dst.write(out, 1)


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    CHECK_DIR.mkdir(parents=True, exist_ok=True)
    with CONFIG.open("r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    response = cfg["effect_size_driven_percent_change_initial"]

    classes, profile = read_raster(CLASS_RASTER)
    grass, _ = read_raster(GRASS_FRACTION)
    valid_grass = np.isfinite(grass) & (grass > 0.05) & np.isfinite(classes) & (classes > 0)

    rows: list[dict[str, object]] = []
    for depth_group, fname in DEPTHS.items():
        scs, _ = read_raster(SCS_DIR / fname)
        loss = np.full(classes.shape, np.nan, dtype="float64")
        pct_change = np.full(classes.shape, np.nan, dtype="float64")
        for class_id, class_name in CLASS_NAMES.items():
            pct = float(response[depth_group][class_name]["weighted_mean_percent_change"])
            mask = valid_grass & (classes == class_id) & np.isfinite(scs)
            pct_change[mask] = pct
            loss[mask] = scs[mask] * max(0.0, -pct / 100.0)
            rows.append(
                {
                    "year": 2020,
                    "depth_group": depth_group,
                    "grazing_class": class_name,
                    "class_id": class_id,
                    "ren_effect_size_n": int(response[depth_group][class_name]["n"]),
                    "weighted_mean_percent_change": pct,
                    "pixels": int(np.sum(mask)),
                    "grass_area_km2": float(np.nansum(grass[mask])),
                    "mean_baseline_scs_kgC_m2": float(np.nanmean(scs[mask])),
                    "mean_loss_kgC_m2": float(np.nanmean(loss[mask])),
                    "total_loss_MtC": float(np.nansum(loss[mask] * grass[mask] * 1000.0) / 1e6),
                }
            )
        write_tif(OUT_DIR / f"cgrazing_loss_{depth_group}_2020_empirical_class_mean_kgC_m2.tif", loss, profile)
        write_tif(OUT_DIR / f"cgrazing_percent_change_{depth_group}_2020_empirical_class_mean.tif", pct_change, profile)

    summary = pd.DataFrame(rows)
    total = (
        summary.groupby("depth_group")
        .agg(
            total_loss_MtC=("total_loss_MtC", "sum"),
            grass_area_km2=("grass_area_km2", "sum"),
            area_weighted_loss_kgC_m2=("total_loss_MtC", "sum"),
        )
        .reset_index()
    )
    total["area_weighted_loss_kgC_m2"] = total["total_loss_MtC"] * 1e6 / (total["grass_area_km2"] * 1000.0)
    summary.to_csv(CHECK_DIR / "phase5_cgrazing_loss_2020_empirical_by_class.csv", index=False, encoding="utf-8-sig")
    total.to_csv(CHECK_DIR / "phase5_cgrazing_loss_2020_empirical_total.csv", index=False, encoding="utf-8-sig")

    lines = [
        "# Phase 5.3 Cgrazing loss 2020 empirical-class pilot",
        "",
        "This is a 2020 pilot calculation using Ren et al. Figshare effect-size class means. It checks the H2 loss pipeline, but it is not a final annual Cgrazing_loss product.",
        "",
        "## Total Loss By Depth",
        "",
        "| depth group | total loss MtC | area-weighted loss kgC m-2 |",
        "|---|---:|---:|",
    ]
    for _, row in total.iterrows():
        lines.append(
            f"| {row['depth_group']} | {row['total_loss_MtC']:.2f} | {row['area_weighted_loss_kgC_m2']:.4f} |"
        )
    lines.extend(
        [
            "",
            "## Outputs",
            "",
            "- `data_processed/grazing_loss/cgrazing_loss_topsoil_0_30cm_2020_empirical_class_mean_kgC_m2.tif`",
            "- `data_processed/grazing_loss/cgrazing_loss_one_meter_0_100cm_2020_empirical_class_mean_kgC_m2.tif`",
            "- `outputs/checks/phase5_cgrazing_loss_2020_empirical_by_class.csv`",
            "- `outputs/checks/phase5_cgrazing_loss_2020_empirical_total.csv`",
            "",
            "## Guardrail",
            "",
            "This pilot uses local sheep-unit classes as a bridge to Ren et al. grazing classes. Final H2 requires historical grazing intensity, local calibration from sheep units to biomass-consumption GI, and uncertainty propagation.",
        ]
    )
    (CHECK_DIR / "phase5_cgrazing_loss_2020_empirical_report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(CHECK_DIR / "phase5_cgrazing_loss_2020_empirical_report.md")


if __name__ == "__main__":
    main()
