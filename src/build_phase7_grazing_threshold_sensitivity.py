from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pandas as pd
import rasterio
import yaml


ROOT = Path(__file__).resolve().parents[1]
PROJ_DATA = ROOT / ".python_packages" / "rasterio" / "proj_data"
if PROJ_DATA.exists():
    os.environ.setdefault("PROJ_LIB", str(PROJ_DATA))
    os.environ.setdefault("PROJ_DATA", str(PROJ_DATA))

YEARS = range(2001, 2025)
C_TO_CO2 = 44.0 / 12.0
NEAR_BALANCE_THRESHOLD_KGCO2E_M2 = 0.01

LIVESTOCK_DIR = ROOT / "data_processed" / "livestock"
DELTA_DIR = ROOT / "data_processed" / "grass_carbon" / "full_raster_delta_cgrass_proxy"
EMISSION_DIR = ROOT / "data_processed" / "emissions" / "spatial_livestock_emissions"
SOIL_DIR = ROOT / "data_processed" / "soil" / "soilgrids_depth_aggregates_1km_epsg6933" / "scs_derived"
GRASS_DIR = (
    ROOT
    / "data_interim"
    / "landcover"
    / "mcd12q1_grassland_1km_epsg6933"
    / "main_lc_type1_grass"
    / "fraction"
)
CHECK_DIR = ROOT / "outputs" / "checks"
THRESHOLD_CONFIG = ROOT / "config_grazing_intensity_thresholds.yml"
RESPONSE_CONFIG = ROOT / "config_grazing_response.yml"
DEPTHS = {
    "topsoil_0_30cm": "scs_soc_bdod_derived_0_30cm_mean_epsg6933_1km.tif",
    "one_meter_0_100cm": "scs_soc_bdod_derived_0_100cm_mean_epsg6933_1km.tif",
}
CLASS_NAMES = {1: "light", 2: "moderate", 3: "heavy"}


def read_float(path: Path) -> tuple[np.ndarray, dict]:
    with rasterio.open(path) as src:
        arr = src.read(1).astype("float64")
        profile = src.profile.copy()
        nodata = src.nodata
    if nodata is not None:
        arr[arr == nodata] = np.nan
    arr[~np.isfinite(arr)] = np.nan
    return arr, profile


def threshold_variants() -> dict[str, tuple[float, float]]:
    with THRESHOLD_CONFIG.open("r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    q = cfg["quantiles"]
    return {
        "baseline_tercile_p33_p67": (float(q["p33"]), float(q["p67"])),
        "lower_threshold_high_loss_p25_p50": (float(q["p25"]), float(q["p50"])),
        "upper_threshold_low_loss_p50_p75": (float(q["p50"]), float(q["p75"])),
        "wide_middle_p25_p75": (float(q["p25"]), float(q["p75"])),
    }


def response_table() -> dict[str, dict[str, float]]:
    with RESPONSE_CONFIG.open("r", encoding="utf-8") as f:
        response = yaml.safe_load(f)["effect_size_driven_percent_change_initial"]
    out: dict[str, dict[str, float]] = {}
    for depth, classes in response.items():
        out[depth] = {
            class_name: float(values["weighted_mean_percent_change"])
            for class_name, values in classes.items()
        }
    return out


def classify_intensity(intensity: np.ndarray, light_max: float, moderate_max: float) -> np.ndarray:
    out = np.zeros(intensity.shape, dtype="uint8")
    valid = np.isfinite(intensity) & (intensity > 0)
    out[valid & (intensity <= light_max)] = 1
    out[valid & (intensity > light_max) & (intensity <= moderate_max)] = 2
    out[valid & (intensity > moderate_max)] = 3
    return out


def classify_netc(netc: np.ndarray, valid: np.ndarray) -> np.ndarray:
    out = np.zeros(netc.shape, dtype="uint8")
    out[valid & (netc < -NEAR_BALANCE_THRESHOLD_KGCO2E_M2)] = 1
    out[valid & (np.abs(netc) <= NEAR_BALANCE_THRESHOLD_KGCO2E_M2)] = 2
    out[valid & (netc > NEAR_BALANCE_THRESHOLD_KGCO2E_M2)] = 3
    return out


def area_km2(area_m2: np.ndarray, mask: np.ndarray) -> float:
    return float(np.nansum(area_m2[mask]) / 1e6)


def total_mtco2e(arr: np.ndarray, area_m2: np.ndarray, mask: np.ndarray) -> float:
    return float(np.nansum(arr[mask] * area_m2[mask]) / 1e9)


def main() -> None:
    CHECK_DIR.mkdir(parents=True, exist_ok=True)
    variants = threshold_variants()
    responses = response_table()
    scs = {depth: read_float(SOIL_DIR / filename)[0] for depth, filename in DEPTHS.items()}
    summary_rows: list[dict[str, float | int | str]] = []
    class_rows: list[dict[str, float | int | str]] = []

    for year in YEARS:
        intensity, profile = read_float(
            LIVESTOCK_DIR / f"grazing_intensity_sheep_unit_per_grassland_km2_{year}_historical_glw2020_scaled.tif"
        )
        grass, _ = read_float(GRASS_DIR / f"mcd12q1_main_lc_type1_grass_fraction_{year}_epsg6933_1km.tif")
        delta, _ = read_float(DELTA_DIR / f"delta_cgrass_dynamic_fbnpp_proxy_{year}_kgC_m2.tif")
        emission, _ = read_float(EMISSION_DIR / f"livestock_emissions_total_ar6_{year}_kgCO2e_m2_grass.tif")
        pixel_area_m2 = abs(profile["transform"].a * profile["transform"].e)
        area_m2 = np.where(np.isfinite(grass) & (grass > 0), grass * pixel_area_m2, np.nan)
        delta_co2e = delta * C_TO_CO2

        baseline_classes: dict[str, np.ndarray] = {}
        baseline_valid: dict[str, np.ndarray] = {}
        for variant_name, (light_max, moderate_max) in variants.items():
            grazing_class = classify_intensity(intensity, light_max, moderate_max)
            for depth, scs_arr in scs.items():
                loss = np.full(intensity.shape, np.nan, dtype="float64")
                valid_domain = np.isfinite(area_m2) & np.isfinite(scs_arr) & np.isfinite(delta_co2e) & np.isfinite(emission)
                for class_id, class_name in CLASS_NAMES.items():
                    pct = responses[depth][class_name]
                    mask = valid_domain & (grazing_class == class_id)
                    loss[mask] = scs_arr[mask] * max(0.0, -pct / 100.0) * C_TO_CO2
                    class_rows.append(
                        {
                            "year": year,
                            "depth": depth,
                            "threshold_variant": variant_name,
                            "grazing_class": class_name,
                            "light_max_su_km2": light_max,
                            "moderate_max_su_km2": moderate_max,
                            "area_km2": area_km2(area_m2, mask),
                            "loss_MtCO2e": total_mtco2e(loss, area_m2, mask),
                        }
                    )

                valid = valid_domain & np.isfinite(loss)
                netc = delta_co2e - loss - emission
                netc_class = classify_netc(netc, valid)
                if variant_name == "baseline_tercile_p33_p67":
                    baseline_classes[depth] = netc_class
                    baseline_valid[depth] = valid
                compare_valid = valid & baseline_valid.get(depth, valid)
                agreement = (
                    area_km2(area_m2, compare_valid & (netc_class == baseline_classes[depth])) / area_km2(area_m2, compare_valid)
                    if depth in baseline_classes and area_km2(area_m2, compare_valid) > 0
                    else 1.0
                )
                deficit = valid & (netc_class == 1)
                balance = valid & (netc_class == 2)
                surplus = valid & (netc_class == 3)
                summary_rows.append(
                    {
                        "year": year,
                        "depth": depth,
                        "threshold_variant": variant_name,
                        "light_max_su_km2": light_max,
                        "moderate_max_su_km2": moderate_max,
                        "valid_area_km2": area_km2(area_m2, valid),
                        "netc_total_MtCO2e": total_mtco2e(netc, area_m2, valid),
                        "delta_cgrass_total_MtCO2e": total_mtco2e(delta_co2e, area_m2, valid),
                        "cgrazing_loss_total_MtCO2e": total_mtco2e(loss, area_m2, valid),
                        "clivestock_total_MtCO2e": total_mtco2e(emission, area_m2, valid),
                        "deficit_share": area_km2(area_m2, deficit) / area_km2(area_m2, valid),
                        "near_balance_share": area_km2(area_m2, balance) / area_km2(area_m2, valid),
                        "surplus_share": area_km2(area_m2, surplus) / area_km2(area_m2, valid),
                        "classification_agreement_with_baseline_threshold": agreement,
                    }
                )

    summary = pd.DataFrame(summary_rows)
    by_class = pd.DataFrame(class_rows)
    summary_path = CHECK_DIR / "phase7_grazing_threshold_sensitivity_summary_2001_2024.csv"
    class_path = CHECK_DIR / "phase7_grazing_threshold_sensitivity_by_class_2001_2024.csv"
    summary.to_csv(summary_path, index=False, encoding="utf-8-sig")
    by_class.to_csv(class_path, index=False, encoding="utf-8-sig")

    latest = summary[(summary["year"] == 2024) & (summary["depth"] == "topsoil_0_30cm")].copy()
    variant_lines = []
    for _, row in latest.sort_values("threshold_variant").iterrows():
        variant_lines.append(
            f"| {row['threshold_variant']} | {row['netc_total_MtCO2e']:.1f} | {row['deficit_share']:.3f} | {row['classification_agreement_with_baseline_threshold']:.3f} |"
        )
    min_agreement = float(summary["classification_agreement_with_baseline_threshold"].min())
    lines = [
        "# Phase 7.3 grazing-threshold sensitivity",
        "",
        "This rebuilds Cgrazing_loss from annual grazing-intensity rasters under alternative light/moderate/heavy threshold choices, then recomputes historical NetC classification.",
        "",
        "## Threshold variants",
        "",
        "- `baseline_tercile_p33_p67`: current data-driven tercile split.",
        "- `lower_threshold_high_loss_p25_p50`: more pixels become moderate/heavy.",
        "- `upper_threshold_low_loss_p50_p75`: fewer pixels become moderate/heavy.",
        "- `wide_middle_p25_p75`: broad moderate class.",
        "",
        "## 2024 topsoil result",
        "",
        "| variant | NetC MtCO2e | deficit share | class agreement with baseline |",
        "|---|---:|---:|---:|",
        *variant_lines,
        "",
        "## Across all years/depths",
        "",
        f"- Minimum class agreement with baseline thresholds: {min_agreement:.3f}",
        "",
        "## Outputs",
        "",
        f"- `{summary_path.relative_to(ROOT)}`",
        f"- `{class_path.relative_to(ROOT)}`",
        "",
        "## Guardrail",
        "",
        "This changes the class thresholds but not the underlying sheep-unit-to-consumption bridge. Final H2 still needs a calibrated consumption-fraction mapping.",
    ]
    report_path = CHECK_DIR / "phase7_grazing_threshold_sensitivity_report.md"
    report_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(summary_path)
    print(class_path)
    print(report_path)


if __name__ == "__main__":
    main()
