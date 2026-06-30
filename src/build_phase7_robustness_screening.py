from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pandas as pd
import rasterio


ROOT = Path(__file__).resolve().parents[1]
PROJ_DATA = ROOT / ".python_packages" / "rasterio" / "proj_data"
if PROJ_DATA.exists():
    os.environ.setdefault("PROJ_LIB", str(PROJ_DATA))
    os.environ.setdefault("PROJ_DATA", str(PROJ_DATA))

YEARS = range(2001, 2025)
C_TO_CO2 = 44.0 / 12.0
NEAR_BALANCE_THRESHOLD_KGCO2E_M2 = 0.01

DELTA_DIR = ROOT / "data_processed" / "grass_carbon" / "full_raster_delta_cgrass_proxy"
LOSS_DIR = ROOT / "data_processed" / "grazing_loss" / "historical_empirical"
EMISSION_DIR = ROOT / "data_processed" / "emissions" / "spatial_livestock_emissions"
CHECK_DIR = ROOT / "outputs" / "checks"
GRASS_DIR = (
    ROOT
    / "data_interim"
    / "landcover"
    / "mcd12q1_grassland_1km_epsg6933"
    / "main_lc_type1_grass"
    / "fraction"
)
GWP_TOTAL_PATH = CHECK_DIR / "phase6_livestock_emissions_gwp_sensitivity_total_2001_2024.csv"
DEPTHS = {
    "topsoil_0_30cm": "cgrazing_loss_topsoil_0_30cm_{year}_empirical_class_mean_kgC_m2.tif",
    "one_meter_0_100cm": "cgrazing_loss_one_meter_0_100cm_{year}_empirical_class_mean_kgC_m2.tif",
}
FBNPP_SCHEMES = ("dynamic", "fixed")
GWP_SCHEMES = ("ar6", "ar5", "ar4")


def read_float(path: Path) -> tuple[np.ndarray, dict]:
    with rasterio.open(path) as src:
        arr = src.read(1).astype("float64")
        profile = src.profile.copy()
        nodata = src.nodata
    if nodata is not None:
        arr[arr == nodata] = np.nan
    arr[~np.isfinite(arr)] = np.nan
    return arr, profile


def classify(netc: np.ndarray, valid: np.ndarray) -> np.ndarray:
    out = np.full(netc.shape, 0, dtype="uint8")
    out[valid & (netc < -NEAR_BALANCE_THRESHOLD_KGCO2E_M2)] = 1
    out[valid & (np.abs(netc) <= NEAR_BALANCE_THRESHOLD_KGCO2E_M2)] = 2
    out[valid & (netc > NEAR_BALANCE_THRESHOLD_KGCO2E_M2)] = 3
    return out


def delta_path(year: int, scheme: str) -> Path:
    return DELTA_DIR / f"delta_cgrass_{scheme}_fbnpp_proxy_{year}_kgC_m2.tif"


def gwp_scale_table() -> pd.DataFrame:
    gwp = pd.read_csv(GWP_TOTAL_PATH)
    rows = []
    for _, row in gwp.iterrows():
        ar6 = float(row["emission_tCO2e_yr_ar6"])
        rows.extend(
            [
                {"year": int(row["year"]), "gwp": "ar6", "scale_to_ar6_spatial": 1.0},
                {"year": int(row["year"]), "gwp": "ar5", "scale_to_ar6_spatial": float(row["emission_tCO2e_yr_ar5"]) / ar6},
                {"year": int(row["year"]), "gwp": "ar4", "scale_to_ar6_spatial": float(row["emission_tCO2e_yr_ar4"]) / ar6},
            ]
        )
    return pd.DataFrame(rows)


def area_km2(area_m2: np.ndarray, mask: np.ndarray) -> float:
    return float(np.nansum(area_m2[mask]) / 1e6)


def total_mtco2e(arr: np.ndarray, area_m2: np.ndarray, mask: np.ndarray) -> float:
    return float(np.nansum(arr[mask] * area_m2[mask]) / 1e9)


def main() -> None:
    CHECK_DIR.mkdir(parents=True, exist_ok=True)
    gwp_scales = gwp_scale_table()
    summary_rows: list[dict[str, float | int | str]] = []
    depth_compare_rows: list[dict[str, float | int | str]] = []

    for year in YEARS:
        grass, profile = read_float(GRASS_DIR / f"mcd12q1_main_lc_type1_grass_fraction_{year}_epsg6933_1km.tif")
        pixel_area_m2 = abs(profile["transform"].a * profile["transform"].e)
        area_m2 = np.where(np.isfinite(grass) & (grass > 0), grass * pixel_area_m2, np.nan)
        emission_ar6, _ = read_float(EMISSION_DIR / f"livestock_emissions_total_ar6_{year}_kgCO2e_m2_grass.tif")
        losses = {depth: read_float(LOSS_DIR / loss_name.format(year=year))[0] for depth, loss_name in DEPTHS.items()}
        deltas = {scheme: read_float(delta_path(year, scheme))[0] for scheme in FBNPP_SCHEMES}

        baseline_classes_by_depth: dict[str, np.ndarray] = {}
        baseline_valid_by_depth: dict[str, np.ndarray] = {}
        for depth, loss in losses.items():
            baseline_delta = deltas["dynamic"] * C_TO_CO2
            baseline_loss = loss * C_TO_CO2
            valid = np.isfinite(area_m2) & np.isfinite(baseline_delta) & np.isfinite(baseline_loss) & np.isfinite(emission_ar6)
            baseline_netc = baseline_delta - baseline_loss - emission_ar6
            baseline_classes_by_depth[depth] = classify(baseline_netc, valid)
            baseline_valid_by_depth[depth] = valid

        for depth, loss in losses.items():
            loss_co2e = loss * C_TO_CO2
            baseline_class = baseline_classes_by_depth[depth]
            for fbnpp in FBNPP_SCHEMES:
                delta_co2e = deltas[fbnpp] * C_TO_CO2
                for gwp in GWP_SCHEMES:
                    scale = float(
                        gwp_scales[(gwp_scales["year"] == year) & (gwp_scales["gwp"] == gwp)]["scale_to_ar6_spatial"].iloc[0]
                    )
                    emission = emission_ar6 * scale
                    valid = np.isfinite(area_m2) & np.isfinite(delta_co2e) & np.isfinite(loss_co2e) & np.isfinite(emission)
                    netc = delta_co2e - loss_co2e - emission
                    cls = classify(netc, valid)
                    deficit = valid & (cls == 1)
                    balance = valid & (cls == 2)
                    surplus = valid & (cls == 3)
                    compare_valid = valid & baseline_valid_by_depth[depth]
                    agreement = (
                        area_km2(area_m2, compare_valid & (cls == baseline_class)) / area_km2(area_m2, compare_valid)
                        if area_km2(area_m2, compare_valid) > 0
                        else np.nan
                    )
                    summary_rows.append(
                        {
                            "year": year,
                            "depth": depth,
                            "fbnpp_scheme": fbnpp,
                            "gwp_scheme": gwp,
                            "gwp_scale_to_ar6_spatial": scale,
                            "valid_area_km2": area_km2(area_m2, valid),
                            "netc_total_MtCO2e": total_mtco2e(netc, area_m2, valid),
                            "delta_cgrass_total_MtCO2e": total_mtco2e(delta_co2e, area_m2, valid),
                            "cgrazing_loss_total_MtCO2e": total_mtco2e(loss_co2e, area_m2, valid),
                            "clivestock_total_MtCO2e": total_mtco2e(emission, area_m2, valid),
                            "deficit_share": area_km2(area_m2, deficit) / area_km2(area_m2, valid),
                            "near_balance_share": area_km2(area_m2, balance) / area_km2(area_m2, valid),
                            "surplus_share": area_km2(area_m2, surplus) / area_km2(area_m2, valid),
                            "classification_agreement_with_dynamic_ar6_same_depth": agreement,
                        }
                    )

        # Soil-depth sensitivity is the most consequential robustness axis, so keep it explicit.
        top_valid = baseline_valid_by_depth["topsoil_0_30cm"]
        meter_valid = baseline_valid_by_depth["one_meter_0_100cm"]
        compare_valid = top_valid & meter_valid
        top_cls = baseline_classes_by_depth["topsoil_0_30cm"]
        meter_cls = baseline_classes_by_depth["one_meter_0_100cm"]
        depth_compare_rows.append(
            {
                "year": year,
                "comparison": "topsoil_0_30cm_vs_one_meter_0_100cm_dynamic_ar6",
                "valid_area_km2": area_km2(area_m2, compare_valid),
                "classification_agreement": area_km2(area_m2, compare_valid & (top_cls == meter_cls)) / area_km2(area_m2, compare_valid)
                if area_km2(area_m2, compare_valid) > 0
                else np.nan,
                "topsoil_deficit_share": area_km2(area_m2, compare_valid & (top_cls == 1)) / area_km2(area_m2, compare_valid),
                "one_meter_deficit_share": area_km2(area_m2, compare_valid & (meter_cls == 1)) / area_km2(area_m2, compare_valid),
            }
        )

    summary = pd.DataFrame(summary_rows)
    depth_compare = pd.DataFrame(depth_compare_rows)
    summary_path = CHECK_DIR / "phase7_robustness_netc_classification_summary_2001_2024.csv"
    depth_path = CHECK_DIR / "phase7_robustness_depth_classification_comparison_2001_2024.csv"
    summary.to_csv(summary_path, index=False, encoding="utf-8-sig")
    depth_compare.to_csv(depth_path, index=False, encoding="utf-8-sig")

    latest = summary[summary["year"] == 2024].copy()
    baseline = latest[
        (latest["depth"] == "topsoil_0_30cm")
        & (latest["fbnpp_scheme"] == "dynamic")
        & (latest["gwp_scheme"] == "ar6")
    ].iloc[0]
    fixed = latest[
        (latest["depth"] == "topsoil_0_30cm")
        & (latest["fbnpp_scheme"] == "fixed")
        & (latest["gwp_scheme"] == "ar6")
    ].iloc[0]
    ar5 = latest[
        (latest["depth"] == "topsoil_0_30cm")
        & (latest["fbnpp_scheme"] == "dynamic")
        & (latest["gwp_scheme"] == "ar5")
    ].iloc[0]
    ar4 = latest[
        (latest["depth"] == "topsoil_0_30cm")
        & (latest["fbnpp_scheme"] == "dynamic")
        & (latest["gwp_scheme"] == "ar4")
    ].iloc[0]
    latest_depth = depth_compare[depth_compare["year"] == 2024].iloc[0]
    min_agreement = float(summary["classification_agreement_with_dynamic_ar6_same_depth"].min())

    lines = [
        "# Phase 7.3 robustness screening",
        "",
        "This screens whether the historical NetC proxy classification changes when fBNPP allocation, soil depth and GWP convention are perturbed.",
        "",
        "## 2024 topsoil checks",
        "",
        f"- Dynamic fBNPP + AR6 deficit share: {baseline['deficit_share']:.3f}",
        f"- Fixed fBNPP + AR6 deficit share: {fixed['deficit_share']:.3f}; class agreement with dynamic: {fixed['classification_agreement_with_dynamic_ar6_same_depth']:.3f}",
        f"- Dynamic fBNPP + AR5 deficit share: {ar5['deficit_share']:.3f}; class agreement with AR6: {ar5['classification_agreement_with_dynamic_ar6_same_depth']:.3f}",
        f"- Dynamic fBNPP + AR4 deficit share: {ar4['deficit_share']:.3f}; class agreement with AR6: {ar4['classification_agreement_with_dynamic_ar6_same_depth']:.3f}",
        "",
        "## 2024 depth check",
        "",
        f"- Topsoil deficit share: {latest_depth['topsoil_deficit_share']:.3f}",
        f"- 0-100 cm deficit share: {latest_depth['one_meter_deficit_share']:.3f}",
        f"- Topsoil vs 0-100 cm class agreement: {latest_depth['classification_agreement']:.3f}",
        "",
        "## Across all screened variants",
        "",
        f"- Minimum same-depth agreement with dynamic AR6 baseline: {min_agreement:.3f}",
        "",
        "## Not yet screened",
        "",
        "- Alternative grassland masks require rerunning H2 losses and H3 spatial allocation on the alternative masks.",
        "- Alternative grazing-intensity thresholds require rerunning Phase 5 class assignment and Cgrazing_loss.",
        "",
        "## Outputs",
        "",
        f"- `{summary_path.relative_to(ROOT)}`",
        f"- `{depth_path.relative_to(ROOT)}`",
        "",
        "## Guardrail",
        "",
        "This is a deterministic robustness screen, not a Monte Carlo uncertainty interval. It supports whether the current carbon-deficit classification is directionally stable under major bookkeeping choices.",
    ]
    report_path = CHECK_DIR / "phase7_robustness_screening_report.md"
    report_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(summary_path)
    print(depth_path)
    print(report_path)


if __name__ == "__main__":
    main()
