from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import rasterio


ROOT = Path(__file__).resolve().parents[1]
CHECK_DIR = ROOT / "outputs" / "checks"
OUT_DIR = ROOT / "data_processed" / "future_netc_screening_with_future_h1"

FUTURE_H1_SUMMARY = CHECK_DIR / "phase8_future_npp_fbnpp_delta_cgrass_proxy_summary.csv"
H2_LOSS_RASTERS = {
    "topsoil_0_30cm": ROOT
    / "data_processed"
    / "grazing_loss"
    / "historical_empirical"
    / "cgrazing_loss_topsoil_0_30cm_2020_empirical_class_mean_kgC_m2.tif",
    "one_meter_0_100cm": ROOT
    / "data_processed"
    / "grazing_loss"
    / "historical_empirical"
    / "cgrazing_loss_one_meter_0_100cm_2020_empirical_class_mean_kgC_m2.tif",
}
GRAZING_WEIGHT_2020 = (
    ROOT
    / "data_processed"
    / "livestock"
    / "grazing_intensity_sheep_unit_per_grassland_km2_2020_historical_glw2020_scaled.tif"
)
FUTURE_GRASS = (
    ROOT
    / "data_interim"
    / "future_lulc"
    / "global_1km_lulc_ssp_rcp_2020_2100_epsg6933"
    / "future_lulc_grassland_binary_{ssp}_{year}_epsg6933_1km.tif"
)

FUTURE_ACTIVITY = CHECK_DIR / "phase8_future_livestock_activity_envelope_2030_2100_snapshots.csv"
FUTURE_EMISSIONS = CHECK_DIR / "phase8_future_livestock_emissions_envelope_total_2030_2100_snapshots.csv"
H2_HISTORICAL = CHECK_DIR / "phase5_historical_grazing_intensity_and_loss_summary_2001_2024.csv"

C_TO_CO2 = 44.0 / 12.0
CELL_AREA_M2 = 1_000_000.0
KG_TO_MT = 1e-9
NODATA = -9999.0


def available_grass_years(ssp: str) -> list[int]:
    years: list[int] = []
    for path in FUTURE_GRASS.parent.glob(f"future_lulc_grassland_binary_{ssp}_*_epsg6933_1km.tif"):
        for part in path.name.split("_"):
            if part.isdigit() and len(part) == 4:
                years.append(int(part))
                break
    return sorted(set(years))


def grass_path_for(ssp: str, year: int) -> tuple[Path, int, str]:
    exact = Path(str(FUTURE_GRASS).format(ssp=ssp, year=year))
    if exact.exists():
        return exact, year, "exact_lulc_year"
    years = available_grass_years(ssp)
    if not years:
        raise FileNotFoundError(f"No future grassland rasters available for {ssp}")
    nearest = min(years, key=lambda y: (abs(y - year), y))
    return (
        Path(str(FUTURE_GRASS).format(ssp=ssp, year=nearest)),
        nearest,
        "nearest_available_lulc_year",
    )


def read_float(path: Path) -> tuple[np.ndarray, dict]:
    with rasterio.open(path) as src:
        arr = src.read(1).astype("float32")
        profile = src.profile.copy()
        nodata = src.nodata
    if nodata is not None:
        arr[arr == nodata] = np.nan
    arr[~np.isfinite(arr)] = np.nan
    return arr, profile


def write_float(path: Path, array: np.ndarray, profile: dict) -> None:
    out_profile = profile.copy()
    out_profile.update(
        dtype="float32",
        nodata=NODATA,
        compress="lzw",
        predictor=2,
        tiled=True,
        blockxsize=256,
        blockysize=256,
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    data = np.where(np.isfinite(array), array, NODATA).astype("float32")
    with rasterio.open(path, "w", **out_profile) as dst:
        dst.write(data, 1)


def write_uint8(path: Path, array: np.ndarray, profile: dict) -> None:
    out_profile = profile.copy()
    out_profile.update(
        dtype="uint8",
        nodata=255,
        compress="lzw",
        tiled=True,
        blockxsize=256,
        blockysize=256,
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    data = np.where(np.isfinite(array), array, 255).astype("uint8")
    with rasterio.open(path, "w", **out_profile) as dst:
        dst.write(data, 1)


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    h1_table = pd.read_csv(FUTURE_H1_SUMMARY)
    h2 = pd.read_csv(H2_HISTORICAL)
    baseline_intensity = float(h2.loc[h2["year"] == 2020, "mean_intensity_su_km2"].iloc[0])

    activity = pd.read_csv(FUTURE_ACTIVITY)[
        ["target_ssp", "year", "future_grazing_intensity_su_per_grass_km2_p50"]
    ]
    emissions = pd.read_csv(FUTURE_EMISSIONS)
    emissions = emissions[emissions["quantile"] == "p50"][
        ["target_ssp", "year", "future_emission_tCO2e_yr"]
    ]
    table = (
        activity.merge(emissions, on=["target_ssp", "year"], how="inner")
        .merge(
            h1_table[["target_ssp", "year", "delta_cgrass_raster"]],
            on=["target_ssp", "year"],
            how="inner",
        )
        .sort_values(["target_ssp", "year"])
    )

    grazing_weight, _ = read_float(GRAZING_WEIGHT_2020)
    grazing_weight = np.where(grazing_weight > 0, grazing_weight, 0.0).astype("float32")
    loss_rasters = {depth: read_float(path)[0] for depth, path in H2_LOSS_RASTERS.items()}

    first_deficit: dict[str, dict[str, np.ndarray]] = {}
    rows = []
    for _, row in table.iterrows():
        ssp = str(row["target_ssp"])
        year = int(row["year"])
        h1_delta, profile = read_float(ROOT / str(row["delta_cgrass_raster"]))
        h1_positive_kgco2_m2 = np.where(h1_delta > 0, h1_delta * C_TO_CO2, 0.0).astype("float32")

        grass_path, grass_source_year, grass_source_status = grass_path_for(ssp, year)
        grass, _ = read_float(grass_path)
        valid = (grass == 1) & np.isfinite(h1_delta)
        valid_area_km2 = float(valid.sum())

        weights = np.where(valid, grazing_weight, 0.0).astype("float32")
        weight_sum = float(np.nansum(weights))
        total_emissions_kgco2 = float(row["future_emission_tCO2e_yr"]) * 1000.0
        if weight_sum > 0:
            emission_kgco2_m2 = (weights / weight_sum) * total_emissions_kgco2 / CELL_AREA_M2
        else:
            emission_kgco2_m2 = np.zeros_like(weights, dtype="float32")

        intensity_scaler = float(row["future_grazing_intensity_su_per_grass_km2_p50"]) / baseline_intensity
        sink_kgco2_m2 = np.where(valid, h1_positive_kgco2_m2, 0.0).astype("float32")

        for depth, base_loss in loss_rasters.items():
            first_deficit.setdefault(depth, {}).setdefault(
                ssp, np.full(h1_delta.shape, np.nan, dtype="float32")
            )
            loss_kgco2_m2 = np.where(valid, base_loss * intensity_scaler * C_TO_CO2, 0.0).astype("float32")
            netc = np.where(valid, loss_kgco2_m2 + emission_kgco2_m2 - sink_kgco2_m2, np.nan).astype(
                "float32"
            )
            deficit = np.where(valid, netc > 0, np.nan)

            first = first_deficit[depth][ssp]
            update = valid & (netc > 0) & ~np.isfinite(first)
            first[update] = year

            netc_path = OUT_DIR / f"future_netc_with_future_h1_{ssp}_{year}_{depth}_p50_kgCO2e_m2.tif"
            deficit_path = OUT_DIR / f"future_carbon_deficit_with_future_h1_{ssp}_{year}_{depth}_p50.tif"
            write_float(netc_path, netc, profile)
            write_uint8(deficit_path, deficit.astype("float32"), profile)

            deficit_area_km2 = float(np.nansum(deficit))
            rows.append(
                {
                    "target_ssp": ssp,
                    "year": year,
                    "quantile": "p50",
                    "soil_depth": depth,
                    "valid_future_h1_grass_area_km2": valid_area_km2,
                    "carbon_deficit_area_km2": deficit_area_km2,
                    "carbon_deficit_area_share": deficit_area_km2 / valid_area_km2
                    if valid_area_km2
                    else np.nan,
                    "netc_total_MtCO2e": float(np.nansum(netc) * CELL_AREA_M2 * KG_TO_MT),
                    "h1_positive_sink_total_MtCO2e": float(
                        np.nansum(sink_kgco2_m2) * CELL_AREA_M2 * KG_TO_MT
                    ),
                    "cgrazing_loss_total_MtCO2e": float(
                        np.nansum(loss_kgco2_m2) * CELL_AREA_M2 * KG_TO_MT
                    ),
                    "clivestock_emissions_total_MtCO2e": float(row["future_emission_tCO2e_yr"]) / 1e6,
                    "netc_raster": str(netc_path.relative_to(ROOT)),
                    "deficit_raster": str(deficit_path.relative_to(ROOT)),
                    "future_lulc_source_year": grass_source_year,
                    "future_lulc_source_status": grass_source_status,
                    "h1_source": "phase8_future_npp_fbnpp_delta_cgrass_proxy_raster",
                    "screening_status": "future_h1_spatial_proxy_not_bias_corrected_or_mc",
                }
            )

    first_rows = []
    for depth, by_ssp in first_deficit.items():
        for ssp, first in by_ssp.items():
            out_path = OUT_DIR / f"future_first_deficit_year_with_future_h1_{ssp}_{depth}_p50.tif"
            write_float(out_path, first, profile)
            finite = np.isfinite(first)
            first_rows.append(
                {
                    "target_ssp": ssp,
                    "soil_depth": depth,
                    "quantile": "p50",
                    "first_deficit_year_min": int(np.nanmin(first)) if finite.any() else None,
                    "pixels_deficit_by_2100": int(finite.sum()),
                    "first_deficit_raster": str(out_path.relative_to(ROOT)),
                    "screening_status": "future_h1_spatial_proxy_not_bias_corrected_or_mc",
                }
            )

    summary = pd.DataFrame(rows)
    summary_path = CHECK_DIR / "phase8_future_netc_spatial_with_future_h1_summary_p50.csv"
    summary.to_csv(summary_path, index=False, encoding="utf-8-sig")

    first_summary = pd.DataFrame(first_rows)
    first_path = CHECK_DIR / "phase8_future_netc_spatial_with_future_h1_first_deficit_summary_p50.csv"
    first_summary.to_csv(first_path, index=False, encoding="utf-8-sig")

    topsoil = summary[summary["soil_depth"] == "topsoil_0_30cm"].copy()
    lines = [
        "# Phase 8.5 future NetC spatial screening with future H1 proxy",
        "",
        "## Status",
        "",
        "This upgrades the earlier spatial screening by replacing the 2024 H1 anchor with Phase 8.2 future Delta Cgrass rasters for each SSP and snapshot year.",
        "",
        "It remains a p50 proxy. Sun Table S4 fBNPP coefficients and CMIP6 historical delta correction are now entered where available; spatial livestock calibration, remaining parameter locking, and Monte Carlo propagation are still required before final H4/H5 inference.",
        "",
        "## Topsoil p50 area result",
        "",
    ]
    for _, r in topsoil.iterrows():
        lines.append(
            f"- {r['target_ssp']} {int(r['year'])}: deficit area {r['carbon_deficit_area_km2']:.0f} km2 "
            f"({r['carbon_deficit_area_share']:.3f} of valid future-H1 grassland), "
            f"NetC {r['netc_total_MtCO2e']:.1f} MtCO2e."
        )
    lines.extend(
        [
            "",
            "## Outputs",
            "",
            f"- Summary: `{summary_path.relative_to(ROOT)}`",
            f"- First deficit year summary: `{first_path.relative_to(ROOT)}`",
            f"- Rasters: `{OUT_DIR.relative_to(ROOT)}`",
        ]
    )
    report_path = CHECK_DIR / "phase8_future_netc_spatial_with_future_h1_report.md"
    report_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    print(summary_path)
    print(first_path)
    print(report_path)


if __name__ == "__main__":
    main()
