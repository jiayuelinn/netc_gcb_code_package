"""Phase 9 future SSP raster Monte Carlo for NetC.

This extends Phase 8.5 future spatial screening from p50 deterministic maps
to uncertainty maps. It keeps the Phase 8 mechanism:

    NetC balance = H1 positive future Delta Cgrass sink
                   - H2 annualized grazing soil-carbon loss
                   - H3 livestock emissions

Negative values indicate carbon deficit. Outputs are q05/q50/q95 balance maps
and deficit-probability maps for each SSP, year, and soil depth.
"""

from __future__ import annotations

import math
import os
from pathlib import Path

import numpy as np
import pandas as pd
import rasterio
from rasterio.windows import Window


ROOT = Path(__file__).resolve().parents[1]
CHECK_DIR = ROOT / "outputs/checks"
OUT_DIR = ROOT / "data_processed/netc/future_uncertainty_mc"

FUTURE_H1_SUMMARY = CHECK_DIR / "phase8_future_npp_fbnpp_delta_cgrass_proxy_summary.csv"
FUTURE_ACTIVITY = CHECK_DIR / "phase8_future_livestock_activity_envelope_2030_2100_snapshots.csv"
FUTURE_EMISSIONS = CHECK_DIR / "phase8_future_livestock_emissions_envelope_total_2030_2100_snapshots.csv"
H2_HISTORICAL = CHECK_DIR / "phase5_historical_grazing_intensity_and_loss_summary_2001_2024.csv"

GRAZING_WEIGHT_2020 = (
    ROOT
    / "data_processed/livestock/grazing_intensity_sheep_unit_per_grassland_km2_2020_historical_glw2020_scaled.tif"
)
FUTURE_GRASS = (
    ROOT
    / "data_interim/future_lulc/global_1km_lulc_ssp_rcp_2020_2100_epsg6933"
    / "future_lulc_grassland_binary_{ssp}_{year}_epsg6933_1km.tif"
)
H2_LOSS_RASTERS = {
    "topsoil_0_30cm": ROOT
    / "data_processed/grazing_loss/historical_empirical/cgrazing_loss_topsoil_0_30cm_2020_empirical_class_mean_kgC_m2.tif",
    "one_meter_0_100cm": ROOT
    / "data_processed/grazing_loss/historical_empirical/cgrazing_loss_one_meter_0_100cm_2020_empirical_class_mean_kgC_m2.tif",
}

RUNS = 1000
RANDOM_SEED = 20260428
C_TO_CO2 = 44.0 / 12.0
SOC_RESPONSE_YEARS = 20.0
CELL_AREA_M2 = 1_000_000.0
NODATA_FLOAT = -9999.0
CHUNK = 128

COMBINED_SUMMARY = CHECK_DIR / "phase9_future_spatial_mc_summary_2030_2100.csv"
REPORT = CHECK_DIR / "phase9_future_spatial_mc_report_2030_2100.md"


def available_grass_years(ssp: str) -> list[int]:
    years: list[int] = []
    for path in FUTURE_GRASS.parent.glob(f"future_lulc_grassland_binary_{ssp}_*_epsg6933_1km.tif"):
        for part in path.name.split("_"):
            if part.isdigit() and len(part) == 4:
                years.append(int(part))
                break
    return sorted(set(years))


def grass_path_for(ssp: str, year: int) -> Path:
    exact = Path(str(FUTURE_GRASS).format(ssp=ssp, year=year))
    if exact.exists():
        return exact
    years = available_grass_years(ssp)
    if not years:
        raise FileNotFoundError(f"No future grassland rasters available for {ssp}")
    nearest = min(years, key=lambda y: (abs(y - year), y))
    return Path(str(FUTURE_GRASS).format(ssp=ssp, year=nearest))


def clean(arr: np.ndarray, nodata: float | int | None) -> np.ndarray:
    out = arr.astype("float32", copy=False)
    if nodata is not None:
        out = np.where(out == nodata, np.nan, out)
    return np.where(np.isfinite(out), out, np.nan).astype("float32")


def lognormal_unit_mean(rng: np.random.Generator, cv: float, size: int) -> np.ndarray:
    sigma = math.sqrt(math.log1p(cv * cv))
    mu = -0.5 * sigma * sigma
    return rng.lognormal(mean=mu, sigma=sigma, size=size).astype("float32")


def triangular_component(
    rng: np.random.Generator,
    low: float,
    mode: float,
    high: float,
    size: int,
) -> np.ndarray:
    low = max(0.0, min(low, mode, high))
    high = max(low, mode, high)
    mode = min(max(mode, low), high)
    if high == low:
        return np.full(size, mode, dtype="float32")
    return rng.triangular(low, mode, high, size=size).astype("float32")


def output_profile(profile: dict) -> dict:
    out = profile.copy()
    out.update(dtype="float32", nodata=NODATA_FLOAT, compress="deflate", predictor=2, count=1)
    return out


def iter_windows(width: int, height: int) -> list[Window]:
    windows = []
    for row_off in range(0, height, CHUNK):
        for col_off in range(0, width, CHUNK):
            windows.append(
                Window(
                    col_off=col_off,
                    row_off=row_off,
                    width=min(CHUNK, width - col_off),
                    height=min(CHUNK, height - row_off),
                )
            )
    return windows


def quantile_values(df: pd.DataFrame, column: str, keys: tuple[str, int]) -> tuple[float, float, float]:
    ssp, year = keys
    subset = df[(df["target_ssp"].eq(ssp)) & (df["year"].eq(year))].set_index("quantile")
    p50 = float(subset[column].get("p50", subset[column].get("mean")))
    p05 = float(subset[column].get("p05", p50))
    p95 = float(subset[column].get("p95", p50))
    return p05, p50, p95


def activity_quantile_values(df: pd.DataFrame, keys: tuple[str, int]) -> tuple[float, float, float]:
    ssp, year = keys
    subset = df[(df["target_ssp"].eq(ssp)) & (df["year"].eq(year))]
    if subset.empty:
        raise ValueError(f"Missing future activity envelope for {ssp} {year}")
    row = subset.iloc[0]
    return (
        float(row["future_grazing_intensity_su_per_grass_km2_p05"]),
        float(row["future_grazing_intensity_su_per_grass_km2_p50"]),
        float(row["future_grazing_intensity_su_per_grass_km2_p95"]),
    )


def raster_set_complete(ssp: str, year: int, depth: str) -> bool:
    if os.environ.get("PHASE9_FORCE_REBUILD", "").strip().lower() in {"1", "true", "yes"}:
        return False
    paths = [
        OUT_DIR / f"future_netc_balance_{ssp}_{year}_{depth}_mc_q05_kgCO2e_m2.tif",
        OUT_DIR / f"future_netc_balance_{ssp}_{year}_{depth}_mc_q50_kgCO2e_m2.tif",
        OUT_DIR / f"future_netc_balance_{ssp}_{year}_{depth}_mc_q95_kgCO2e_m2.tif",
        OUT_DIR / f"future_netc_deficit_probability_{ssp}_{year}_{depth}_mc.tif",
    ]
    return all(path.exists() and path.stat().st_size > 0 for path in paths)


def build_one(
    ssp: str,
    year: int,
    depth: str,
    h1_raster: Path,
    baseline_intensity: float,
    activity_envelope: tuple[float, float, float],
    emissions_envelope_tco2e: tuple[float, float, float],
) -> dict[str, object]:
    seed = RANDOM_SEED + year * 10 + ["ssp126", "ssp245", "ssp370", "ssp585"].index(ssp)
    if depth == "one_meter_0_100cm":
        seed += 5
    rng = np.random.default_rng(seed)

    h1_mult = lognormal_unit_mean(rng, cv=0.30, size=RUNS)
    h2_response = rng.triangular(left=0.70, mode=1.00, right=1.40, size=RUNS).astype("float32")
    h3_factor = rng.triangular(left=0.80, mode=1.00, right=1.25, size=RUNS).astype("float32")
    activity_draw = triangular_component(rng, *activity_envelope, size=RUNS) / baseline_intensity
    emissions_draw_kgco2 = triangular_component(rng, *emissions_envelope_tco2e, size=RUNS) * 1000.0

    q05_path = OUT_DIR / f"future_netc_balance_{ssp}_{year}_{depth}_mc_q05_kgCO2e_m2.tif"
    q50_path = OUT_DIR / f"future_netc_balance_{ssp}_{year}_{depth}_mc_q50_kgCO2e_m2.tif"
    q95_path = OUT_DIR / f"future_netc_balance_{ssp}_{year}_{depth}_mc_q95_kgCO2e_m2.tif"
    prob_path = OUT_DIR / f"future_netc_deficit_probability_{ssp}_{year}_{depth}_mc.tif"

    grass_path = grass_path_for(ssp, year)
    loss_path = H2_LOSS_RASTERS[depth]

    with (
        rasterio.open(h1_raster) as h1_src,
        rasterio.open(grass_path) as grass_src,
        rasterio.open(GRAZING_WEIGHT_2020) as weight_src,
    ):
        h1_full = clean(h1_src.read(1), h1_src.nodata)
        grass_full = clean(grass_src.read(1), grass_src.nodata)
        weight_full = clean(weight_src.read(1), weight_src.nodata)
        valid_full = (grass_full == 1) & np.isfinite(h1_full)
        weight_full = np.where(valid_full & (weight_full > 0), weight_full, 0.0)
        weight_sum = float(np.nansum(weight_full))
        valid_area_km2 = float(np.nansum(valid_full))
        profile = h1_src.profile.copy()

    valid_area_m2 = 0.0
    deficit_prob_area_weighted_sum = 0.0
    certain_deficit_area_m2 = 0.0
    likely_deficit_area_m2 = 0.0
    possible_surplus_area_m2 = 0.0

    with (
        rasterio.open(h1_raster) as h1_src,
        rasterio.open(grass_path) as grass_src,
        rasterio.open(GRAZING_WEIGHT_2020) as weight_src,
        rasterio.open(loss_path) as loss_src,
        rasterio.open(q05_path, "w", **output_profile(profile)) as q05_dst,
        rasterio.open(q50_path, "w", **output_profile(profile)) as q50_dst,
        rasterio.open(q95_path, "w", **output_profile(profile)) as q95_dst,
        rasterio.open(prob_path, "w", **output_profile(profile)) as prob_dst,
    ):
        for window in iter_windows(h1_src.width, h1_src.height):
            h1_delta = clean(h1_src.read(1, window=window), h1_src.nodata) * C_TO_CO2
            grass = clean(grass_src.read(1, window=window), grass_src.nodata)
            weight = clean(weight_src.read(1, window=window), weight_src.nodata)
            base_loss = clean(loss_src.read(1, window=window), loss_src.nodata) * C_TO_CO2 / SOC_RESPONSE_YEARS

            valid = (grass == 1) & np.isfinite(h1_delta) & np.isfinite(base_loss)
            q05 = np.full(h1_delta.shape, np.nan, dtype="float32")
            q50 = np.full(h1_delta.shape, np.nan, dtype="float32")
            q95 = np.full(h1_delta.shape, np.nan, dtype="float32")
            prob = np.full(h1_delta.shape, np.nan, dtype="float32")

            if np.any(valid):
                sink = np.maximum(h1_delta[valid], 0.0).astype("float32")
                loss = np.maximum(base_loss[valid], 0.0).astype("float32")
                w = np.where(weight[valid] > 0, weight[valid], 0.0).astype("float32")
                emission_base = (w / weight_sum / CELL_AREA_M2).astype("float32") if weight_sum > 0 else w

                draws = (
                    sink[:, None] * h1_mult[None, :]
                    - loss[:, None] * activity_draw[None, :] * h2_response[None, :]
                    - emission_base[:, None] * emissions_draw_kgco2[None, :] * h3_factor[None, :]
                )
                q05_v, q50_v, q95_v = np.quantile(draws, [0.05, 0.50, 0.95], axis=1)
                prob_v = np.mean(draws < 0.0, axis=1)

                q05[valid] = q05_v.astype("float32")
                q50[valid] = q50_v.astype("float32")
                q95[valid] = q95_v.astype("float32")
                prob[valid] = prob_v.astype("float32")

                area = np.full(prob_v.shape, CELL_AREA_M2, dtype="float64")
                valid_area_m2 += float(np.sum(area))
                deficit_prob_area_weighted_sum += float(np.sum(prob_v * area))
                certain_deficit_area_m2 += float(np.sum(area[prob_v >= 0.95]))
                likely_deficit_area_m2 += float(np.sum(area[prob_v >= 0.50]))
                possible_surplus_area_m2 += float(np.sum(area[prob_v < 0.50]))

            for dst, arr in [(q05_dst, q05), (q50_dst, q50), (q95_dst, q95), (prob_dst, prob)]:
                dst.write(np.where(np.isfinite(arr), arr, NODATA_FLOAT).astype("float32"), 1, window=window)

    return {
        "target_ssp": ssp,
        "year": year,
        "soil_depth": depth,
        "runs": RUNS,
        "valid_future_h1_grass_area_km2": valid_area_km2,
        "area_weighted_deficit_probability": deficit_prob_area_weighted_sum / valid_area_m2
        if valid_area_m2
        else np.nan,
        "certain_deficit_area_probability_ge_0_95_km2": certain_deficit_area_m2 / 1e6,
        "likely_deficit_area_probability_ge_0_50_km2": likely_deficit_area_m2 / 1e6,
        "possible_surplus_area_probability_lt_0_50_km2": possible_surplus_area_m2 / 1e6,
        "q05_raster": str(q05_path.relative_to(ROOT)),
        "q50_raster": str(q50_path.relative_to(ROOT)),
        "q95_raster": str(q95_path.relative_to(ROOT)),
        "deficit_probability_raster": str(prob_path.relative_to(ROOT)),
        "status": "future_spatial_mc_with_20yr_annualized_soc_loss",
    }


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    CHECK_DIR.mkdir(parents=True, exist_ok=True)

    h1_table = pd.read_csv(FUTURE_H1_SUMMARY)[["target_ssp", "year", "delta_cgrass_raster"]]
    activity = pd.read_csv(FUTURE_ACTIVITY)
    emissions = pd.read_csv(FUTURE_EMISSIONS)
    h2 = pd.read_csv(H2_HISTORICAL)
    baseline_intensity = float(h2.loc[h2["year"].eq(2020), "mean_intensity_su_km2"].iloc[0])

    records: list[dict[str, object]] = []
    for row in h1_table.sort_values(["target_ssp", "year"]).itertuples(index=False):
        ssp = str(row.target_ssp)
        year = int(row.year)
        h1_raster = ROOT / str(row.delta_cgrass_raster)
        activity_env = activity_quantile_values(activity, (ssp, year))
        emissions_env = quantile_values(emissions, "future_emission_tCO2e_yr", (ssp, year))
        for depth in H2_LOSS_RASTERS:
            if raster_set_complete(ssp, year, depth):
                print(f"Skipping existing future spatial MC: {ssp} {year} {depth}", flush=True)
            else:
                print(f"Running future spatial MC: {ssp} {year} {depth}", flush=True)
                records.append(
                    build_one(ssp, year, depth, h1_raster, baseline_intensity, activity_env, emissions_env)
                )
                continue

            # Rebuild summary from existing probability raster if output was already present.
            records.append(
                build_summary_from_existing(ssp, year, depth)
            )

    summary = pd.DataFrame(records).sort_values(["target_ssp", "year", "soil_depth"])
    summary.to_csv(COMBINED_SUMMARY, index=False, encoding="utf-8-sig")
    write_report(summary)
    print(f"Wrote combined summary: {COMBINED_SUMMARY}")
    print(f"Wrote report: {REPORT}")


def build_summary_from_existing(ssp: str, year: int, depth: str) -> dict[str, object]:
    prob_path = OUT_DIR / f"future_netc_deficit_probability_{ssp}_{year}_{depth}_mc.tif"
    q05_path = OUT_DIR / f"future_netc_balance_{ssp}_{year}_{depth}_mc_q05_kgCO2e_m2.tif"
    q50_path = OUT_DIR / f"future_netc_balance_{ssp}_{year}_{depth}_mc_q50_kgCO2e_m2.tif"
    q95_path = OUT_DIR / f"future_netc_balance_{ssp}_{year}_{depth}_mc_q95_kgCO2e_m2.tif"
    grass_path = grass_path_for(ssp, year)
    with rasterio.open(prob_path) as prob_src, rasterio.open(grass_path) as grass_src:
        prob = clean(prob_src.read(1), prob_src.nodata)
        grass = clean(grass_src.read(1), grass_src.nodata)
    valid = np.isfinite(prob) & (grass == 1)
    prob_v = prob[valid]
    valid_area_km2 = float(np.sum(valid))
    return {
        "target_ssp": ssp,
        "year": year,
        "soil_depth": depth,
        "runs": RUNS,
        "valid_future_h1_grass_area_km2": valid_area_km2,
        "area_weighted_deficit_probability": float(np.mean(prob_v)) if prob_v.size else np.nan,
        "certain_deficit_area_probability_ge_0_95_km2": float(np.sum(prob_v >= 0.95)),
        "likely_deficit_area_probability_ge_0_50_km2": float(np.sum(prob_v >= 0.50)),
        "possible_surplus_area_probability_lt_0_50_km2": float(np.sum(prob_v < 0.50)),
        "q05_raster": str(q05_path.relative_to(ROOT)),
        "q50_raster": str(q50_path.relative_to(ROOT)),
        "q95_raster": str(q95_path.relative_to(ROOT)),
        "deficit_probability_raster": str(prob_path.relative_to(ROOT)),
        "status": "future_spatial_mc_existing_outputs_assumed_current",
    }


def write_report(summary: pd.DataFrame) -> None:
    topsoil = summary[summary["soil_depth"].eq("topsoil_0_30cm")]
    meter = summary[summary["soil_depth"].eq("one_meter_0_100cm")]
    lines = [
        "# Phase 9 future SSP spatial Monte Carlo report",
        "",
        "This report summarizes future SSP raster Monte Carlo outputs under the Phase 8 future-H1 proxy and working uncertainty priors.",
        "",
        "Scope:",
        "- SSPs: ssp126, ssp245, ssp370, ssp585",
        f"- Years: {int(summary['year'].min())}-{int(summary['year'].max())}; rows follow available future-H1 annual inputs",
        "- Soil depths: topsoil_0_30cm and one_meter_0_100cm",
        "- Runs per combination: 1,000",
        "",
        "Outputs:",
        f"- Combined summary: `{COMBINED_SUMMARY.relative_to(ROOT)}`",
        f"- Raster directory: `{OUT_DIR.relative_to(ROOT)}`",
        "",
        "Key results:",
        f"- Completed combinations: {len(summary)}.",
        f"- Topsoil area-weighted deficit probability range: {topsoil['area_weighted_deficit_probability'].min():.3f}-{topsoil['area_weighted_deficit_probability'].max():.3f}.",
        f"- 0-100 cm area-weighted deficit probability range: {meter['area_weighted_deficit_probability'].min():.3f}-{meter['area_weighted_deficit_probability'].max():.3f}.",
        "",
        "Boundary:",
        "This is a future spatial MC screening layer. It now uses historical-CMIP6/ERA5-Land delta-mapped climate inputs where available, Sun Table S4 fBNPP coefficients, and the Ren class-bridge grazing response. H2 grazing-related SOC stock deficits are converted to CO2e and annualized with the main 20-year response horizon before SSP activity scaling. It remains limited by emission-factor uncertainty, remaining H1 turnover, livestock activity assumptions, and proxy spatial allocation of future livestock emissions.",
    ]
    REPORT.write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
