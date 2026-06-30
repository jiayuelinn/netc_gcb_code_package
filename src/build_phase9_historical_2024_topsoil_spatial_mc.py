"""Phase 9 raster Monte Carlo prototype for historical 2024 NetC.

This is intentionally narrow: one key historical year, processed by windows.
It validates the pixel-level H5 workflow before expanding to all years, depths,
and future SSP snapshots.

Set PHASE9_YEAR and PHASE9_DEPTH to choose the target layer:
    PHASE9_YEAR=2001..2024
    topsoil_0_30cm (default)
    one_meter_0_100cm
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
PROJ_DATA = ROOT / ".python_packages" / "rasterio" / "proj_data"
if PROJ_DATA.exists():
    os.environ.setdefault("PROJ_LIB", str(PROJ_DATA))
    os.environ.setdefault("PROJ_DATA", str(PROJ_DATA))

YEAR = int(os.environ.get("PHASE9_YEAR", "2024"))
if YEAR < 2001 or YEAR > 2024:
    raise ValueError(f"Unsupported PHASE9_YEAR={YEAR}; expected 2001..2024")
DEPTH = os.environ.get("PHASE9_DEPTH", "topsoil_0_30cm")
DEPTHS = {
    "topsoil_0_30cm": "cgrazing_loss_topsoil_0_30cm_{year}_empirical_class_mean_kgC_m2.tif",
    "one_meter_0_100cm": "cgrazing_loss_one_meter_0_100cm_{year}_empirical_class_mean_kgC_m2.tif",
}
if DEPTH not in DEPTHS:
    raise ValueError(f"Unsupported PHASE9_DEPTH={DEPTH!r}; choose one of {sorted(DEPTHS)}")
RUNS = 1000
RANDOM_SEED = 20260428
C_TO_CO2 = 44.0 / 12.0
NODATA_FLOAT = -9999.0
CHUNK = 128

DELTA = (
    ROOT
    / "data_processed/grass_carbon/full_raster_delta_cgrass_proxy"
    / f"delta_cgrass_dynamic_fbnpp_proxy_{YEAR}_kgC_m2.tif"
)
LOSS = (
    ROOT
    / "data_processed/grazing_loss/historical_empirical"
    / DEPTHS[DEPTH].format(year=YEAR)
)
EMISSION = (
    ROOT
    / "data_processed/emissions/spatial_livestock_emissions"
    / f"livestock_emissions_total_ar6_{YEAR}_kgCO2e_m2_grass.tif"
)
GRASS = (
    ROOT
    / "data_interim/landcover/mcd12q1_grassland_1km_epsg6933/main_lc_type1_grass/fraction"
    / f"mcd12q1_main_lc_type1_grass_fraction_{YEAR}_epsg6933_1km.tif"
)

OUT_DIR = ROOT / "data_processed/netc/historical_uncertainty_mc"
CHECK_DIR = ROOT / "outputs/checks"
REPORT = CHECK_DIR / f"phase9_historical_{YEAR}_{DEPTH}_spatial_mc_report.md"
SUMMARY = CHECK_DIR / f"phase9_historical_{YEAR}_{DEPTH}_spatial_mc_summary.csv"


def lognormal_unit_mean(rng: np.random.Generator, cv: float, size: int) -> np.ndarray:
    sigma = math.sqrt(math.log1p(cv * cv))
    mu = -0.5 * sigma * sigma
    return rng.lognormal(mean=mu, sigma=sigma, size=size).astype("float32")


def output_profile(profile: dict) -> dict:
    out = profile.copy()
    out.update(dtype="float32", nodata=NODATA_FLOAT, compress="deflate", predictor=2, count=1)
    return out


def clean(arr: np.ndarray, nodata: float | int | None) -> np.ndarray:
    out = arr.astype("float32", copy=False)
    if nodata is not None:
        out = np.where(out == nodata, np.nan, out)
    out = np.where(np.isfinite(out), out, np.nan)
    return out


def iter_windows(width: int, height: int) -> list[Window]:
    windows: list[Window] = []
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


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    CHECK_DIR.mkdir(parents=True, exist_ok=True)

    rng = np.random.default_rng(RANDOM_SEED)
    h1_mult = lognormal_unit_mean(rng, cv=0.20, size=RUNS)
    h2_mult = rng.triangular(left=0.70, mode=1.00, right=1.40, size=RUNS).astype("float32")
    h3_mult = rng.triangular(left=0.80, mode=1.00, right=1.25, size=RUNS).astype("float32")

    q05_path = OUT_DIR / f"netc_balance_{DEPTH}_{YEAR}_mc_q05_kgCO2e_m2.tif"
    q50_path = OUT_DIR / f"netc_balance_{DEPTH}_{YEAR}_mc_q50_kgCO2e_m2.tif"
    q95_path = OUT_DIR / f"netc_balance_{DEPTH}_{YEAR}_mc_q95_kgCO2e_m2.tif"
    prob_path = OUT_DIR / f"netc_deficit_probability_{DEPTH}_{YEAR}_mc.tif"

    valid_area_m2 = 0.0
    deficit_prob_area_weighted_sum = 0.0
    certain_deficit_area_m2 = 0.0
    likely_deficit_area_m2 = 0.0
    possible_surplus_area_m2 = 0.0

    with (
        rasterio.open(DELTA) as delta_src,
        rasterio.open(LOSS) as loss_src,
        rasterio.open(EMISSION) as emission_src,
        rasterio.open(GRASS) as grass_src,
        rasterio.open(q05_path, "w", **output_profile(delta_src.profile)) as q05_dst,
        rasterio.open(q50_path, "w", **output_profile(delta_src.profile)) as q50_dst,
        rasterio.open(q95_path, "w", **output_profile(delta_src.profile)) as q95_dst,
        rasterio.open(prob_path, "w", **output_profile(delta_src.profile)) as prob_dst,
    ):
        pixel_area_m2 = abs(delta_src.transform.a * delta_src.transform.e)

        for window in iter_windows(delta_src.width, delta_src.height):
            delta = clean(delta_src.read(1, window=window), delta_src.nodata) * C_TO_CO2
            loss = clean(loss_src.read(1, window=window), loss_src.nodata) * C_TO_CO2
            emission = clean(emission_src.read(1, window=window), emission_src.nodata)
            grass = clean(grass_src.read(1, window=window), grass_src.nodata)

            valid = np.isfinite(delta) & np.isfinite(loss) & np.isfinite(emission) & np.isfinite(grass) & (grass > 0)

            q05 = np.full(delta.shape, np.nan, dtype="float32")
            q50 = np.full(delta.shape, np.nan, dtype="float32")
            q95 = np.full(delta.shape, np.nan, dtype="float32")
            prob = np.full(delta.shape, np.nan, dtype="float32")

            if np.any(valid):
                sink = np.maximum(delta[valid], 0.0).astype("float32")
                loss_v = np.maximum(loss[valid], 0.0).astype("float32")
                emission_v = np.maximum(emission[valid], 0.0).astype("float32")

                draws = (
                    sink[:, None] * h1_mult[None, :]
                    - loss_v[:, None] * h2_mult[None, :]
                    - emission_v[:, None] * h3_mult[None, :]
                )
                q05_v, q50_v, q95_v = np.quantile(draws, [0.05, 0.50, 0.95], axis=1)
                prob_v = np.mean(draws < 0.0, axis=1)

                q05[valid] = q05_v.astype("float32")
                q50[valid] = q50_v.astype("float32")
                q95[valid] = q95_v.astype("float32")
                prob[valid] = prob_v.astype("float32")

                area = grass[valid].astype("float64") * pixel_area_m2
                valid_area_m2 += float(np.sum(area))
                deficit_prob_area_weighted_sum += float(np.sum(prob_v * area))
                certain_deficit_area_m2 += float(np.sum(area[prob_v >= 0.95]))
                likely_deficit_area_m2 += float(np.sum(area[prob_v >= 0.50]))
                possible_surplus_area_m2 += float(np.sum(area[prob_v < 0.50]))

            for dst, arr in [(q05_dst, q05), (q50_dst, q50), (q95_dst, q95), (prob_dst, prob)]:
                dst.write(np.where(np.isfinite(arr), arr, NODATA_FLOAT).astype("float32"), 1, window=window)

    summary = pd.DataFrame(
        [
            {
                "year": YEAR,
                "soil_depth": DEPTH,
                "runs": RUNS,
                "valid_grass_area_km2": valid_area_m2 / 1e6,
                "area_weighted_deficit_probability": deficit_prob_area_weighted_sum / valid_area_m2,
                "certain_deficit_area_probability_ge_0_95_km2": certain_deficit_area_m2 / 1e6,
                "likely_deficit_area_probability_ge_0_50_km2": likely_deficit_area_m2 / 1e6,
                "possible_surplus_area_probability_lt_0_50_km2": possible_surplus_area_m2 / 1e6,
                "q05_raster": str(q05_path.relative_to(ROOT)),
                "q50_raster": str(q50_path.relative_to(ROOT)),
                "q95_raster": str(q95_path.relative_to(ROOT)),
                "deficit_probability_raster": str(prob_path.relative_to(ROOT)),
                "status": "historical_spatial_mc_prototype_not_full_phase9_raster_set",
            }
        ]
    )
    summary.to_csv(SUMMARY, index=False, encoding="utf-8-sig")

    s = summary.iloc[0]
    REPORT.write_text(
        "\n".join(
            [
                f"# Phase 9 historical 2024 {DEPTH} spatial Monte Carlo prototype",
                "",
                f"This raster prototype applies the same working priors as the total-level Phase 9.3 Monte Carlo to the historical 2024 {DEPTH} layer.",
                "",
                "Outputs:",
                f"- `{s['q05_raster']}`",
                f"- `{s['q50_raster']}`",
                f"- `{s['q95_raster']}`",
                f"- `{s['deficit_probability_raster']}`",
                "",
                "Key result:",
                f"- Area-weighted deficit probability: {s['area_weighted_deficit_probability']:.3f}.",
                f"- Area with deficit probability >= 0.95: {s['certain_deficit_area_probability_ge_0_95_km2']:.0f} km2.",
                "",
                "Boundary: this is one key historical spatial prototype only. Full H5 maps still need all years, both depths, and future SSP snapshots.",
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    print(f"Wrote summary: {SUMMARY}")
    print(f"Wrote report: {REPORT}")
    print(f"Wrote rasters to: {OUT_DIR}")


if __name__ == "__main__":
    main()
