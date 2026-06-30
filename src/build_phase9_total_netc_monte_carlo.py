"""Phase 9 total-level Monte Carlo uncertainty propagation for NetC.

This is the first H5 implementation layer. It keeps the analysis at the
annual/SSP total level so that the uncertainty chain is auditable before
expensive raster probability maps are generated.

Convention:
    netc_balance = H1 positive grassland carbon sink
                   - H2 grazing soil-carbon loss
                   - H3 livestock CH4/N2O emissions

Positive values mean residual climate benefit. Negative values mean the
additional sink is offset by grazing-related losses and emissions.
"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]

HISTORICAL_INPUT = ROOT / "outputs/checks/phase7_historical_netc_proxy_summary_2001_2024.csv"
FUTURE_INPUT = ROOT / "outputs/checks/phase8_future_netc_with_future_h1_proxy_2030_2100_snapshots.csv"

OUT_DIR = ROOT / "outputs/uncertainty/total_netc_monte_carlo"
CHECK_DIR = ROOT / "outputs/checks"

RANDOM_SEED = 20260428
RUNS = 1000

HISTORICAL_SUMMARY = OUT_DIR / "phase9_historical_total_netc_mc_summary.csv"
FUTURE_SUMMARY = OUT_DIR / "phase9_future_total_netc_mc_summary.csv"
COMBINED_SUMMARY = CHECK_DIR / "phase9_total_netc_monte_carlo_summary.csv"
ASSUMPTIONS = OUT_DIR / "phase9_total_netc_monte_carlo_assumptions.csv"
REPORT = CHECK_DIR / "phase9_total_netc_monte_carlo_report.md"


def lognormal_unit_mean(rng: np.random.Generator, cv: float, size: int) -> np.ndarray:
    """Return positive multipliers with arithmetic mean close to 1."""
    sigma = math.sqrt(math.log1p(cv * cv))
    mu = -0.5 * sigma * sigma
    return rng.lognormal(mean=mu, sigma=sigma, size=size)


def triangular_unit(
    rng: np.random.Generator,
    low: float,
    mode: float,
    high: float,
    size: int,
) -> np.ndarray:
    return rng.triangular(left=low, mode=mode, right=high, size=size)


def triangular_component(
    rng: np.random.Generator,
    low: float,
    mode: float,
    high: float,
    size: int,
) -> np.ndarray:
    """Sample a positive component from p05/p50/p95 envelope values."""
    if not np.isfinite(low) or not np.isfinite(mode) or not np.isfinite(high):
        return np.full(size, mode, dtype="float64")
    low = max(0.0, min(low, mode, high))
    high = max(low, mode, high)
    mode = min(max(mode, low), high)
    if high == low:
        return np.full(size, mode, dtype="float64")
    return rng.triangular(left=low, mode=mode, right=high, size=size)


def summarize_draws(draws: np.ndarray) -> dict[str, float]:
    qs = np.quantile(draws, [0.025, 0.05, 0.5, 0.95, 0.975])
    return {
        "netc_balance_mean_MtCO2e": float(np.mean(draws)),
        "netc_balance_q025_MtCO2e": float(qs[0]),
        "netc_balance_q05_MtCO2e": float(qs[1]),
        "netc_balance_q50_MtCO2e": float(qs[2]),
        "netc_balance_q95_MtCO2e": float(qs[3]),
        "netc_balance_q975_MtCO2e": float(qs[4]),
        "deficit_probability": float(np.mean(draws < 0.0)),
        "surplus_probability": float(np.mean(draws > 0.0)),
        "near_balance_probability_abs_lt_100MtCO2e": float(np.mean(np.abs(draws) < 100.0)),
    }


def build_historical_mc(rng: np.random.Generator) -> pd.DataFrame:
    df = pd.read_csv(HISTORICAL_INPUT)
    records: list[dict[str, object]] = []

    for row in df.itertuples(index=False):
        h1_sink = max(0.0, float(row.delta_cgrass_total_MtCO2e))
        grazing_loss = max(0.0, float(row.cgrazing_loss_total_MtCO2e))
        livestock_emissions = max(0.0, float(row.clivestock_total_MtCO2e))

        h1_multiplier = lognormal_unit_mean(rng, cv=0.20, size=RUNS)
        h2_multiplier = triangular_unit(rng, low=0.70, mode=1.00, high=1.40, size=RUNS)
        h3_multiplier = triangular_unit(rng, low=0.80, mode=1.00, high=1.25, size=RUNS)

        sink_draw = h1_sink * h1_multiplier
        grazing_draw = grazing_loss * h2_multiplier
        livestock_draw = livestock_emissions * h3_multiplier
        balance = sink_draw - grazing_draw - livestock_draw

        out = {
            "period": "historical",
            "target_ssp": "historical",
            "year": int(row.year),
            "soil_depth": row.depth,
            "runs": RUNS,
            "h1_positive_sink_base_MtCO2e": h1_sink,
            "cgrazing_loss_base_MtCO2e": grazing_loss,
            "clivestock_emissions_base_MtCO2e": livestock_emissions,
            "activity_envelope": "not_applicable_historical_inventory_multiplier",
            "uncertainty_status": "screening_total_level_mc_not_raster_probability",
        }
        out.update(summarize_draws(balance))
        records.append(out)

    return pd.DataFrame.from_records(records)


def future_component_envelope(group: pd.DataFrame, column: str) -> tuple[float, float, float]:
    values = group.set_index("quantile")[column]
    p50 = float(values.get("p50", values.get("mean")))
    p05 = float(values.get("p05", p50))
    p95 = float(values.get("p95", p50))
    return p05, p50, p95


def build_future_mc(rng: np.random.Generator) -> pd.DataFrame:
    df = pd.read_csv(FUTURE_INPUT)
    group_cols = ["target_ssp", "year", "soil_depth"]
    records: list[dict[str, object]] = []

    for keys, group in df.groupby(group_cols, sort=True):
        target_ssp, year, soil_depth = keys
        p50_row = group.loc[group["quantile"].eq("p50")]
        if p50_row.empty:
            p50_row = group.loc[group["quantile"].eq("mean")]
        p50_row = p50_row.iloc[0]

        h1_sink = max(0.0, float(p50_row["h1_positive_sink_MtCO2e"]))
        grazing_p05, grazing_p50, grazing_p95 = future_component_envelope(
            group, "cgrazing_loss_MtCO2e"
        )
        livestock_p05, livestock_p50, livestock_p95 = future_component_envelope(
            group, "clivestock_emissions_MtCO2e"
        )

        h1_multiplier = lognormal_unit_mean(rng, cv=0.30, size=RUNS)
        h2_response_multiplier = triangular_unit(
            rng, low=0.70, mode=1.00, high=1.40, size=RUNS
        )
        h3_factor_multiplier = triangular_unit(
            rng, low=0.80, mode=1.00, high=1.25, size=RUNS
        )

        sink_draw = h1_sink * h1_multiplier
        grazing_activity_draw = triangular_component(
            rng, grazing_p05, grazing_p50, grazing_p95, size=RUNS
        )
        livestock_activity_draw = triangular_component(
            rng, livestock_p05, livestock_p50, livestock_p95, size=RUNS
        )
        grazing_draw = grazing_activity_draw * h2_response_multiplier
        livestock_draw = livestock_activity_draw * h3_factor_multiplier
        balance = sink_draw - grazing_draw - livestock_draw

        out = {
            "period": "future",
            "target_ssp": target_ssp,
            "year": int(year),
            "soil_depth": soil_depth,
            "runs": RUNS,
            "h1_positive_sink_base_MtCO2e": h1_sink,
            "cgrazing_loss_base_MtCO2e": grazing_p50,
            "clivestock_emissions_base_MtCO2e": livestock_p50,
            "cgrazing_loss_p05_MtCO2e": grazing_p05,
            "cgrazing_loss_p95_MtCO2e": grazing_p95,
            "clivestock_emissions_p05_MtCO2e": livestock_p05,
            "clivestock_emissions_p95_MtCO2e": livestock_p95,
            "activity_envelope": "future_p05_p50_p95_triangular_plus_process_multiplier",
            "uncertainty_status": "screening_total_level_mc_not_raster_probability",
        }
        out.update(summarize_draws(balance))
        records.append(out)

    return pd.DataFrame.from_records(records)


def write_assumptions() -> None:
    assumptions = pd.DataFrame(
        [
            {
                "module": "monte_carlo",
                "parameter": "runs",
                "distribution": "fixed",
                "value": RUNS,
                "source": "uncertainty_config.yml minimum_runs",
                "status": "initial implementation",
            },
            {
                "module": "H1",
                "parameter": "historical_positive_delta_cgrass_multiplier",
                "distribution": "lognormal_unit_mean",
                "value": "cv=0.20",
                "source": "NPP/Sun Table S4 fBNPP/turnover working uncertainty",
                "status": "Sun Table S4 fBNPP entered; biomass-turnover calibration still pending",
            },
            {
                "module": "H1",
                "parameter": "future_positive_delta_cgrass_multiplier",
                "distribution": "lognormal_unit_mean",
                "value": "cv=0.30",
                "source": "future NPP emulator + Sun Table S4 fBNPP + CMIP forcing uncertainty",
                "status": "delta-mapped CMIP6 screening input; fBNPP entered and turnover calibration still pending",
            },
            {
                "module": "H2",
                "parameter": "grazing_soil_carbon_loss_multiplier",
                "distribution": "triangular",
                "value": "low=0.70, mode=1.00, high=1.40",
                "source": "uncertainty_config.yml grazing_response and SoilGrids branches",
                "status": "working prior",
            },
            {
                "module": "H3",
                "parameter": "livestock_emission_multiplier",
                "distribution": "triangular",
                "value": "low=0.80, mode=1.00, high=1.25",
                "source": "uncertainty_config.yml emission_factors and gwp branches",
                "status": "working prior",
            },
            {
                "module": "future_activity",
                "parameter": "grazing_and_livestock_activity_envelope",
                "distribution": "component triangular from p05/p50/p95 rows",
                "value": "per SSP-year-depth",
                "source": str(FUTURE_INPUT.relative_to(ROOT)),
                "status": "uses Phase 8 future livestock envelope",
            },
        ]
    )
    assumptions.to_csv(ASSUMPTIONS, index=False, encoding="utf-8-sig")


def write_report(historical: pd.DataFrame, future: pd.DataFrame) -> None:
    hist_2024 = historical[
        (historical["year"].eq(2024)) & (historical["soil_depth"].eq("topsoil_0_30cm"))
    ].iloc[0]
    fut_topsoil = future[future["soil_depth"].eq("topsoil_0_30cm")]
    fut_worst = fut_topsoil.sort_values("netc_balance_q50_MtCO2e").iloc[0]
    fut_best = fut_topsoil.sort_values("netc_balance_q50_MtCO2e", ascending=False).iloc[0]

    lines = [
        "# Phase 9 total-level NetC Monte Carlo report",
        "",
        "## Purpose",
        "",
        "This first H5 Monte Carlo layer tests whether the sign of NetC is robust when H1 carbon gains, H2 grazing soil-carbon loss, H3 livestock emissions, and future activity envelopes are perturbed at the total-accounting level.",
        "",
        "NetC balance is defined as `H1 positive sink - H2 loss - H3 emissions`. Negative values indicate that grassland carbon gains are offset.",
        "",
        "## Inputs",
        "",
        f"- Historical NetC proxy: `{HISTORICAL_INPUT.relative_to(ROOT)}`",
        f"- Future NetC future-H1 proxy: `{FUTURE_INPUT.relative_to(ROOT)}`",
        f"- Assumption table: `{ASSUMPTIONS.relative_to(ROOT)}`",
        "",
        "## Key results",
        "",
        f"- Historical 2024 topsoil median NetC balance: {hist_2024['netc_balance_q50_MtCO2e']:.1f} MtCO2e; 5-95% interval: {hist_2024['netc_balance_q05_MtCO2e']:.1f} to {hist_2024['netc_balance_q95_MtCO2e']:.1f}; deficit probability: {hist_2024['deficit_probability']:.3f}.",
        f"- Future topsoil strongest median deficit in this screening MC: {fut_worst['target_ssp']} {int(fut_worst['year'])}, median NetC balance {fut_worst['netc_balance_q50_MtCO2e']:.1f} MtCO2e; deficit probability {fut_worst['deficit_probability']:.3f}.",
        f"- Future topsoil least negative median balance in this screening MC: {fut_best['target_ssp']} {int(fut_best['year'])}, median NetC balance {fut_best['netc_balance_q50_MtCO2e']:.1f} MtCO2e; deficit probability {fut_best['deficit_probability']:.3f}.",
        "",
        "## Interpretation boundary",
        "",
        "This is a total-level screening Monte Carlo, not a raster probability map. It supports the main storyline as a robustness check: under current closeout priors, Sun Table S4 fBNPP, the Ren class-bridge grazing response, and delta-mapped CMIP6 screening inputs, offset risk remains high. Final H5 can still be refined through stronger pixel-level uncertainty propagation, emission-factor uncertainty, remaining H1 turnover, livestock-scenario assumptions, and spatial livestock-emission calibration.",
    ]
    REPORT.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    CHECK_DIR.mkdir(parents=True, exist_ok=True)

    rng = np.random.default_rng(RANDOM_SEED)
    historical = build_historical_mc(rng)
    future = build_future_mc(rng)

    historical.to_csv(HISTORICAL_SUMMARY, index=False, encoding="utf-8-sig")
    future.to_csv(FUTURE_SUMMARY, index=False, encoding="utf-8-sig")
    pd.concat([historical, future], ignore_index=True).to_csv(
        COMBINED_SUMMARY, index=False, encoding="utf-8-sig"
    )
    write_assumptions()
    write_report(historical, future)

    print(f"Wrote historical summary: {HISTORICAL_SUMMARY}")
    print(f"Wrote future summary: {FUTURE_SUMMARY}")
    print(f"Wrote combined summary: {COMBINED_SUMMARY}")
    print(f"Wrote report: {REPORT}")


if __name__ == "__main__":
    main()
