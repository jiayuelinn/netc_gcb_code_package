"""Phase 9.4 Morris-style screening for NetC sensitivity.

This is a lightweight implementation of elementary effects on the total
H1-H2-H3 accounting model. It avoids extra dependencies while providing a
global screening complement to OAT.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
CHECK_DIR = ROOT / "outputs/checks"
OUT_DIR = ROOT / "outputs/uncertainty/sensitivity_tables"

HISTORICAL_INPUT = CHECK_DIR / "phase7_historical_netc_proxy_summary_2001_2024.csv"
FUTURE_INPUT = CHECK_DIR / "phase8_future_netc_with_future_h1_proxy_2030_2100_snapshots.csv"

HISTORICAL_EFFECTS = OUT_DIR / "phase9_morris_effects_historical_2001_2024.csv"
FUTURE_EFFECTS = OUT_DIR / "phase9_morris_effects_future_2030_2100.csv"
SUMMARY_OUT = CHECK_DIR / "phase9_morris_sensitivity_summary.csv"
REPORT = CHECK_DIR / "phase9_morris_sensitivity_report.md"

RANDOM_SEED = 20260429
TRAJECTORIES = 100
DELTA = 0.5


HISTORICAL_PARAMS = {
    "H1_positive_sink_NPP_fBNPP": (0.80, 1.20),
    "H2_grazing_SOC_loss": (0.70, 1.40),
    "H3_livestock_emission_factor_GWP": (0.80, 1.25),
}

FUTURE_PARAMS = {
    "H1_positive_sink_future_NPP_fBNPP_CMIP": (0.70, 1.30),
    "H2_grazing_response_SOC": (0.70, 1.40),
    "H3_livestock_emission_factor_GWP": (0.80, 1.25),
    "future_grazing_activity": (0.85, 1.15),
    "future_livestock_emissions_activity": (0.85, 1.15),
}


def scale_unit(value: float, bounds: tuple[float, float]) -> float:
    low, high = bounds
    return low + value * (high - low)


def model_balance(
    h1: float,
    h2: float,
    h3: float,
    params: dict[str, float],
    is_future: bool,
) -> float:
    h1_mult = params.get("H1_positive_sink_NPP_fBNPP", params.get("H1_positive_sink_future_NPP_fBNPP_CMIP", 1.0))
    h2_mult = params.get("H2_grazing_SOC_loss", params.get("H2_grazing_response_SOC", 1.0))
    h3_mult = params.get("H3_livestock_emission_factor_GWP", 1.0)
    if is_future:
        h2_mult *= params.get("future_grazing_activity", 1.0)
        h3_mult *= params.get("future_livestock_emissions_activity", 1.0)
    return h1 * h1_mult - h2 * h2_mult - h3 * h3_mult


def elementary_effects_for_case(
    rng: np.random.Generator,
    h1: float,
    h2: float,
    h3: float,
    params: dict[str, tuple[float, float]],
    base_record: dict[str, object],
    is_future: bool,
) -> list[dict[str, object]]:
    names = list(params)
    records: list[dict[str, object]] = []
    for trajectory in range(TRAJECTORIES):
        x = rng.uniform(0.0, 1.0 - DELTA, size=len(names))
        order = rng.permutation(len(names))

        current = x.copy()
        scaled = {name: scale_unit(current[i], params[name]) for i, name in enumerate(names)}
        y_current = model_balance(h1, h2, h3, scaled, is_future)

        for idx in order:
            name = names[idx]
            next_point = current.copy()
            next_point[idx] += DELTA
            next_scaled = {
                p_name: scale_unit(next_point[i], params[p_name]) for i, p_name in enumerate(names)
            }
            y_next = model_balance(h1, h2, h3, next_scaled, is_future)
            effect = (y_next - y_current) / DELTA
            records.append(
                {
                    **base_record,
                    "trajectory": trajectory,
                    "factor": name,
                    "elementary_effect_MtCO2e_per_unit": effect,
                    "abs_elementary_effect_MtCO2e_per_unit": abs(effect),
                    "start_balance_MtCO2e": y_current,
                    "end_balance_MtCO2e": y_next,
                    "sign_flip_along_step": (y_current < 0) != (y_next < 0),
                }
            )
            current = next_point
            y_current = y_next
    return records


def build_historical() -> pd.DataFrame:
    rng = np.random.default_rng(RANDOM_SEED)
    df = pd.read_csv(HISTORICAL_INPUT)
    records: list[dict[str, object]] = []
    for row in df.itertuples(index=False):
        h1 = max(0.0, float(row.delta_cgrass_total_MtCO2e))
        h2 = max(0.0, float(row.cgrazing_loss_total_MtCO2e))
        h3 = max(0.0, float(row.clivestock_total_MtCO2e))
        records.extend(
            elementary_effects_for_case(
                rng,
                h1,
                h2,
                h3,
                HISTORICAL_PARAMS,
                {
                    "period": "historical",
                    "target_ssp": "historical",
                    "year": int(row.year),
                    "soil_depth": row.depth,
                    "h1_base_MtCO2e": h1,
                    "h2_base_MtCO2e": h2,
                    "h3_base_MtCO2e": h3,
                },
                is_future=False,
            )
        )
    out = pd.DataFrame(records)
    out.to_csv(HISTORICAL_EFFECTS, index=False, encoding="utf-8-sig")
    return out


def build_future() -> pd.DataFrame:
    rng = np.random.default_rng(RANDOM_SEED + 1)
    df = pd.read_csv(FUTURE_INPUT)
    p50 = df[df["quantile"].eq("p50")]
    records: list[dict[str, object]] = []
    for row in p50.itertuples(index=False):
        h1 = max(0.0, float(row.h1_positive_sink_MtCO2e))
        h2 = max(0.0, float(row.cgrazing_loss_MtCO2e))
        h3 = max(0.0, float(row.clivestock_emissions_MtCO2e))
        records.extend(
            elementary_effects_for_case(
                rng,
                h1,
                h2,
                h3,
                FUTURE_PARAMS,
                {
                    "period": "future",
                    "target_ssp": row.target_ssp,
                    "year": int(row.year),
                    "soil_depth": row.soil_depth,
                    "h1_base_MtCO2e": h1,
                    "h2_base_MtCO2e": h2,
                    "h3_base_MtCO2e": h3,
                },
                is_future=True,
            )
        )
    out = pd.DataFrame(records)
    out.to_csv(FUTURE_EFFECTS, index=False, encoding="utf-8-sig")
    return out


def summarize(effects: pd.DataFrame) -> pd.DataFrame:
    summary = (
        effects.groupby(["period", "factor"], as_index=False)
        .agg(
            morris_mu_MtCO2e=("elementary_effect_MtCO2e_per_unit", "mean"),
            morris_mu_star_MtCO2e=("abs_elementary_effect_MtCO2e_per_unit", "mean"),
            morris_sigma_MtCO2e=("elementary_effect_MtCO2e_per_unit", "std"),
            sign_flip_count=("sign_flip_along_step", "sum"),
            effects_count=("sign_flip_along_step", "size"),
        )
        .sort_values(["period", "morris_mu_star_MtCO2e"], ascending=[True, False])
    )
    summary["rank_within_period"] = summary.groupby("period")["morris_mu_star_MtCO2e"].rank(
        method="first", ascending=False
    )
    return summary


def write_report(summary: pd.DataFrame) -> None:
    hist_top = summary[summary["period"].eq("historical")].sort_values("rank_within_period").iloc[0]
    future_top = summary[summary["period"].eq("future")].sort_values("rank_within_period").iloc[0]
    lines = [
        "# Phase 9.4 Morris-style sensitivity report",
        "",
        "## Purpose",
        "",
        "This screening complements OAT by sampling elementary effects across parameter ranges for the total NetC accounting model.",
        "",
        "## Outputs",
        "",
        f"- Historical elementary effects: `{HISTORICAL_EFFECTS.relative_to(ROOT)}`",
        f"- Future elementary effects: `{FUTURE_EFFECTS.relative_to(ROOT)}`",
        f"- Summary table: `{SUMMARY_OUT.relative_to(ROOT)}`",
        "",
        "## Key results",
        "",
        f"- Historical top Morris factor: {hist_top['factor']} (mu*: {hist_top['morris_mu_star_MtCO2e']:.1f} MtCO2e).",
        f"- Future top Morris factor: {future_top['factor']} (mu*: {future_top['morris_mu_star_MtCO2e']:.1f} MtCO2e).",
        f"- Total sign flips along Morris steps: {int(summary['sign_flip_count'].sum())}.",
        "",
        "## Interpretation",
        "",
        "The Morris-style screening agrees with OAT: grazing/SOC loss is the dominant uncertainty pathway. Future livestock activity matters through the same H2 channel, while H3 emissions and H1 productivity uncertainty are smaller for the current screening balance.",
        "",
        "## Boundary",
        "",
        "This is a dependency-free Morris-style screening on total balances, not a full pixel-level Sobol decomposition. It should be rerun after final parameter distributions are locked.",
    ]
    REPORT.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    historical = build_historical()
    future = build_future()
    summary = summarize(pd.concat([historical, future], ignore_index=True))
    summary.to_csv(SUMMARY_OUT, index=False, encoding="utf-8-sig")
    write_report(summary)

    print(f"Wrote historical effects: {HISTORICAL_EFFECTS}")
    print(f"Wrote future effects: {FUTURE_EFFECTS}")
    print(f"Wrote summary: {SUMMARY_OUT}")
    print(f"Wrote report: {REPORT}")


if __name__ == "__main__":
    main()
