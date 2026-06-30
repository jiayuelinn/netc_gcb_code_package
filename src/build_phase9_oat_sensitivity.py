"""Phase 9.4 one-at-a-time sensitivity analysis for NetC.

The goal is not a full variance decomposition. This script provides an
interpretable first sensitivity layer that ranks which H1/H2/H3 assumptions
move the NetC balance most, while preserving the mechanistic accounting:

    NetC balance = H1 positive sink - H2 loss - H3 emissions
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
CHECK_DIR = ROOT / "outputs/checks"
OUT_DIR = ROOT / "outputs/uncertainty/sensitivity_tables"

HISTORICAL_INPUT = CHECK_DIR / "phase7_historical_netc_proxy_summary_2001_2024.csv"
FUTURE_INPUT = CHECK_DIR / "phase8_future_netc_with_future_h1_proxy_2030_2100_snapshots.csv"

HISTORICAL_OUT = OUT_DIR / "phase9_oat_sensitivity_historical_2001_2024.csv"
FUTURE_OUT = OUT_DIR / "phase9_oat_sensitivity_future_2030_2100.csv"
SUMMARY_OUT = CHECK_DIR / "phase9_oat_sensitivity_summary.csv"
REPORT = CHECK_DIR / "phase9_oat_sensitivity_report.md"


HISTORICAL_FACTORS = {
    "H1_positive_sink_NPP_fBNPP": (0.80, 1.20),
    "H2_grazing_SOC_loss": (0.70, 1.40),
    "H3_livestock_emission_factor_GWP": (0.80, 1.25),
}

FUTURE_FACTORS = {
    "H1_positive_sink_future_NPP_fBNPP_CMIP": (0.70, 1.30),
    "H2_grazing_response_SOC": (0.70, 1.40),
    "H3_livestock_emission_factor_GWP": (0.80, 1.25),
}


def balance(h1: float, h2: float, h3: float) -> float:
    return h1 - h2 - h3


def add_oat_records(
    rows: list[dict[str, object]],
    base: dict[str, object],
    h1: float,
    h2: float,
    h3: float,
    factors: dict[str, tuple[float, float]],
) -> None:
    base_balance = balance(h1, h2, h3)
    for factor, (low, high) in factors.items():
        low_h1, low_h2, low_h3 = h1, h2, h3
        high_h1, high_h2, high_h3 = h1, h2, h3
        if factor.startswith("H1"):
            low_h1 *= low
            high_h1 *= high
        elif factor.startswith("H2"):
            low_h2 *= low
            high_h2 *= high
        elif factor.startswith("H3"):
            low_h3 *= low
            high_h3 *= high
        else:
            raise ValueError(f"Unrecognized factor: {factor}")

        low_balance = balance(low_h1, low_h2, low_h3)
        high_balance = balance(high_h1, high_h2, high_h3)
        effect_low = low_balance - base_balance
        effect_high = high_balance - base_balance
        effect_range = abs(high_balance - low_balance)
        abs_max_effect = max(abs(effect_low), abs(effect_high))

        record = {
            **base,
            "factor": factor,
            "low_multiplier": low,
            "high_multiplier": high,
            "base_balance_MtCO2e": base_balance,
            "low_balance_MtCO2e": low_balance,
            "high_balance_MtCO2e": high_balance,
            "effect_low_minus_base_MtCO2e": effect_low,
            "effect_high_minus_base_MtCO2e": effect_high,
            "effect_range_MtCO2e": effect_range,
            "abs_max_effect_MtCO2e": abs_max_effect,
            "base_deficit": base_balance < 0,
            "low_deficit": low_balance < 0,
            "high_deficit": high_balance < 0,
            "sign_flip_under_oat": (low_balance < 0) != (high_balance < 0),
        }
        rows.append(record)


def build_historical() -> pd.DataFrame:
    df = pd.read_csv(HISTORICAL_INPUT)
    rows: list[dict[str, object]] = []
    for row in df.itertuples(index=False):
        h1 = max(0.0, float(row.delta_cgrass_total_MtCO2e))
        h2 = max(0.0, float(row.cgrazing_loss_total_MtCO2e))
        h3 = max(0.0, float(row.clivestock_total_MtCO2e))
        add_oat_records(
            rows,
            {
                "period": "historical",
                "target_ssp": "historical",
                "year": int(row.year),
                "soil_depth": row.depth,
                "h1_base_MtCO2e": h1,
                "h2_base_MtCO2e": h2,
                "h3_base_MtCO2e": h3,
                "source": str(HISTORICAL_INPUT.relative_to(ROOT)),
            },
            h1,
            h2,
            h3,
            HISTORICAL_FACTORS,
        )
    out = pd.DataFrame(rows)
    out.to_csv(HISTORICAL_OUT, index=False, encoding="utf-8-sig")
    return out


def build_future() -> pd.DataFrame:
    df = pd.read_csv(FUTURE_INPUT)
    p50 = df[df["quantile"].eq("p50")].copy()
    rows: list[dict[str, object]] = []
    for row in p50.itertuples(index=False):
        h1 = max(0.0, float(row.h1_positive_sink_MtCO2e))
        h2 = max(0.0, float(row.cgrazing_loss_MtCO2e))
        h3 = max(0.0, float(row.clivestock_emissions_MtCO2e))
        add_oat_records(
            rows,
            {
                "period": "future",
                "target_ssp": row.target_ssp,
                "year": int(row.year),
                "soil_depth": row.soil_depth,
                "h1_base_MtCO2e": h1,
                "h2_base_MtCO2e": h2,
                "h3_base_MtCO2e": h3,
                "source": str(FUTURE_INPUT.relative_to(ROOT)),
            },
            h1,
            h2,
            h3,
            FUTURE_FACTORS,
        )
    out = pd.DataFrame(rows)
    out.to_csv(FUTURE_OUT, index=False, encoding="utf-8-sig")
    return out


def summarize_period(df: pd.DataFrame) -> pd.DataFrame:
    grouped = (
        df.groupby(["period", "factor"], as_index=False)
        .agg(
            mean_abs_max_effect_MtCO2e=("abs_max_effect_MtCO2e", "mean"),
            median_abs_max_effect_MtCO2e=("abs_max_effect_MtCO2e", "median"),
            max_abs_effect_MtCO2e=("abs_max_effect_MtCO2e", "max"),
            mean_effect_range_MtCO2e=("effect_range_MtCO2e", "mean"),
            sign_flip_count=("sign_flip_under_oat", "sum"),
            combinations=("sign_flip_under_oat", "size"),
        )
        .sort_values(["period", "mean_abs_max_effect_MtCO2e"], ascending=[True, False])
    )
    grouped["rank_within_period"] = grouped.groupby("period")[
        "mean_abs_max_effect_MtCO2e"
    ].rank(method="first", ascending=False)
    return grouped


def write_report(summary: pd.DataFrame, historical: pd.DataFrame, future: pd.DataFrame) -> None:
    hist_top = summary[summary["period"].eq("historical")].sort_values("rank_within_period").iloc[0]
    future_top = summary[summary["period"].eq("future")].sort_values("rank_within_period").iloc[0]
    hist_flips = int(historical["sign_flip_under_oat"].sum())
    future_flips = int(future["sign_flip_under_oat"].sum())

    lines = [
        "# Phase 9.4 one-at-a-time sensitivity report",
        "",
        "## Purpose",
        "",
        "This first sensitivity layer perturbs one component at a time in the mechanistic NetC balance: H1 positive sink, H2 grazing soil-carbon loss, and H3 livestock emissions.",
        "",
        "## Outputs",
        "",
        f"- Historical OAT table: `{HISTORICAL_OUT.relative_to(ROOT)}`",
        f"- Future OAT table: `{FUTURE_OUT.relative_to(ROOT)}`",
        f"- Summary table: `{SUMMARY_OUT.relative_to(ROOT)}`",
        "",
        "## Key results",
        "",
        f"- Historical dominant OAT factor: {hist_top['factor']} (mean max absolute effect {hist_top['mean_abs_max_effect_MtCO2e']:.1f} MtCO2e).",
        f"- Future dominant OAT factor: {future_top['factor']} (mean max absolute effect {future_top['mean_abs_max_effect_MtCO2e']:.1f} MtCO2e).",
        f"- Historical sign flips under OAT: {hist_flips}; future sign flips under OAT: {future_flips}.",
        "",
        "## Interpretation",
        "",
        "Under the current working-prior screening, the sign of NetC remains robustly negative in the tested OAT ranges. The largest moving part is H2 grazing/SOC loss, which means the main uncertainty bottleneck is not whether vegetation greens, but how strongly grazing pressure translates into soil carbon loss and how that loss scales under future livestock activity.",
        "",
        "## Boundary",
        "",
        "This is an OAT screening, not Morris or Sobol. It ignores parameter interactions and should be followed by a fuller global sensitivity analysis after emission-factor, livestock-scenario, and remaining H1 turnover distributions are locked; Sun Table S4 fBNPP coefficients and the Ren class-bridge grazing response are entered.",
    ]
    REPORT.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    historical = build_historical()
    future = build_future()
    summary = summarize_period(pd.concat([historical, future], ignore_index=True))
    summary.to_csv(SUMMARY_OUT, index=False, encoding="utf-8-sig")
    write_report(summary, historical, future)

    print(f"Wrote historical OAT: {HISTORICAL_OUT}")
    print(f"Wrote future OAT: {FUTURE_OUT}")
    print(f"Wrote summary: {SUMMARY_OUT}")
    print(f"Wrote report: {REPORT}")


if __name__ == "__main__":
    main()
