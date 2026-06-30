from __future__ import annotations

from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
CHECK_DIR = ROOT / "outputs" / "checks"

FUTURE_H1 = CHECK_DIR / "phase8_future_npp_fbnpp_delta_cgrass_proxy_summary.csv"
FUTURE_ACTIVITY = CHECK_DIR / "phase8_future_livestock_activity_envelope_2030_2100_snapshots.csv"
FUTURE_EMISSIONS = CHECK_DIR / "phase8_future_livestock_emissions_envelope_total_2030_2100_snapshots.csv"
H2_HISTORICAL = CHECK_DIR / "phase5_historical_grazing_intensity_and_loss_summary_2001_2024.csv"

C_TO_CO2 = 44.0 / 12.0


def main() -> None:
    h1 = pd.read_csv(FUTURE_H1)
    h2 = pd.read_csv(H2_HISTORICAL)
    activity = pd.read_csv(FUTURE_ACTIVITY)
    emissions = pd.read_csv(FUTURE_EMISSIONS)

    h2_2020 = h2[h2["year"] == 2020].iloc[0]
    baseline_intensity = float(h2_2020["mean_intensity_su_km2"])

    rows = []
    for _, a in activity.iterrows():
        ssp = str(a["target_ssp"])
        year = int(a["year"])
        h1_match = h1[(h1["target_ssp"] == ssp) & (h1["year"] == year)]
        if h1_match.empty:
            continue
        h1_row = h1_match.iloc[0]
        positive_h1_MtCO2e = float(h1_row["positive_delta_cgrass_total_MtC"]) * C_TO_CO2
        total_h1_MtCO2e = float(h1_row["delta_cgrass_total_MtC"]) * C_TO_CO2

        for quantile in ["p05", "p50", "p95", "mean"]:
            future_intensity = float(a[f"future_grazing_intensity_su_per_grass_km2_{quantile}"])
            intensity_scaler = future_intensity / baseline_intensity
            topsoil_loss_MtCO2e = float(h2_2020["topsoil_0_30cm_total_loss_MtC"]) * intensity_scaler * C_TO_CO2
            one_meter_loss_MtCO2e = float(h2_2020["one_meter_0_100cm_total_loss_MtC"]) * intensity_scaler * C_TO_CO2

            e = emissions[
                (emissions["target_ssp"] == ssp)
                & (emissions["year"] == year)
                & (emissions["quantile"] == quantile)
            ]
            if e.empty:
                continue
            livestock_MtCO2e = float(e.iloc[0]["future_emission_tCO2e_yr"]) / 1e6
            for depth, loss in [
                ("topsoil_0_30cm", topsoil_loss_MtCO2e),
                ("one_meter_0_100cm", one_meter_loss_MtCO2e),
            ]:
                net_positive = loss + livestock_MtCO2e - positive_h1_MtCO2e
                net_total = loss + livestock_MtCO2e - total_h1_MtCO2e
                rows.append(
                    {
                        "target_ssp": ssp,
                        "year": year,
                        "quantile": quantile,
                        "soil_depth": depth,
                        "h1_source": "phase8_future_npp_fbnpp_delta_cgrass_proxy",
                        "h1_positive_sink_MtCO2e": positive_h1_MtCO2e,
                        "h1_total_sink_MtCO2e": total_h1_MtCO2e,
                        "cgrazing_loss_MtCO2e": loss,
                        "clivestock_emissions_MtCO2e": livestock_MtCO2e,
                        "netc_MtCO2e_using_positive_h1": net_positive,
                        "netc_MtCO2e_using_total_h1": net_total,
                        "loss_plus_emissions_to_positive_h1_ratio": (loss + livestock_MtCO2e)
                        / positive_h1_MtCO2e
                        if positive_h1_MtCO2e
                        else None,
                        "net_status_positive_h1": "carbon_deficit" if net_positive > 0 else "carbon_surplus",
                        "projection_status": "future_h1_proxy_not_final_bias_corrected",
                    }
                )

    out = pd.DataFrame(rows).sort_values(["target_ssp", "year", "quantile", "soil_depth"])
    out_path = CHECK_DIR / "phase8_future_netc_with_future_h1_proxy_2030_2100_snapshots.csv"
    out.to_csv(out_path, index=False, encoding="utf-8-sig")

    p50 = out[(out["quantile"] == "p50") & (out["soil_depth"] == "topsoil_0_30cm")]
    summary = (
        out.groupby(["target_ssp", "soil_depth", "quantile"], as_index=False)
        .agg(
            first_carbon_deficit_year=(
                "year",
                lambda s: int(s.min()),
            ),
            deficit_year_count=("net_status_positive_h1", lambda s: int((s == "carbon_deficit").sum())),
            median_loss_emission_to_h1_ratio=("loss_plus_emissions_to_positive_h1_ratio", "median"),
            final_year_netc_MtCO2e=("netc_MtCO2e_using_positive_h1", "last"),
        )
        .sort_values(["target_ssp", "soil_depth", "quantile"])
    )
    summary_path = CHECK_DIR / "phase8_future_netc_with_future_h1_proxy_summary.csv"
    summary.to_csv(summary_path, index=False, encoding="utf-8-sig")

    lines = [
        "# Phase 8.5 future NetC with future H1 proxy",
        "",
        "## Status",
        "",
        "This upgrades the earlier NetC screening by replacing the 2024 H1 anchor with the Phase 8.2 future NPP/fBNPP/Delta Cgrass proxy. It is still not final because CMIP6 historical bias correction and Monte Carlo propagation are incomplete.",
        "",
        "## P50 topsoil result",
        "",
    ]
    for _, r in p50.iterrows():
        lines.append(
            f"- {r['target_ssp']} {int(r['year'])}: NetC {r['netc_MtCO2e_using_positive_h1']:.1f} MtCO2e, ratio {r['loss_plus_emissions_to_positive_h1_ratio']:.2f}, status {r['net_status_positive_h1']}."
        )
    lines.extend(
        [
            "",
            "## Guardrail",
            "",
            "Positive NetC means grazing SOC loss plus livestock emissions exceed the future grass carbon-gain proxy. Do not interpret this as final net climate impact until H5 uncertainty is propagated.",
        ]
    )
    report_path = CHECK_DIR / "phase8_future_netc_with_future_h1_proxy_report.md"
    report_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    print(out_path)
    print(summary_path)
    print(report_path)


if __name__ == "__main__":
    main()
