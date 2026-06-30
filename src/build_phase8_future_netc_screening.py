from __future__ import annotations

from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
CHECK_DIR = ROOT / "outputs" / "checks"

FUTURE_ACTIVITY = CHECK_DIR / "phase8_future_livestock_activity_envelope_2030_2100_snapshots.csv"
FUTURE_EMISSIONS = CHECK_DIR / "phase8_future_livestock_emissions_envelope_total_2030_2100_snapshots.csv"
H1_FULL_RASTER = CHECK_DIR / "phase4_full_raster_delta_cgrass_proxy_summary.csv"
H2_HISTORICAL = CHECK_DIR / "phase5_historical_grazing_intensity_and_loss_summary_2001_2024.csv"
CONFIG_ASSUMPTIONS = ROOT / "config_future_livestock_activity.yml"

C_TO_CO2 = 44.0 / 12.0


def main() -> None:
    h1 = pd.read_csv(H1_FULL_RASTER)
    h1_dyn = h1[h1["scenario"] == "dynamic_fbnpp_working_prior"].copy()
    h1_2024 = h1_dyn[h1_dyn["year"] == 2024].iloc[0]
    h1_anchor_total_MtC = float(h1_2024["delta_total_MtC"])
    h1_anchor_positive_MtC = float(h1_2024["positive_delta_total_MtC"])
    h1_anchor_area_km2 = float(h1_2024["valid_area_km2"])

    h2 = pd.read_csv(H2_HISTORICAL)
    h2_2020 = h2[h2["year"] == 2020].iloc[0]
    h2_2024 = h2[h2["year"] == 2024].iloc[0]
    baseline_intensity_2020 = float(h2_2020["mean_intensity_su_km2"])
    latest_intensity_2024 = float(h2_2024["mean_intensity_su_km2"])

    activity = pd.read_csv(FUTURE_ACTIVITY)
    emissions = pd.read_csv(FUTURE_EMISSIONS)

    rows = []
    for _, row in activity.iterrows():
        target_ssp = str(row["target_ssp"])
        year = int(row["year"])
        grass_area = float(row["grassland_area_km2"])
        grass_area_scaler = grass_area / h1_anchor_area_km2

        # Future climate-driven NPP is not available yet. This keeps the H1
        # sink as a 2024 dynamic-fBNPP spatial proxy and only applies the
        # downloaded future LULC grassland-area scaling.
        h1_total_MtC = h1_anchor_total_MtC * grass_area_scaler
        h1_positive_MtC = h1_anchor_positive_MtC * grass_area_scaler
        h1_total_MtCO2e = h1_total_MtC * C_TO_CO2
        h1_positive_MtCO2e = h1_positive_MtC * C_TO_CO2

        for quantile in ["p05", "p50", "p95", "mean"]:
            future_intensity = float(row[f"future_grazing_intensity_su_per_grass_km2_{quantile}"])
            intensity_scaler = future_intensity / baseline_intensity_2020
            future_loss_topsoil_MtC = float(h2_2020["topsoil_0_30cm_total_loss_MtC"]) * intensity_scaler
            future_loss_one_meter_MtC = float(h2_2020["one_meter_0_100cm_total_loss_MtC"]) * intensity_scaler
            future_loss_topsoil_MtCO2e = future_loss_topsoil_MtC * C_TO_CO2
            future_loss_one_meter_MtCO2e = future_loss_one_meter_MtC * C_TO_CO2

            emission_match = emissions[
                (emissions["target_ssp"] == target_ssp)
                & (emissions["year"] == year)
                & (emissions["quantile"] == quantile)
            ]
            if emission_match.empty:
                continue
            livestock_emissions_MtCO2e = float(emission_match.iloc[0]["future_emission_tCO2e_yr"]) / 1e6

            for depth, loss_MtCO2e in [
                ("topsoil_0_30cm", future_loss_topsoil_MtCO2e),
                ("one_meter_0_100cm", future_loss_one_meter_MtCO2e),
            ]:
                netc_total_sink_anchor = loss_MtCO2e + livestock_emissions_MtCO2e - h1_total_MtCO2e
                netc_positive_sink_anchor = loss_MtCO2e + livestock_emissions_MtCO2e - h1_positive_MtCO2e
                rows.append(
                    {
                        "target_ssp": target_ssp,
                        "year": year,
                        "quantile": quantile,
                        "soil_depth": depth,
                        "h1_sink_anchor": "2024_dynamic_fbnpp_delta_cgrass_scaled_by_future_grass_area",
                        "h1_total_sink_MtCO2e": h1_total_MtCO2e,
                        "h1_positive_sink_MtCO2e": h1_positive_MtCO2e,
                        "future_grass_area_km2": grass_area,
                        "grass_area_scaler_vs_2024_h1_area": grass_area_scaler,
                        "future_grazing_intensity_su_km2": future_intensity,
                        "intensity_scaler_vs_2020": intensity_scaler,
                        "cgrazing_loss_MtCO2e": loss_MtCO2e,
                        "clivestock_emissions_MtCO2e": livestock_emissions_MtCO2e,
                        "netc_MtCO2e_using_total_h1": netc_total_sink_anchor,
                        "netc_MtCO2e_using_positive_h1": netc_positive_sink_anchor,
                        "loss_plus_emissions_to_positive_h1_ratio": (
                            (loss_MtCO2e + livestock_emissions_MtCO2e) / h1_positive_MtCO2e
                            if h1_positive_MtCO2e
                            else None
                        ),
                        "net_status_total_h1": "carbon_deficit" if netc_total_sink_anchor > 0 else "carbon_surplus",
                        "net_status_positive_h1": "carbon_deficit" if netc_positive_sink_anchor > 0 else "carbon_surplus",
                        "screening_status": "proxy_not_final_future_climate_npp",
                    }
                )

    out = pd.DataFrame(rows)
    out_path = CHECK_DIR / "phase8_future_netc_screening_2030_2100_snapshots.csv"
    out = out.sort_values(["target_ssp", "soil_depth", "quantile", "year"]).reset_index(drop=True)
    out.to_csv(out_path, index=False, encoding="utf-8-sig")

    p50 = out[(out["quantile"] == "p50") & (out["soil_depth"] == "topsoil_0_30cm")].copy()

    def first_deficit_year(group: pd.DataFrame) -> int | None:
        deficit_years = group.loc[group["net_status_positive_h1"] == "carbon_deficit", "year"]
        if deficit_years.empty:
            return None
        return int(deficit_years.min())

    summary = (
        out.groupby(["target_ssp", "soil_depth", "quantile"], as_index=False, group_keys=False)
        .apply(
            lambda g: pd.Series(
                {
                    "first_carbon_deficit_year": first_deficit_year(g),
                    "deficit_years_positive_h1": int((g["net_status_positive_h1"] == "carbon_deficit").sum()),
                    "median_loss_emission_to_h1_ratio": float(
                        g["loss_plus_emissions_to_positive_h1_ratio"].median()
                    ),
                    "final_year_netc_positive_h1_MtCO2e": float(
                        g.loc[g["year"].idxmax(), "netc_MtCO2e_using_positive_h1"]
                    ),
                }
            )
        )
    )
    summary_path = CHECK_DIR / "phase8_future_netc_screening_summary.csv"
    summary.to_csv(summary_path, index=False, encoding="utf-8-sig")

    lines = [
        "# Phase 8.5 future NetC screening",
        "",
        "## Status",
        "",
        "This is a screening/proxy result, not the final H4 projection. Future climate-driven NPP and calibrated future fBNPP are still missing, so the H1 sink uses the 2024 full-raster dynamic-fBNPP Delta Cgrass proxy scaled by future grassland area.",
        "",
        "## NetC convention",
        "",
        "`NetC_CO2e = Cgrazing_loss_CO2e + Clivestock_CO2e - Cgrass_gain_CO2e`; positive values mean livestock-side losses/emissions exceed the grassland carbon-gain proxy.",
        "",
        "## P50 topsoil screening",
        "",
    ]
    for _, r in p50.iterrows():
        lines.append(
            f"- {r['target_ssp']} {int(r['year'])}: NetC {r['netc_MtCO2e_using_positive_h1']:.1f} MtCO2e, ratio {(r['loss_plus_emissions_to_positive_h1_ratio']):.2f}, status {r['net_status_positive_h1']}."
        )
    lines.extend(
        [
            "",
            "## Guardrail",
            "",
            "The result answers whether the current H1 proxy is easily overwhelmed by future grazing loss and livestock emissions under SSP activity assumptions. It does not yet identify final climate-driven future sink magnitude or pixel-level transition year.",
        ]
    )
    report_path = CHECK_DIR / "phase8_future_netc_screening_report.md"
    report_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    print(out_path)
    print(summary_path)
    print(report_path)
    print(f"latest_historical_intensity_2024={latest_intensity_2024}")
    print(f"assumption_config={CONFIG_ASSUMPTIONS}")


if __name__ == "__main__":
    main()
