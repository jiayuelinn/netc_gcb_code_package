from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
H1_DELTA = ROOT / "outputs" / "phase4_grass_carbon" / "phase4_delta_cgrass_proxy_decomposition_year_summary.csv"
H2_LOSS = ROOT / "outputs" / "checks" / "phase5_historical_grazing_intensity_and_loss_summary_2001_2024.csv"
OUT_DIR = ROOT / "outputs" / "checks"


def ratio(loss_mtc: pd.Series, gain_tc: pd.Series) -> pd.Series:
    gain_mtc = gain_tc / 1e6
    return np.where(gain_mtc > 0, loss_mtc / gain_mtc, np.nan)


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    h1 = pd.read_csv(H1_DELTA)[["year", "delta_cgrass_dynamic_proxy_total_tC"]].copy()
    h2 = pd.read_csv(H2_LOSS)[
        [
            "year",
            "topsoil_0_30cm_total_loss_MtC",
            "one_meter_0_100cm_total_loss_MtC",
            "mean_intensity_su_km2",
            "p95_intensity_su_km2",
        ]
    ].copy()
    out = h1.merge(h2, on="year", how="inner", validate="one_to_one")
    out["positive_h1_gain_MtC"] = np.where(out["delta_cgrass_dynamic_proxy_total_tC"] > 0, out["delta_cgrass_dynamic_proxy_total_tC"] / 1e6, 0.0)
    out["topsoil_loss_to_positive_h1_gain_ratio"] = ratio(
        out["topsoil_0_30cm_total_loss_MtC"], out["delta_cgrass_dynamic_proxy_total_tC"]
    )
    out["one_meter_loss_to_positive_h1_gain_ratio"] = ratio(
        out["one_meter_0_100cm_total_loss_MtC"], out["delta_cgrass_dynamic_proxy_total_tC"]
    )
    out["topsoil_loss_exceeds_positive_h1_gain"] = out["topsoil_loss_to_positive_h1_gain_ratio"] > 1.0
    out["one_meter_loss_exceeds_positive_h1_gain"] = out["one_meter_loss_to_positive_h1_gain_ratio"] > 1.0
    out.to_csv(OUT_DIR / "phase5_h2_offset_pilot_annual_total.csv", index=False, encoding="utf-8-sig")

    valid = out[out["positive_h1_gain_MtC"] > 0].copy()
    final = out.loc[out["year"].idxmax()]
    summary = pd.DataFrame(
        [
            {
                "years": f"{int(out['year'].min())}-{int(out['year'].max())}",
                "positive_h1_years": int((out["positive_h1_gain_MtC"] > 0).sum()),
                "topsoil_exceed_years": int(out["topsoil_loss_exceeds_positive_h1_gain"].sum()),
                "one_meter_exceed_years": int(out["one_meter_loss_exceeds_positive_h1_gain"].sum()),
                "median_topsoil_ratio_positive_years": float(valid["topsoil_loss_to_positive_h1_gain_ratio"].median()),
                "median_one_meter_ratio_positive_years": float(valid["one_meter_loss_to_positive_h1_gain_ratio"].median()),
                "final_year": int(final["year"]),
                "final_h1_gain_MtC": float(final["positive_h1_gain_MtC"]),
                "final_topsoil_loss_MtC": float(final["topsoil_0_30cm_total_loss_MtC"]),
                "final_one_meter_loss_MtC": float(final["one_meter_0_100cm_total_loss_MtC"]),
                "final_topsoil_ratio": float(final["topsoil_loss_to_positive_h1_gain_ratio"]),
                "final_one_meter_ratio": float(final["one_meter_loss_to_positive_h1_gain_ratio"]),
            }
        ]
    )
    summary.to_csv(OUT_DIR / "phase5_h2_offset_pilot_summary.csv", index=False, encoding="utf-8-sig")

    lines = [
        "# Phase 5.4 H2 offset pilot",
        "",
        "This compares annual aggregate H2 empirical grazing SOC loss against the H1 Delta Cgrass proxy. It is a total-level pilot, not a spatial H2 result.",
        "",
        "## Final-Year Pilot",
        "",
        f"- Final year: {int(final['year'])}",
        f"- H1 positive Delta Cgrass proxy: {final['positive_h1_gain_MtC']:.2f} MtC",
        f"- H2 topsoil loss pilot: {final['topsoil_0_30cm_total_loss_MtC']:.2f} MtC",
        f"- H2 0-100 cm loss pilot: {final['one_meter_0_100cm_total_loss_MtC']:.2f} MtC",
        f"- Topsoil loss / H1 gain: {final['topsoil_loss_to_positive_h1_gain_ratio']:.2f}",
        f"- 0-100 cm loss / H1 gain: {final['one_meter_loss_to_positive_h1_gain_ratio']:.2f}",
        "",
        "## Period Summary",
        "",
        f"- Years with positive H1 gain: {int(summary.iloc[0]['positive_h1_years'])}",
        f"- Topsoil loss exceeds positive H1 gain in {int(summary.iloc[0]['topsoil_exceed_years'])} years",
        f"- 0-100 cm loss exceeds positive H1 gain in {int(summary.iloc[0]['one_meter_exceed_years'])} years",
        "",
        "## Outputs",
        "",
        "- `outputs/checks/phase5_h2_offset_pilot_annual_total.csv`",
        "- `outputs/checks/phase5_h2_offset_pilot_summary.csv`",
        "",
        "## Guardrail",
        "",
        "This pilot uses aggregate H1 proxy totals and empirical-class H2 losses. It cannot identify spatial pixels where loss exceeds gain until a full-raster Delta Cgrass product exists, and it does not include livestock CH4/N2O emissions.",
    ]
    (OUT_DIR / "phase5_h2_offset_pilot_report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(OUT_DIR / "phase5_h2_offset_pilot_report.md")


if __name__ == "__main__":
    main()
