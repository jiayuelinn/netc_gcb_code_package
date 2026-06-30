from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import yaml


ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data_raw" / "literature" / "ren2024" / "effect_size.csv"
OUT_DIR = ROOT / "outputs" / "checks"
CONFIG = ROOT / "config_grazing_response.yml"


def weighted_mean(values: pd.Series, variances: pd.Series) -> float:
    valid = values.notna() & variances.notna() & (variances > 0)
    if valid.sum() == 0:
        return float(values.mean())
    w = 1.0 / variances[valid].astype(float)
    return float(np.sum(values[valid].astype(float) * w) / np.sum(w))


def summarize_group(group: pd.DataFrame) -> pd.Series:
    yi = group["cs.yi"].astype(float)
    vi = group["cs.vi"].astype(float)
    mean_lrr = weighted_mean(yi, vi)
    pct = 100.0 * (np.exp(mean_lrr) - 1.0)
    return pd.Series(
        {
            "n": int(len(group)),
            "weighted_mean_lrr": mean_lrr,
            "unweighted_median_lrr": float(yi.median()),
            "lrr_p05": float(yi.quantile(0.05)),
            "lrr_p95": float(yi.quantile(0.95)),
            "weighted_mean_percent_change": pct,
            "percent_change_p05": float(100.0 * (np.exp(yi.quantile(0.05)) - 1.0)),
            "percent_change_p95": float(100.0 * (np.exp(yi.quantile(0.95)) - 1.0)),
            "mean_depth_cm": float(group["mean"].astype(float).mean()),
            "max_low_cm": float(group["low"].astype(float).max()),
        }
    )


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(RAW, encoding="gbk")
    cols = ["Intensity", "cs.yi", "cs.vi", "up", "low", "mean", "MAT...", "MAP.mm.", "soc.con", "bd.con", "clay.con"]
    data = df[cols].copy()
    data = data[data["Intensity"].isin(["light", "moderate", "heavy"])]
    data = data[pd.to_numeric(data["cs.yi"], errors="coerce").notna()].copy()
    data["cs.yi"] = pd.to_numeric(data["cs.yi"], errors="coerce")
    data["cs.vi"] = pd.to_numeric(data["cs.vi"], errors="coerce")
    data["low"] = pd.to_numeric(data["low"], errors="coerce")
    data["up"] = pd.to_numeric(data["up"], errors="coerce")
    data["mean"] = pd.to_numeric(data["mean"], errors="coerce")
    data["depth_group"] = np.where(data["low"] <= 30, "topsoil_0_30cm", np.where(data["low"] <= 100, "one_meter_0_100cm", "deeper"))
    data = data[data["depth_group"].isin(["topsoil_0_30cm", "one_meter_0_100cm"])]

    summary = data.groupby(["depth_group", "Intensity"], sort=False).apply(summarize_group, include_groups=False).reset_index()
    summary = summary.rename(columns={"Intensity": "grazing_class"})
    summary.to_csv(OUT_DIR / "phase5_ren2024_effect_size_by_class_depth.csv", index=False, encoding="utf-8-sig")

    overall = data.groupby("Intensity", sort=False).apply(summarize_group, include_groups=False).reset_index()
    overall = overall.rename(columns={"Intensity": "grazing_class"})
    overall.to_csv(OUT_DIR / "phase5_ren2024_effect_size_by_class_overall.csv", index=False, encoding="utf-8-sig")

    with CONFIG.open("r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    cfg["primary_reference"]["extraction_status"] = (
        "effect-size table downloaded from Figshare v2; class/depth LRR summaries generated; exact published nonlinear coefficients still not digitized"
    )
    cfg["ren2024_effect_size_summary"] = {
        "raw_effect_size_csv": "data_raw/literature/ren2024/effect_size.csv",
        "readme": "data_raw/literature/ren2024/readme_effect_size.txt",
        "by_class_depth": "outputs/checks/phase5_ren2024_effect_size_by_class_depth.csv",
        "by_class_overall": "outputs/checks/phase5_ren2024_effect_size_by_class_overall.csv",
    }
    cfg["effect_size_driven_percent_change_initial"] = {}
    for _, row in summary.iterrows():
        depth = row["depth_group"]
        klass = row["grazing_class"]
        cfg["effect_size_driven_percent_change_initial"].setdefault(depth, {})
        cfg["effect_size_driven_percent_change_initial"][depth][klass] = {
            "n": int(row["n"]),
            "weighted_mean_lrr": float(row["weighted_mean_lrr"]),
            "weighted_mean_percent_change": float(row["weighted_mean_percent_change"]),
            "p05_percent_change": float(row["percent_change_p05"]),
            "p95_percent_change": float(row["percent_change_p95"]),
            "status": "derived from Ren et al. Figshare effect-size table; use as empirical class sensitivity, not final nonlinear emulator",
        }
    CONFIG.write_text(yaml.safe_dump(cfg, sort_keys=False, allow_unicode=False), encoding="utf-8")

    lines = [
        "# Phase 5.3 Ren 2024 effect-size summary",
        "",
        "The Figshare v2 effect-size table was downloaded and parsed with GBK encoding. Rows with `cs.yi` were grouped by grazing class and soil-depth group.",
        "",
        "## Outputs",
        "",
        "- `outputs/checks/phase5_ren2024_effect_size_by_class_depth.csv`",
        "- `outputs/checks/phase5_ren2024_effect_size_by_class_overall.csv`",
        "",
        "## Class And Depth Summary",
        "",
        "| depth group | class | n | weighted LRR | weighted % change | p05-p95 % change |",
        "|---|---|---:|---:|---:|---:|",
    ]
    for _, row in summary.iterrows():
        lines.append(
            f"| {row['depth_group']} | {row['grazing_class']} | {int(row['n'])} | {row['weighted_mean_lrr']:.4f} | {row['weighted_mean_percent_change']:.2f} | {row['percent_change_p05']:.2f} to {row['percent_change_p95']:.2f} |"
        )
    lines.extend(
        [
            "",
            "## Guardrail",
            "",
            "These are empirical class summaries from Ren et al.'s shared effect-size data. They improve the placeholder response slot, but they still do not replace a full nonlinear grazing-intensity emulator or local calibration from sheep-unit intensity to biomass-consumption GI.",
        ]
    )
    (OUT_DIR / "phase5_ren2024_effect_size_summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(OUT_DIR / "phase5_ren2024_effect_size_summary.md")


if __name__ == "__main__":
    main()
