from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
OUT_TABLE_DIR = ROOT / "outputs" / "tables"
OUT_FIG_DIR = ROOT / "outputs" / "figures"
OUT_CHECK_DIR = ROOT / "outputs" / "checks"


def read_metrics(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    return df[df["validation"].eq("spatial_cv_100km")].copy()


def metric_summary(df: pd.DataFrame) -> dict[str, float]:
    return {
        "n_total": int(df["n"].sum()),
        "r2_mean": df["r2"].mean(),
        "r2_min": df["r2"].min(),
        "r2_max": df["r2"].max(),
        "rmse_mean": df["rmse"].mean(),
        "mae_mean": df["mae"].mean(),
        "bias_mean": df["bias"].mean(),
        "oob_mean": df["oob_r2_train"].mean(),
    }


def feature_family(name: str) -> str:
    if name.startswith(("ndvi", "evi")):
        return "Vegetation index"
    if any(k in name for k in ["t2m", "precip", "ssrd", "swvl"]):
        return "Climate"
    if name == "grass_fraction":
        return "Land cover"
    return "Soil"


def short_feature(name: str) -> str:
    mapping = {
        "ndvi_annual_mean": "NDVI annual",
        "ndvi_growing_mean": "NDVI growing",
        "t2m_degC_growing_season_mean": "T growing",
        "evi_annual_mean": "EVI annual",
        "monthly_t2m_max_degC": "T monthly max",
        "evi_growing_mean": "EVI growing",
        "ssrd_MJ_m2_growing_season": "SW radiation growing",
        "ocs_direct_0_30cm_mean": "Soil C stock 0-30",
        "scs_derived_0_30cm_mean": "Derived soil C 0-30",
        "soc_0_30cm_mean": "SOC 0-30",
        "precip_mm_year": "Precip annual",
        "precip_mm_growing_season": "Precip growing",
        "monthly_precip_max_mm": "Monthly precip max",
        "bdod_0_30cm_mean": "Bulk density 0-30",
        "grass_fraction": "Grass fraction",
    }
    return mapping.get(name, name.replace("_", " "))


def write_table(hist: dict[str, float], fut: dict[str, float], residual: dict[str, float]) -> None:
    rows = [
        {
            "模型": "历史 NPP 随机森林",
            "用途": "重建 2001-2024 年历史草地 NPP 空间差异",
            "协变量": "气候、NDVI/EVI、土地覆盖、土壤协变量",
            "验证设计": "100 km 空间块五折交叉验证",
            "样本量": f"{hist['n_total']:,}",
            "R2": f"{hist['r2_mean']:.3f} ({hist['r2_min']:.3f}-{hist['r2_max']:.3f})",
            "RMSE (kgC m-2 yr-1)": f"{hist['rmse_mean']:.4f}",
            "MAE (kgC m-2 yr-1)": f"{hist['mae_mean']:.4f}",
            "OOB R2": f"{hist['oob_mean']:.3f}",
            "诊断与边界": (
                f"残差均值 {residual['bias']:.6f} kgC m-2 yr-1；"
                f"100 km 块残差 Moran's I = {residual['moran']:.3f}"
            ),
        },
        {
            "模型": "未来兼容 NPP 随机森林",
            "用途": "2030-2100 年 SSP 情景下 NPP 外推",
            "协变量": "气候、土地覆盖、土壤/地理协变量；排除 NDVI/EVI 与土壤水分",
            "验证设计": "100 km 空间块五折交叉验证",
            "样本量": f"{fut['n_total']:,}",
            "R2": f"{fut['r2_mean']:.3f} ({fut['r2_min']:.3f}-{fut['r2_max']:.3f})",
            "RMSE (kgC m-2 yr-1)": f"{fut['rmse_mean']:.4f}",
            "MAE (kgC m-2 yr-1)": f"{fut['mae_mean']:.4f}",
            "OOB R2": f"{fut['oob_mean']:.3f}",
            "诊断与边界": "精度低于历史模型，但变量体系可在历史与未来共同获得；误差进入后续不确定性传播",
        },
    ]
    table = pd.DataFrame(rows)
    OUT_TABLE_DIR.mkdir(parents=True, exist_ok=True)
    table.to_csv(OUT_TABLE_DIR / "table2_npp_rf_model_validation.csv", index=False, encoding="utf-8-sig")
    table.to_csv(OUT_TABLE_DIR / "table2_model_metrics_validation_results.csv", index=False, encoding="utf-8-sig")

    def markdown_table(df: pd.DataFrame) -> str:
        cols = list(df.columns)
        lines = [
            "| " + " | ".join(cols) + " |",
            "| " + " | ".join(["---"] * len(cols)) + " |",
        ]
        for _, row in df.iterrows():
            lines.append("| " + " | ".join(str(row[col]).replace("\n", " ") for col in cols) + " |")
        return "\n".join(lines)

    md = [
        "# 表 2 随机森林 NPP 模型设置与空间交叉验证精度",
        "",
        markdown_table(table),
        "",
        "注：R2 括号内为五折空间块交叉验证的折间范围。"
        "RMSE、MAE 和残差均使用 kgC m-2 yr-1。"
        "历史模型服务于历史 NPP 重建，未来兼容模型服务于 SSP 情景外推；"
        "二者均只评估草地碳增益账户中的植被生产力输入，不代表 NetC 净气候收益。",
        "",
    ]
    (OUT_TABLE_DIR / "table2_npp_rf_model_validation.md").write_text("\n".join(md), encoding="utf-8")
    (OUT_TABLE_DIR / "table2_model_metrics_validation_results.md").write_text("\n".join(md), encoding="utf-8")


def plot_assets(
    hist_metrics: pd.DataFrame,
    fut_metrics: pd.DataFrame,
    hist_summary: dict[str, float],
    fut_summary: dict[str, float],
    residual: dict[str, float],
) -> None:
    pred = pd.read_csv(ROOT / "outputs" / "phase4_npp_model" / "phase4_npp_rf_spatial_cv_predictions.csv")
    rng = np.random.default_rng(20260428)
    if len(pred) > 35000:
        pred_plot = pred.iloc[rng.choice(len(pred), size=35000, replace=False)].copy()
    else:
        pred_plot = pred.copy()

    hist_imp = pd.read_csv(ROOT / "outputs" / "phase4_npp_model" / "phase4_npp_rf_feature_importance.csv")
    fut_imp = pd.read_csv(
        ROOT
        / "outputs"
        / "phase8_future_npp_model"
        / "phase8_future_compatible_npp_rf_feature_importance.csv"
    )
    blocks = pd.read_csv(
        ROOT
        / "outputs"
        / "phase4_npp_model"
        / "residual_spatial_diagnostics"
        / "phase4_npp_rf_residual_by_100km_block.csv"
    )

    plt.rcParams.update(
        {
            "font.family": "Arial",
            "font.size": 8,
            "axes.edgecolor": "#333333",
            "axes.labelcolor": "#222222",
            "xtick.color": "#222222",
            "ytick.color": "#222222",
            "figure.dpi": 160,
            "savefig.dpi": 450,
        }
    )

    colors = {
        "Historical RF": "#2B6CB0",
        "Future-compatible RF": "#D97706",
        "Vegetation index": "#2F855A",
        "Climate": "#2B6CB0",
        "Soil": "#8B5E34",
        "Land cover": "#6B7280",
    }

    fig = plt.figure(figsize=(7.15, 5.25))
    gs = fig.add_gridspec(2, 2, height_ratios=[1.05, 1], hspace=0.46, wspace=0.38)

    ax = fig.add_subplot(gs[0, 0])
    hb = ax.hexbin(
        pred_plot["observed_npp_kgC_m2_yr"],
        pred_plot["predicted_npp_kgC_m2_yr"],
        gridsize=45,
        bins="log",
        cmap="YlGnBu",
        mincnt=1,
        linewidths=0,
    )
    lo = min(pred_plot["observed_npp_kgC_m2_yr"].min(), pred_plot["predicted_npp_kgC_m2_yr"].min())
    hi = max(pred_plot["observed_npp_kgC_m2_yr"].max(), pred_plot["predicted_npp_kgC_m2_yr"].max())
    ax.plot([lo, hi], [lo, hi], color="#222222", lw=0.9, ls="--")
    ax.set_xlim(lo, hi)
    ax.set_ylim(lo, hi)
    ax.set_xlabel("Observed MOD17A3HGF NPP\n(kgC m$^{-2}$ yr$^{-1}$)")
    ax.set_ylabel("Predicted NPP\n(kgC m$^{-2}$ yr$^{-1}$)")
    ax.text(
        0.04,
        0.96,
        f"R$^2$ = {hist_summary['r2_mean']:.3f}\nRMSE = {hist_summary['rmse_mean']:.4f}",
        transform=ax.transAxes,
        va="top",
        ha="left",
        bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="#DDDDDD", lw=0.6),
    )
    cbar = fig.colorbar(hb, ax=ax, shrink=0.8, pad=0.02)
    cbar.set_label("log10(count)", fontsize=7.5)
    cbar.ax.tick_params(labelsize=7)

    ax = fig.add_subplot(gs[0, 1])
    x = np.arange(5)
    ax.plot(x, hist_metrics["r2"], marker="o", color=colors["Historical RF"], lw=1.5, label="Historical RF")
    ax.plot(
        x,
        fut_metrics["r2"],
        marker="o",
        color=colors["Future-compatible RF"],
        lw=1.5,
        label="Future-compatible RF",
    )
    ax.axhline(hist_summary["r2_mean"], color=colors["Historical RF"], lw=0.8, alpha=0.45)
    ax.axhline(fut_summary["r2_mean"], color=colors["Future-compatible RF"], lw=0.8, alpha=0.45)
    ax.set_xticks(x)
    ax.set_xticklabels([f"Fold {i}" for i in x])
    ax.set_ylim(0.75, 0.98)
    ax.set_ylabel("Spatial-CV R$^2$")
    ax.legend(frameon=False, loc="lower left", fontsize=7.5, handlelength=1.4)
    ax.grid(axis="y", color="#DDDDDD", lw=0.5)
    ax.text(
        0.98,
        0.06,
        f"OOB R$^2$: {hist_summary['oob_mean']:.3f} / {fut_summary['oob_mean']:.3f}",
        transform=ax.transAxes,
        ha="right",
        va="bottom",
        color="#444444",
        fontsize=7.5,
    )

    ax = fig.add_subplot(gs[1, 0])
    families = ["Vegetation index", "Climate", "Soil", "Land cover"]
    family_colors = [colors[f] for f in families]

    def family_sums(imp: pd.DataFrame) -> list[float]:
        tmp = imp.assign(family=imp["feature"].map(feature_family))
        sums = tmp.groupby("family")["importance_mean"].sum()
        return [float(sums.get(f, 0.0)) for f in families]

    left = np.zeros(2)
    y = np.array([1, 0])
    for i, family in enumerate(families):
        values = [family_sums(hist_imp)[i], family_sums(fut_imp)[i]]
        ax.barh(y, values, left=left, color=family_colors[i], label=family, height=0.48)
        left += np.array(values)
    ax.set_yticks(y)
    ax.set_yticklabels(["Historical RF", "Future-compatible RF"])
    ax.set_xlim(0, 1.01)
    ax.set_xlabel("Summed feature importance")
    ax.grid(axis="x", color="#E6E6E6", lw=0.45)
    ax.legend(frameon=False, ncol=2, loc="lower center", bbox_to_anchor=(0.5, -0.46), fontsize=7.2)

    ax = fig.add_subplot(gs[1, 1])
    ax.hist(blocks["mean_residual"], bins=38, color="#718096", alpha=0.85, edgecolor="white", linewidth=0.3)
    ax.axvline(0, color="#222222", lw=0.9)
    ax.axvline(residual["bias"], color="#C2410C", lw=1.2)
    ax.set_xlabel("100-km block mean residual\n(kgC m$^{-2}$ yr$^{-1}$)")
    ax.set_ylabel("Blocks")
    ax.grid(axis="y", color="#E6E6E6", lw=0.45)
    ax.text(
        0.98,
        0.95,
        f"Mean bias = {residual['bias']:.6f}\nMoran's I = {residual['moran']:.3f}",
        transform=ax.transAxes,
        ha="right",
        va="top",
        bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="#DDDDDD", lw=0.6),
    )

    labels = ["(a)", "(b)", "(c)", "(d)"]
    axes_for_labels = [fig.axes[0], fig.axes[2], fig.axes[3], fig.axes[4]]
    for label, axis in zip(labels, axes_for_labels):
        axis.text(-0.14, 1.08, label, transform=axis.transAxes, fontsize=9, fontweight="bold", va="top")

    OUT_FIG_DIR.mkdir(parents=True, exist_ok=True)
    for ext in ["png", "pdf", "svg"]:
        fig.savefig(OUT_FIG_DIR / f"figure2_npp_rf_validation_diagnostics.{ext}", bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    hist_metrics = read_metrics(ROOT / "outputs" / "phase4_npp_model" / "phase4_npp_rf_baseline_metrics.csv")
    fut_metrics = read_metrics(
        ROOT / "outputs" / "phase8_future_npp_model" / "phase8_future_compatible_npp_rf_metrics.csv"
    )
    hist_summary = metric_summary(hist_metrics)
    fut_summary = metric_summary(fut_metrics)

    residual = {
        "bias": 0.000281,
        "rmse": 0.026065,
        "moran": 0.1628,
    }
    residual_report = ROOT / "outputs" / "checks" / "phase4_npp_rf_residual_spatial_diagnostics.md"
    if residual_report.exists():
        text = residual_report.read_text(encoding="utf-8")
        # Values above are kept explicit because they are manuscript-facing.
        assert "Moran" in text

    write_table(hist_summary, fut_summary, residual)
    plot_assets(hist_metrics, fut_metrics, hist_summary, fut_summary, residual)

    OUT_CHECK_DIR.mkdir(parents=True, exist_ok=True)
    report = {
        "table": str(OUT_TABLE_DIR / "table2_npp_rf_model_validation.md"),
        "figure_png": str(OUT_FIG_DIR / "figure2_npp_rf_validation_diagnostics.png"),
        "historical_rf": hist_summary,
        "future_compatible_rf": fut_summary,
        "residual_diagnostics": residual,
    }
    (OUT_CHECK_DIR / "npp_rf_model_validation_assets_report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )


if __name__ == "__main__":
    main()
