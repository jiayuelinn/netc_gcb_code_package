import json
from pathlib import Path
import shutil
import tempfile

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import xarray as xr
from scipy import stats
from sklearn.ensemble import RandomForestRegressor

from plot_style_ncc import (
    BLUE,
    GRAY,
    GREEN,
    ORANGE,
    PURPLE,
    RED,
    TEXT_DARK,
    add_legend,
    add_panel_label,
    apply_ncc_style,
    ncc_figure_size,
    style_axis,
)


ROOT = Path(__file__).resolve().parents[1]
CLIMATE_NC = ROOT / "data_processed" / "climate" / "era5_land_annual_growing_season_climate_2001_2024_nw_bbox.nc"
VI_SUMMARY = ROOT / "outputs" / "checks" / "remote_sensing_grassland_overlay_summary.csv"
NPP_SUMMARY = ROOT / "outputs" / "phase4_grass_carbon" / "phase4_grass_carbon_allocation_year_summary.csv"
DCGRASS_SUMMARY = ROOT / "outputs" / "phase4_grass_carbon" / "phase4_delta_cgrass_proxy_year_summary.csv"
RF_PRED = ROOT / "outputs" / "phase4_npp_model" / "phase4_npp_rf_spatial_cv_predictions.csv"
RF_IMPORTANCE = ROOT / "outputs" / "phase4_npp_model" / "phase4_npp_rf_feature_importance.csv"
RF_CONFIG = ROOT / "outputs" / "phase4_npp_model" / "phase4_npp_rf_baseline_config.json"
RF_SAMPLE = ROOT / "data_processed" / "model_inputs" / "phase4_npp_model_sample_2001_2024_with_spatial_cv.csv"
RF_SHAP_LONG = ROOT / "outputs" / "phase4_npp_model" / "phase4_npp_rf_shap_beeswarm_sample.csv"
RF_SHAP_SUMMARY = ROOT / "outputs" / "phase4_npp_model" / "phase4_npp_rf_shap_summary.csv"

FIG_DIR = ROOT / "outputs" / "figures"
CHECK_DIR = ROOT / "outputs" / "checks"
FIG_PNG = FIG_DIR / "figure2_historical_h1_trends_draft.png"
FIG_SVG = FIG_DIR / "figure2_historical_h1_trends_draft.svg"
FIG_PDF = FIG_DIR / "figure2_historical_h1_trends_draft.pdf"
OUT_CSV = CHECK_DIR / "phase10_figure2_historical_h1_timeseries.csv"
REPORT = CHECK_DIR / "phase10_figure2_historical_h1_trends_report.md"
TARGET = "npp_kgC_m2_yr"
RANDOM_SEED = 20260428
SHAP_SAMPLE_SIZE = 2600
SHAP_TOP_N = 9


FEATURE_LABELS = {
    "ndvi_annual_mean": "NDVI annual",
    "ndvi_growing_mean": "NDVI growing season",
    "ndvi_growing_max": "NDVI growing max",
    "evi_annual_mean": "EVI annual",
    "evi_growing_mean": "EVI growing season",
    "evi_growing_max": "EVI growing max",
    "grass_fraction": "Grassland fraction",
    "soc_0_30cm_mean": "SOC 0-30 cm",
    "bdod_0_30cm_mean": "Bulk density 0-30 cm",
    "phh2o_0_30cm_mean": "Soil pH 0-30 cm",
    "sand_0_30cm_mean": "Sand 0-30 cm",
    "silt_0_30cm_mean": "Silt 0-30 cm",
    "clay_0_30cm_mean": "Clay 0-30 cm",
    "ocs_direct_0_30cm_mean": "OCS 0-30 cm",
    "scs_derived_0_30cm_mean": "SCS 0-30 cm",
    "scs_derived_0_100cm_mean": "SCS 0-100 cm",
    "precip_mm_year": "Annual precipitation",
    "precip_mm_growing_season": "Growing-season precipitation",
    "t2m_degC_year_mean": "Tmean annual",
    "t2m_degC_growing_season_mean": "Tmean growing season",
    "ssrd_MJ_m2_year": "Annual shortwave radiation",
    "ssrd_MJ_m2_growing_season": "Shortwave radiation",
    "swvl1_m3_m3_year_mean": "Annual soil moisture",
    "swvl1_m3_m3_growing_season_mean": "Growing-season soil moisture",
    "monthly_precip_max_mm": "Max monthly precipitation",
    "monthly_t2m_max_degC": "Tmax monthly",
    "monthly_t2m_min_degC": "Tmin monthly",
}


def open_dataset_with_ascii_fallback(path: Path) -> xr.Dataset:
    try:
        return xr.open_dataset(path, engine="netcdf4")
    except FileNotFoundError:
        tmp_dir = Path(tempfile.gettempdir()) / "energy_competition_ascii_nc"
        tmp_dir.mkdir(parents=True, exist_ok=True)
        tmp_path = tmp_dir / path.name
        if (not tmp_path.exists()) or tmp_path.stat().st_size != path.stat().st_size:
            shutil.copy2(path, tmp_path)
        return xr.open_dataset(str(tmp_path), engine="netcdf4")


def area_weighted_year_mean(ds: xr.Dataset, variable: str) -> pd.Series:
    da = ds[variable]
    weights = np.cos(np.deg2rad(ds["latitude"]))
    out = da.weighted(weights).mean(("latitude", "longitude"), skipna=True)
    return pd.Series(out.values, index=ds["year"].values, name=variable)


def slope_per_year(years: pd.Series, values: pd.Series) -> float:
    x = years.to_numpy(dtype=float)
    y = values.to_numpy(dtype=float)
    mask = np.isfinite(x) & np.isfinite(y)
    if mask.sum() < 2:
        return np.nan
    return float(np.polyfit(x[mask], y[mask], 1)[0])


def build_timeseries() -> pd.DataFrame:
    ds = open_dataset_with_ascii_fallback(CLIMATE_NC)
    climate = pd.concat(
        [
            area_weighted_year_mean(ds, "t2m_degC_growing_season_mean"),
            area_weighted_year_mean(ds, "precip_mm_growing_season"),
        ],
        axis=1,
    ).reset_index(names="year")

    vi = pd.read_csv(VI_SUMMARY)
    vi = vi[
        (vi["dataset"] == "MOD13A3.061")
        & (vi["metric"] == "growing_mean")
        & (vi["qc_mode"] == "main")
        & (vi["mask_rule"] == "main_lc_type1_grass")
        & (vi["variable"].isin(["ndvi", "evi"]))
    ]
    vi = vi.pivot_table(index="year", columns="variable", values="mean").reset_index()
    vi.columns.name = None
    vi = vi.rename(columns={"ndvi": "ndvi_growing_mean", "evi": "evi_growing_mean"})

    npp = pd.read_csv(NPP_SUMMARY)[
        ["year", "npp_mean_kgC_m2_yr", "anpp_dynamic_mean_kgC_m2_yr", "bnpp_dynamic_mean_kgC_m2_yr"]
    ]
    dgrass = pd.read_csv(DCGRASS_SUMMARY)[
        ["year", "delta_cgrass_dynamic_proxy_kgC_m2", "annual_change_cgrass_dynamic_proxy_kgC_m2_yr"]
    ]
    df = climate.merge(vi, on="year", how="inner").merge(npp, on="year", how="inner").merge(dgrass, on="year", how="inner")
    df["npp_mean_gC_m2_yr"] = df["npp_mean_kgC_m2_yr"] * 1000.0
    df["anpp_dynamic_gC_m2_yr"] = df["anpp_dynamic_mean_kgC_m2_yr"] * 1000.0
    df["bnpp_dynamic_gC_m2_yr"] = df["bnpp_dynamic_mean_kgC_m2_yr"] * 1000.0
    df["delta_cgrass_dynamic_proxy_gC_m2"] = df["delta_cgrass_dynamic_proxy_kgC_m2"] * 1000.0
    df["grassland_c_input_gC_m2_yr"] = df["annual_change_cgrass_dynamic_proxy_kgC_m2_yr"] * 1000.0
    return df.sort_values("year")


def make_rf_model() -> RandomForestRegressor:
    return RandomForestRegressor(
        n_estimators=160,
        max_features=0.7,
        min_samples_leaf=8,
        random_state=RANDOM_SEED,
        n_jobs=4,
        oob_score=False,
        bootstrap=True,
    )


def build_shap_inputs(force: bool = False) -> tuple[pd.DataFrame, pd.DataFrame]:
    if RF_SHAP_LONG.exists() and RF_SHAP_SUMMARY.exists() and not force:
        return pd.read_csv(RF_SHAP_LONG), pd.read_csv(RF_SHAP_SUMMARY)

    try:
        import shap
    except ImportError as exc:
        raise RuntimeError("SHAP is required to build Figure 3f. Install it with `python -m pip install shap`.") from exc

    config = json.loads(RF_CONFIG.read_text(encoding="utf-8"))
    features = config["features"]
    cols = [TARGET, *features]
    sample = pd.read_csv(RF_SAMPLE, usecols=cols).dropna(subset=cols)
    x = sample[features]
    y = sample[TARGET]

    model = make_rf_model()
    model.fit(x, y)

    n = min(SHAP_SAMPLE_SIZE, len(sample))
    shap_x = x.sample(n=n, random_state=RANDOM_SEED)
    explainer = shap.TreeExplainer(model)
    shap_values = np.asarray(explainer.shap_values(shap_x, approximate=True, check_additivity=False), dtype="float64")
    if shap_values.ndim == 3:
        shap_values = shap_values[:, :, 0]

    mean_abs = np.nanmean(np.abs(shap_values), axis=0)
    summary = pd.DataFrame({"feature": features, "mean_abs_shap_kgC_m2_yr": mean_abs})
    summary["mean_abs_shap_gC_m2_yr"] = summary["mean_abs_shap_kgC_m2_yr"] * 1000.0
    summary = summary.sort_values("mean_abs_shap_kgC_m2_yr", ascending=False)

    top_features = summary.head(SHAP_TOP_N)["feature"].tolist()
    long_rows = []
    for feature in top_features:
        j = features.index(feature)
        vals = shap_x[feature].to_numpy(dtype="float64")
        lo = np.nanpercentile(vals, 5)
        hi = np.nanpercentile(vals, 95)
        denom = hi - lo
        if not np.isfinite(denom) or denom <= 0:
            scaled = np.full_like(vals, 0.5, dtype="float64")
        else:
            scaled = np.clip((vals - lo) / denom, 0, 1)
        long_rows.append(
            pd.DataFrame(
                {
                    "feature": feature,
                    "feature_label": FEATURE_LABELS.get(feature, feature.replace("_", " ")),
                    "feature_value": vals,
                    "feature_value_scaled": scaled,
                    "shap_value_kgC_m2_yr": shap_values[:, j],
                    "shap_value_gC_m2_yr": shap_values[:, j] * 1000.0,
                }
            )
        )
    long_df = pd.concat(long_rows, ignore_index=True)

    RF_SHAP_LONG.parent.mkdir(parents=True, exist_ok=True)
    long_df.to_csv(RF_SHAP_LONG, index=False, encoding="utf-8-sig")
    summary.to_csv(RF_SHAP_SUMMARY, index=False, encoding="utf-8-sig")
    return long_df, summary


def load_ml_inputs() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    pred = pd.read_csv(RF_PRED)
    imp = pd.read_csv(RF_IMPORTANCE).sort_values("importance_mean", ascending=False)
    shap_long, shap_summary = build_shap_inputs()
    return pred, imp, shap_long, shap_summary


def _trend_annotation(years: pd.Series, values: pd.Series, unit: str, scale: float = 10.0) -> str:
    slope = slope_per_year(years, values)
    if unit:
        return f"{slope * scale:+.2f} {unit} decade-1"
    return f"{slope * scale:+.4f} decade-1"


def linear_trend_ci(x, y, alpha: float = 0.05) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    x_arr = np.asarray(x, dtype=float)
    y_arr = np.asarray(y, dtype=float)
    mask = np.isfinite(x_arr) & np.isfinite(y_arr)
    x_fit = x_arr[mask]
    y_fit_input = y_arr[mask]
    order = np.argsort(x_fit)
    x_fit = x_fit[order]
    y_fit_input = y_fit_input[order]
    n = len(x_fit)
    slope, intercept = np.polyfit(x_fit, y_fit_input, 1)
    y_fit = slope * x_fit + intercept
    if n <= 2:
        return x_fit, y_fit, y_fit, y_fit
    residual = y_fit_input - y_fit
    s_err = np.sqrt(np.sum(residual**2) / (n - 2))
    x_mean = np.mean(x_fit)
    sxx = np.sum((x_fit - x_mean) ** 2)
    t_value = stats.t.ppf(1 - alpha / 2, n - 2)
    ci = t_value * s_err * np.sqrt((1 / n) + ((x_fit - x_mean) ** 2 / sxx))
    return x_fit, y_fit, y_fit - ci, y_fit + ci


def add_trend_with_ci(ax, x, y, color: str, alpha: float = 0.16) -> None:
    x_fit, y_fit, y_low, y_high = linear_trend_ci(x, y)
    ax.fill_between(x_fit, y_low, y_high, color=color, alpha=alpha, linewidth=0, zorder=1)
    ax.plot(x_fit, y_fit, color=color, linestyle=(0, (4, 4)), linewidth=1.0, zorder=3)


def add_inside_note(ax, text: str, x: float = 0.03, y: float = 0.05, va: str = "bottom") -> None:
    ax.text(
        x,
        y,
        text,
        transform=ax.transAxes,
        fontsize=7.5,
        va=va,
        ha="left",
        bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.82, "pad": 1.6},
    )


def set_year_axis(ax) -> None:
    ax.set_xlim(2000.5, 2024.5)
    ax.set_xticks([2001, 2006, 2012, 2018, 2024])


def save_figure(fig) -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG_PNG, dpi=300, bbox_inches="tight")
    fig.savefig(FIG_SVG, bbox_inches="tight")
    fig.savefig(FIG_PDF, bbox_inches="tight")


def add_shap_beeswarm(ax, shap_long: pd.DataFrame, shap_summary: pd.DataFrame) -> None:
    order = shap_summary.head(SHAP_TOP_N)["feature"].tolist()
    rng = np.random.default_rng(RANDOM_SEED)
    cmap = mpl.colormaps["coolwarm"]
    norm = mpl.colors.Normalize(vmin=0, vmax=1)
    y_positions = {feature: len(order) - 1 - i for i, feature in enumerate(order)}

    ax.axvline(0, color=TEXT_DARK, linewidth=0.8, linestyle=(0, (3, 3)), zorder=1)
    for feature in order:
        part = shap_long[shap_long["feature"] == feature].copy()
        if part.empty:
            continue
        values = part["shap_value_gC_m2_yr"].to_numpy(dtype="float64")
        ranks = pd.Series(values).rank(method="first").to_numpy(dtype="float64")
        deterministic_wave = np.sin(ranks * 1.618) * 0.10
        jitter = rng.normal(0, 0.055, size=len(part)) + deterministic_wave
        y = y_positions[feature] + np.clip(jitter, -0.24, 0.24)
        ax.scatter(
            values,
            y,
            c=part["feature_value_scaled"].to_numpy(dtype="float64"),
            cmap=cmap,
            norm=norm,
            s=7,
            alpha=0.42,
            linewidths=0,
            rasterized=True,
            zorder=2,
        )

    labels = [
        FEATURE_LABELS.get(feature, feature.replace("_", " "))
        for feature in reversed(order)
    ]
    ax.set_yticks(range(len(order)))
    ax.set_yticklabels(labels, fontsize=6.6)
    ax.set_xlabel("SHAP value for NPP prediction (gC m-2 yr-1)")
    ax.set_ylim(-0.65, len(order) - 0.35)
    finite = shap_long["shap_value_gC_m2_yr"].replace([np.inf, -np.inf], np.nan).dropna()
    if len(finite):
        lim = float(np.nanpercentile(np.abs(finite), 99))
        if lim > 0:
            ax.set_xlim(-lim * 1.12, lim * 1.12)
    style_axis(ax, xgrid=True)
    sm = mpl.cm.ScalarMappable(norm=norm, cmap=cmap)
    cbar = ax.figure.colorbar(sm, ax=ax, fraction=0.052, pad=0.015)
    cbar.set_ticks([0, 1])
    cbar.set_ticklabels(["Low", "High"])
    cbar.ax.tick_params(labelsize=6.2, length=2, width=0.6)
    cbar.set_label("Feature value", fontsize=6.8, labelpad=1)


def build_figure(df: pd.DataFrame, pred: pd.DataFrame, imp: pd.DataFrame, shap_long: pd.DataFrame, shap_summary: pd.DataFrame) -> None:
    apply_ncc_style()
    fig, axs = plt.subplots(3, 2, figsize=ncc_figure_size(238), constrained_layout=False)
    fig.subplots_adjust(left=0.09, right=0.96, bottom=0.07, top=0.975, wspace=0.38, hspace=0.48)
    years = df["year"]

    ax = axs[0, 0]
    ax2 = ax.twinx()
    ax.plot(years, df["t2m_degC_growing_season_mean"], color=RED, marker="o", label="Temperature")
    add_trend_with_ci(ax, years, df["t2m_degC_growing_season_mean"], RED)
    ax2.plot(years, df["precip_mm_growing_season"], color=BLUE, marker="s", label="Precipitation")
    add_trend_with_ci(ax2, years, df["precip_mm_growing_season"], BLUE)
    add_panel_label(ax, "a")
    ax.set_ylabel("Growing-season temperature (degC)", color=TEXT_DARK)
    ax2.set_ylabel("Growing-season precipitation (mm)", color=TEXT_DARK)
    ax.tick_params(axis="y", colors=TEXT_DARK)
    ax2.tick_params(direction="out", length=3, width=0.8, colors=TEXT_DARK)
    ax2.spines["right"].set_visible(True)
    ax2.spines["right"].set_color(TEXT_DARK)
    set_year_axis(ax)
    style_axis(ax, ygrid=True)
    add_inside_note(
        ax,
        f"T trend: {_trend_annotation(years, df['t2m_degC_growing_season_mean'], 'degC')}\n"
        f"P trend: {_trend_annotation(years, df['precip_mm_growing_season'], 'mm')}",
    )

    ax = axs[0, 1]
    ax.plot(years, df["ndvi_growing_mean"], color=GREEN, marker="o", label="NDVI")
    ax.plot(years, df["evi_growing_mean"], color=PURPLE, marker="s", label="EVI")
    for col, color in [("ndvi_growing_mean", GREEN), ("evi_growing_mean", PURPLE)]:
        add_trend_with_ci(ax, years, df[col], color)
    add_panel_label(ax, "b")
    ax.set_ylabel("Growing-season VI")
    set_year_axis(ax)
    style_axis(ax, ygrid=True)
    add_legend(ax, loc="upper right", ncol=2)
    add_inside_note(
        ax,
        f"NDVI trend: {_trend_annotation(years, df['ndvi_growing_mean'], '')}\n"
        f"EVI trend: {_trend_annotation(years, df['evi_growing_mean'], '')}",
        x=0.03,
        y=0.48,
    )

    ax = axs[1, 0]
    ax.plot(years, df["npp_mean_gC_m2_yr"], color=BLUE, marker="o", label="NPP")
    ax.plot(years, df["anpp_dynamic_gC_m2_yr"], color=ORANGE, label="ANPP")
    ax.plot(years, df["bnpp_dynamic_gC_m2_yr"], color=GREEN, label="BNPP")
    add_trend_with_ci(ax, years, df["npp_mean_gC_m2_yr"], BLUE)
    add_panel_label(ax, "c")
    ax.set_ylabel("Production (gC m-2 yr-1)")
    set_year_axis(ax)
    style_axis(ax, ygrid=True)
    add_legend(ax, loc="upper left", ncol=3)
    add_inside_note(
        ax,
        f"NPP trend: {_trend_annotation(years, df['npp_mean_gC_m2_yr'], 'gC m-2 yr-1')}",
        x=0.44,
        y=0.86,
        va="top",
    )

    ax = axs[1, 1]
    annual_c_input = df[["year", "grassland_c_input_gC_m2_yr"]].dropna()
    ax.plot(annual_c_input["year"], annual_c_input["grassland_c_input_gC_m2_yr"], color=TEXT_DARK, marker="o")
    add_trend_with_ci(ax, annual_c_input["year"], annual_c_input["grassland_c_input_gC_m2_yr"], TEXT_DARK, alpha=0.13)
    add_panel_label(ax, "d")
    ax.set_ylabel("Grassland C input (gC m-2 yr-1)")
    set_year_axis(ax)
    style_axis(ax, ygrid=True)
    add_inside_note(
        ax,
        f"Trend: {_trend_annotation(annual_c_input['year'], annual_c_input['grassland_c_input_gC_m2_yr'], 'gC m-2 yr-1')}",
        x=0.28,
        y=0.94,
        va="top",
    )

    ax = axs[2, 0]
    sample = pred.sample(n=min(12000, len(pred)), random_state=42)
    ax.scatter(
        sample["observed_npp_kgC_m2_yr"] * 1000.0,
        sample["predicted_npp_kgC_m2_yr"] * 1000.0,
        s=6,
        alpha=0.20,
        color=BLUE,
        edgecolors="none",
    )
    lim_min = min(sample["observed_npp_kgC_m2_yr"].min(), sample["predicted_npp_kgC_m2_yr"].min()) * 1000.0
    lim_max = max(sample["observed_npp_kgC_m2_yr"].max(), sample["predicted_npp_kgC_m2_yr"].max()) * 1000.0
    ax.plot([lim_min, lim_max], [lim_min, lim_max], color=RED, linestyle=(0, (4, 4)), linewidth=1.0)
    add_panel_label(ax, "e")
    ax.set_xlabel("Observed NPP (gC m-2 yr-1)")
    ax.set_ylabel("Predicted NPP (gC m-2 yr-1)")
    style_axis(ax, xgrid=True, ygrid=True)
    metrics = pred.copy()
    r = np.corrcoef(metrics["observed_npp_kgC_m2_yr"], metrics["predicted_npp_kgC_m2_yr"])[0, 1]
    add_inside_note(ax, f"Spatial CV\nR = {r:.3f}", x=0.04, y=0.94, va="top")

    ax = axs[2, 1]
    add_panel_label(ax, "f")
    add_shap_beeswarm(ax, shap_long, shap_summary)

    save_figure(fig)
    plt.close(fig)


def write_report(df: pd.DataFrame, pred: pd.DataFrame, imp: pd.DataFrame, shap_summary: pd.DataFrame) -> None:
    CHECK_DIR.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT_CSV, index=False)
    top_features = ", ".join(imp.head(5)["feature"].tolist())
    top_shap_features = ", ".join(shap_summary.head(5)["feature"].tolist())
    lines = [
        "# Phase 10 Figure 2 Historical H1 Trends",
        "",
        "Purpose: establish the historical H1 chain from climate forcing to greenness, NPP, annual grassland carbon input, and the Random Forest evidence used to support the vegetation-side carbon input proxy.",
        "",
        "Inputs:",
        f"- Climate: `{CLIMATE_NC.relative_to(ROOT)}`.",
        f"- Greenness: `{VI_SUMMARY.relative_to(ROOT)}`.",
        f"- Production/allocation: `{NPP_SUMMARY.relative_to(ROOT)}` and `{DCGRASS_SUMMARY.relative_to(ROOT)}`.",
        f"- RF spatial-CV predictions: `{RF_PRED.relative_to(ROOT)}`.",
        f"- RF feature importance: `{RF_IMPORTANCE.relative_to(ROOT)}`.",
        f"- RF SHAP beeswarm sample: `{RF_SHAP_LONG.relative_to(ROOT)}`.",
        f"- RF SHAP summary: `{RF_SHAP_SUMMARY.relative_to(ROOT)}`.",
        "",
        "Key diagnostics:",
        f"- Temperature trend: {slope_per_year(df['year'], df['t2m_degC_growing_season_mean']) * 10:+.3f} degC decade-1.",
        f"- Precipitation trend: {slope_per_year(df['year'], df['precip_mm_growing_season']) * 10:+.3f} mm decade-1.",
        f"- NPP trend: {slope_per_year(df['year'], df['npp_mean_gC_m2_yr']) * 10:+.2f} gC m-2 yr-1 decade-1.",
        f"- Grassland C input trend: {slope_per_year(df['year'], df['grassland_c_input_gC_m2_yr']) * 10:+.2f} gC m-2 yr-1 decade-1.",
        f"- Main RF drivers: {top_features}.",
        f"- Main SHAP drivers: {top_shap_features}.",
        "",
        "Outputs:",
        f"- `{FIG_PNG.relative_to(ROOT)}`",
        f"- `{FIG_SVG.relative_to(ROOT)}`",
        f"- `{FIG_PDF.relative_to(ROOT)}`",
        f"- `{OUT_CSV.relative_to(ROOT)}`",
    ]
    REPORT.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    df = build_timeseries()
    pred, imp, shap_long, shap_summary = load_ml_inputs()
    build_figure(df, pred, imp, shap_long, shap_summary)
    write_report(df, pred, imp, shap_summary)
    print(f"Wrote {FIG_PNG}")
    print(f"Wrote {FIG_SVG}")
    print(f"Wrote {FIG_PDF}")
    print(f"Wrote {OUT_CSV}")
    print(f"Wrote {REPORT}")


if __name__ == "__main__":
    main()
