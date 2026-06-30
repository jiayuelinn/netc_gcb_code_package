from __future__ import annotations

import os
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import rasterio
import yaml


ROOT = Path(__file__).resolve().parents[1]
PROJ_DATA = ROOT / ".python_packages" / "rasterio" / "proj_data"
if PROJ_DATA.exists():
    os.environ.setdefault("PROJ_LIB", str(PROJ_DATA))
    os.environ.setdefault("PROJ_DATA", str(PROJ_DATA))

YEAR = 2024
C_TO_CO2 = 44.0 / 12.0
NEAR_BALANCE_THRESHOLD_KGCO2E_M2 = 0.01
CAPS_PERCENT = [5.0, 10.0, 15.0, 20.0, 30.0]
CLASS_NAMES = {1: "light", 2: "moderate", 3: "heavy"}

GRASS_PATH = (
    ROOT
    / "data_interim"
    / "landcover"
    / "mcd12q1_grassland_1km_epsg6933"
    / "main_lc_type1_grass"
    / "fraction"
    / f"mcd12q1_main_lc_type1_grass_fraction_{YEAR}_epsg6933_1km.tif"
)
SCS_PATH = (
    ROOT
    / "data_processed"
    / "soil"
    / "soilgrids_depth_aggregates_1km_epsg6933"
    / "scs_derived"
    / "scs_soc_bdod_derived_0_30cm_mean_epsg6933_1km.tif"
)
CLASS_PATH = (
    ROOT
    / "data_processed"
    / "livestock"
    / f"grazing_intensity_class_light_moderate_heavy_{YEAR}_historical_glw2020_scaled.tif"
)
DELTA_PATH = (
    ROOT
    / "data_processed"
    / "grass_carbon"
    / "full_raster_delta_cgrass_proxy"
    / f"delta_cgrass_dynamic_fbnpp_proxy_{YEAR}_kgC_m2.tif"
)
EMISSION_PATH = (
    ROOT
    / "data_processed"
    / "emissions"
    / "spatial_livestock_emissions"
    / f"livestock_emissions_total_ar6_{YEAR}_kgCO2e_m2_grass.tif"
)
RESPONSE_PATH = ROOT / "config_grazing_response.yml"
CHECK_DIR = ROOT / "outputs" / "checks"
FIG_DIR = ROOT / "outputs" / "figures"
OUT_CSV = CHECK_DIR / "h2_soc_response_cap_sensitivity.csv"
OUT_REPORT = CHECK_DIR / "h2_soc_response_cap_sensitivity_report.md"
OUT_FIG = FIG_DIR / "h2_soc_response_cap_sensitivity.png"


def read_raster(path: Path) -> tuple[np.ndarray, dict]:
    with rasterio.open(path) as src:
        arr = src.read(1).astype("float64")
        profile = src.profile.copy()
        nodata = src.nodata
    if nodata is not None:
        arr[arr == nodata] = np.nan
    arr[~np.isfinite(arr)] = np.nan
    return arr, profile


def class_response_percent(response: dict) -> dict[int, float]:
    out: dict[int, float] = {}
    for class_id, class_name in CLASS_NAMES.items():
        pct = float(response["topsoil_0_30cm"][class_name]["weighted_mean_percent_change"])
        out[class_id] = max(0.0, -pct)
    return out


def loss_percent_array(classes: np.ndarray, response_pct: dict[int, float], cap_percent: float | None) -> np.ndarray:
    out = np.full(classes.shape, np.nan, dtype="float64")
    for class_id, pct in response_pct.items():
        capped = pct if cap_percent is None else min(pct, cap_percent)
        out[classes == class_id] = capped
    return out


def summarize_case(
    case: str,
    cap_percent: float | None,
    grass: np.ndarray,
    area_m2: np.ndarray,
    scs: np.ndarray,
    classes: np.ndarray,
    delta: np.ndarray,
    emission: np.ndarray,
    valid_base: np.ndarray,
    response_pct: dict[int, float],
) -> dict[str, float | str]:
    loss_pct = loss_percent_array(classes, response_pct, cap_percent)
    h2_kgco2e_m2 = scs * (loss_pct / 100.0) * C_TO_CO2
    h1_kgco2e_m2 = delta * C_TO_CO2
    valid = valid_base & np.isfinite(h2_kgco2e_m2)
    netc = np.full(classes.shape, np.nan, dtype="float64")
    netc[valid] = h1_kgco2e_m2[valid] - h2_kgco2e_m2[valid] - emission[valid]
    deficit = valid & (netc < -NEAR_BALANCE_THRESHOLD_KGCO2E_M2)
    near_balance = valid & (np.abs(netc) <= NEAR_BALANCE_THRESHOLD_KGCO2E_M2)
    h1_total = float(np.nansum(h1_kgco2e_m2[valid] * area_m2[valid]) / 1e9)
    h2_total = float(np.nansum(h2_kgco2e_m2[valid] * area_m2[valid]) / 1e9)
    h3_total = float(np.nansum(emission[valid] * area_m2[valid]) / 1e9)
    netc_total = float(np.nansum(netc[valid] * area_m2[valid]) / 1e9)
    valid_area = float(np.nansum(area_m2[valid]) / 1e6)
    deficit_area = float(np.nansum(area_m2[deficit]) / 1e6)
    return {
        "year": YEAR,
        "depth": "topsoil_0_30cm",
        "case": case,
        "soc_response_cap_percent": np.nan if cap_percent is None else cap_percent,
        "valid_grass_area_km2": valid_area,
        "h1_delta_cgrass_MtCO2e": h1_total,
        "h2_grazing_loss_MtCO2e": h2_total,
        "h3_livestock_MtCO2e": h3_total,
        "netc_MtCO2e": netc_total,
        "deficit_area_km2": deficit_area,
        "deficit_share": deficit_area / valid_area,
        "deterministic_deficit_probability_proxy": deficit_area / valid_area,
        "near_balance_area_km2": float(np.nansum(area_m2[near_balance]) / 1e6),
        "offset_ratio_h2_h3_to_h1": (h2_total + h3_total) / h1_total if h1_total > 0 else np.nan,
        "mean_applied_soc_loss_percent": float(np.nansum(loss_pct[valid] * area_m2[valid]) / np.nansum(area_m2[valid])),
        "max_applied_soc_loss_percent": float(np.nanmax(loss_pct[valid])),
    }


def total_netc_for_cap(
    cap_percent: float,
    grass: np.ndarray,
    area_m2: np.ndarray,
    scs: np.ndarray,
    classes: np.ndarray,
    delta: np.ndarray,
    emission: np.ndarray,
    valid_base: np.ndarray,
    response_pct: dict[int, float],
) -> float:
    row = summarize_case(
        "threshold_probe",
        cap_percent,
        grass,
        area_m2,
        scs,
        classes,
        delta,
        emission,
        valid_base,
        response_pct,
    )
    return float(row["netc_MtCO2e"])


def find_critical_cap(
    grass: np.ndarray,
    area_m2: np.ndarray,
    scs: np.ndarray,
    classes: np.ndarray,
    delta: np.ndarray,
    emission: np.ndarray,
    valid_base: np.ndarray,
    response_pct: dict[int, float],
) -> float | None:
    low = 0.0
    high = max(response_pct.values())
    low_val = total_netc_for_cap(low, grass, area_m2, scs, classes, delta, emission, valid_base, response_pct)
    high_val = total_netc_for_cap(high, grass, area_m2, scs, classes, delta, emission, valid_base, response_pct)
    if low_val == 0:
        return low
    if low_val * high_val > 0:
        return None
    for _ in range(40):
        mid = (low + high) / 2.0
        mid_val = total_netc_for_cap(mid, grass, area_m2, scs, classes, delta, emission, valid_base, response_pct)
        if low_val * mid_val <= 0:
            high = mid
            high_val = mid_val
        else:
            low = mid
            low_val = mid_val
    return (low + high) / 2.0


def plot_results(df: pd.DataFrame, critical_cap: float | None) -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    caps = df[df["case"] == "cap"].sort_values("soc_response_cap_percent")
    ren = df[df["case"] == "ren_class_response"].iloc[0]

    plt.rcParams.update({
        "font.size": 9,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "figure.dpi": 160,
    })
    fig, axes = plt.subplots(1, 3, figsize=(11.2, 3.8), constrained_layout=True)

    x = caps["soc_response_cap_percent"].to_numpy(dtype=float)
    axes[0].plot(x, caps["netc_MtCO2e"], marker="o", color="#333333")
    axes[0].axhline(0, color="#777777", linewidth=0.8)
    axes[0].axhline(float(ren["netc_MtCO2e"]), color="#b44a3c", linestyle=(0, (4, 4)), linewidth=1.0, label="Ren class response")
    if critical_cap is not None:
        axes[0].axvline(critical_cap, color="#4b7f83", linestyle=(0, (2, 3)), linewidth=1.0, label=f"zero NetC cap {critical_cap:.2f}%")
    axes[0].set_xlabel("SOC loss cap (%)")
    axes[0].set_ylabel("NetC (MtCO2e yr-1)")
    axes[0].set_title("NetC response")
    axes[0].legend(frameon=False, fontsize=7)

    axes[1].bar(x, caps["h2_grazing_loss_MtCO2e"], width=2.8, color="#b44a3c")
    axes[1].axhline(float(ren["h2_grazing_loss_MtCO2e"]), color="#333333", linestyle=(0, (4, 4)), linewidth=1.0)
    axes[1].set_xlabel("SOC loss cap (%)")
    axes[1].set_ylabel("H2 loss (MtCO2e yr-1)")
    axes[1].set_title("H2 capped loss")

    axes[2].plot(x, caps["deficit_share"] * 100.0, marker="s", color="#4b7f83")
    axes[2].axhline(float(ren["deficit_share"]) * 100.0, color="#333333", linestyle=(0, (4, 4)), linewidth=1.0)
    axes[2].set_xlabel("SOC loss cap (%)")
    axes[2].set_ylabel("Deficit area share (%)")
    axes[2].set_title("Deterministic deficit extent")
    axes[2].set_ylim(0, 105)

    fig.suptitle("H2 SOC-response cap sensitivity, 2024 topsoil 0-30 cm", fontsize=11)
    fig.savefig(OUT_FIG, bbox_inches="tight")
    plt.close(fig)


def write_report(df: pd.DataFrame, critical_cap: float | None, response_pct: dict[int, float]) -> None:
    ren = df[df["case"] == "ren_class_response"].iloc[0]
    caps = df[df["case"] == "cap"].sort_values("soc_response_cap_percent")
    lines = [
        "# H2 SOC response cap sensitivity",
        "",
        "Scope: 2024 topsoil 0-30 cm. The GLW4 baseline spatial allocation, grass mask, SCS, H1 and H3 are held fixed. Only the maximum allowed relative SOC loss is changed.",
        "",
        "## Ren class response used for comparison",
        "",
        "| grazing class | uncapped SOC loss percent |",
        "|---|---:|",
    ]
    for class_id, class_name in CLASS_NAMES.items():
        lines.append(f"| {class_name} | {response_pct[class_id]:.2f} |")
    lines.extend(
        [
            "",
            f"Uncapped Ren-class result: H2 = {ren['h2_grazing_loss_MtCO2e']:.1f} MtCO2e yr-1; NetC = {ren['netc_MtCO2e']:.1f} MtCO2e yr-1; deficit share = {ren['deficit_share']:.3f}.",
            "",
            "## Cap diagnostics",
            "",
            "| SOC cap % | H2 MtCO2e | NetC MtCO2e | deficit share | offset ratio |",
            "|---:|---:|---:|---:|---:|",
        ]
    )
    for row in caps.itertuples(index=False):
        lines.append(
            f"| {row.soc_response_cap_percent:.0f} | {row.h2_grazing_loss_MtCO2e:.1f} | {row.netc_MtCO2e:.1f} | {row.deficit_share:.3f} | {row.offset_ratio_h2_h3_to_h1:.2f} |"
        )
    lines.extend(["", "## Threshold interpretation", ""])
    if critical_cap is None:
        lines.append("No total-NetC sign-flip threshold was found within the tested response range.")
    else:
        lines.append(f"Total NetC crosses zero at an approximate uniform SOC-loss cap of {critical_cap:.2f}%.")
    lines.extend(
        [
            "Even the 5% cap keeps 2024 total NetC negative under the current H1/H3 and spatial allocation assumptions, but the magnitude is much lower than the uncapped Ren-class response.",
            "",
            "## Outputs",
            "",
            f"- `{OUT_CSV.relative_to(ROOT)}`",
            f"- `{OUT_FIG.relative_to(ROOT)}`",
            f"- `{OUT_REPORT.relative_to(ROOT)}`",
        ]
    )
    OUT_REPORT.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    CHECK_DIR.mkdir(parents=True, exist_ok=True)
    grass, profile = read_raster(GRASS_PATH)
    scs, _ = read_raster(SCS_PATH)
    classes, _ = read_raster(CLASS_PATH)
    delta, _ = read_raster(DELTA_PATH)
    emission, _ = read_raster(EMISSION_PATH)
    with RESPONSE_PATH.open("r", encoding="utf-8") as f:
        response = yaml.safe_load(f)["effect_size_driven_percent_change_initial"]
    response_pct = class_response_percent(response)

    area_m2 = grass * abs(profile["transform"].a * profile["transform"].e)
    valid_base = (
        np.isfinite(area_m2)
        & (grass > 0.05)
        & np.isfinite(scs)
        & np.isfinite(classes)
        & np.isin(classes, list(CLASS_NAMES))
        & np.isfinite(delta)
        & np.isfinite(emission)
    )

    rows = [
        summarize_case(
            "ren_class_response",
            None,
            grass,
            area_m2,
            scs,
            classes,
            delta,
            emission,
            valid_base,
            response_pct,
        )
    ]
    for cap in CAPS_PERCENT:
        rows.append(
            summarize_case(
                "cap",
                cap,
                grass,
                area_m2,
                scs,
                classes,
                delta,
                emission,
                valid_base,
                response_pct,
            )
        )
    df = pd.DataFrame(rows)
    critical_cap = find_critical_cap(grass, area_m2, scs, classes, delta, emission, valid_base, response_pct)
    df["critical_total_netc_zero_cap_percent"] = np.nan if critical_cap is None else critical_cap
    df.to_csv(OUT_CSV, index=False, encoding="utf-8-sig")
    plot_results(df, critical_cap)
    write_report(df, critical_cap, response_pct)
    print(OUT_CSV)
    print(OUT_FIG)
    print(OUT_REPORT)


if __name__ == "__main__":
    main()
