from __future__ import annotations

import os
from pathlib import Path

import geopandas as gpd
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import rasterio
import rasterio.features
import yaml
from rasterio.crs import CRS


ROOT = Path(__file__).resolve().parents[1]
ASCII_ROOT = Path(os.environ.get("NETC_ASCII_ROOT", ROOT))
READ_ROOT = ASCII_ROOT if ASCII_ROOT.exists() else ROOT
PROJ_DATA = ROOT / ".python_packages" / "rasterio" / "proj_data"
if PROJ_DATA.exists():
    os.environ.setdefault("PROJ_LIB", str(PROJ_DATA))
    os.environ.setdefault("PROJ_DATA", str(PROJ_DATA))

YEARS = range(2001, 2025)
BASE_YEAR = 2020
DEPTH = "topsoil_0_30cm"
MAIN_RESPONSE_YEAR = 20
C_TO_CO2 = 44.0 / 12.0
NEAR_BALANCE_THRESHOLD_KGCO2E_M2 = 0.01
HOTSPOT_TOP_FRACTION = 0.10

PROVINCES = {
    150000: "Nei Mongol",
    620000: "Gansu",
    630000: "Qinghai",
    650000: "Xinjiang Uygur",
}
PROVINCE_LABELS = {
    0: "Study area total",
    150000: "Inner Mongolia west",
    620000: "Gansu",
    630000: "Qinghai",
    650000: "Xinjiang",
}
VARIABLE_BY_ANIMAL = {
    "cattle": "cattle_end_head_10k",
    "sheep": "sheep_end_head_10k",
    "goat": "goat_end_head_10k",
}
SHEEP_UNIT_PER_HEAD = {
    "cattle": 5.0,
    "sheep": 1.0,
    "goat": 1.0,
}
CLASS_NAMES = {1: "light", 2: "moderate", 3: "heavy"}
SCENARIO_LABELS = {
    "glw4_allocation": "GLW4 allocation",
    "uniform_grassland_allocation": "Uniform grassland allocation",
    "npp_forage_suitability_allocation": "NPP / forage-suitability allocation",
}

LIVESTOCK_DIR = ROOT / "data_processed" / "livestock"
SOIL_PATH = (
    ROOT
    / "data_processed"
    / "soil"
    / "soilgrids_depth_aggregates_1km_epsg6933"
    / "scs_derived"
    / "scs_soc_bdod_derived_0_30cm_mean_epsg6933_1km.tif"
)
DELTA_DIR = ROOT / "data_processed" / "grass_carbon" / "full_raster_delta_cgrass_proxy"
EMISSION_DIR = ROOT / "data_processed" / "emissions" / "spatial_livestock_emissions"
GRASS_DIR = (
    ROOT
    / "data_interim"
    / "landcover"
    / "mcd12q1_grassland_1km_epsg6933"
    / "main_lc_type1_grass"
    / "fraction"
)
NPP_DIR = ROOT / "data_interim" / "remote_sensing" / "mod17_npp_1km_epsg6933" / "valid_range"
THRESHOLD_PATH = ROOT / "config_grazing_intensity_thresholds.yml"
RESPONSE_PATH = ROOT / "config_grazing_response.yml"
CHECK_DIR = ROOT / "outputs" / "checks"
TABLE_DIR = ROOT / "outputs" / "tables"
FIG_DIR = ROOT / "outputs" / "figures"

OUT_SCENARIOS = CHECK_DIR / "livestock_spatial_allocation_scenarios.csv"
OUT_PROVINCE = CHECK_DIR / "livestock_spatial_allocation_province_comparison.csv"
OUT_HOTSPOT = CHECK_DIR / "livestock_spatial_hotspot_overlap.csv"
OUT_TABLE = TABLE_DIR / "supplementary_table_livestock_allocation_consistency.md"
OUT_FIG = FIG_DIR / "livestock_spatial_allocation_sensitivity.png"
OUT_REPORT = CHECK_DIR / "livestock_spatial_allocation_sensitivity_report.md"


def markdown_table(df: pd.DataFrame, floatfmt: str = ".3f") -> str:
    cols = [str(col) for col in df.columns]
    lines = ["| " + " | ".join(cols) + " |", "| " + " | ".join(["---"] * len(cols)) + " |"]
    for row in df.itertuples(index=False):
        values = []
        for value in row:
            if isinstance(value, (float, np.floating)):
                values.append(format(float(value), floatfmt))
            else:
                values.append(str(value))
        lines.append("| " + " | ".join(values) + " |")
    return "\n".join(lines)


def read_raster(path: Path) -> tuple[np.ndarray, dict]:
    with rasterio.open(path) as src:
        arr = src.read(1).astype("float64")
        profile = src.profile.copy()
        nodata = src.nodata
    if nodata is not None:
        arr[arr == nodata] = np.nan
    arr[~np.isfinite(arr)] = np.nan
    return arr, profile


def template_profile() -> tuple[dict, np.ndarray]:
    mask_path = ROOT / "data_interim" / "spatial_base" / "study_area_mask_1km_epsg6933.tif"
    with rasterio.open(mask_path) as src:
        profile = src.profile.copy()
        mask = src.read(1) > 0
    profile["crs"] = CRS.from_epsg(6933)
    return profile, mask


def province_raster(profile: dict) -> np.ndarray:
    gpkg = READ_ROOT / "data_raw" / "admin_boundaries" / "gadm41_CHN.gpkg"
    gdf = gpd.read_file(gpkg, layer="ADM_ADM_1")
    gdf = gdf[gdf["GID_1"].str.startswith("CHN")].copy()
    gdf = gdf[gdf["NAME_1"].isin(PROVINCES.values())].to_crs(profile["crs"])
    code_by_name = {v: k for k, v in PROVINCES.items()}
    shapes = [(geom, code_by_name[name]) for geom, name in zip(gdf.geometry, gdf["NAME_1"])]
    return rasterio.features.rasterize(
        shapes,
        out_shape=(profile["height"], profile["width"]),
        transform=profile["transform"],
        fill=0,
        dtype="int32",
        all_touched=True,
    )


def inventory_table() -> pd.DataFrame:
    inv = pd.read_csv(READ_ROOT / "data_processed" / "livestock" / "livestock_inventory_province_2001_2024_interim.csv")
    inv = inv[inv["variable"].isin(VARIABLE_BY_ANIMAL.values())].copy()
    inv["animal"] = inv["variable"].map({v: k for k, v in VARIABLE_BY_ANIMAL.items()})
    inv["heads"] = inv["value"].astype(float) * 10000.0
    return inv[["province_code", "province_name", "year", "animal", "heads"]]


def province_total_sheep_units(inv: pd.DataFrame, year: int) -> dict[int, float]:
    current = inv[inv["year"] == year]
    out: dict[int, float] = {}
    for pcode in PROVINCES:
        sub = current[current["province_code"] == pcode]
        out[pcode] = float(
            sum(row.heads * SHEEP_UNIT_PER_HEAD[row.animal] for row in sub.itertuples(index=False))
        )
    return out


def annual_glw4_sheep_units(inv: pd.DataFrame, province: np.ndarray, year: int) -> np.ndarray:
    base = inv[inv["year"] == BASE_YEAR].set_index(["province_code", "animal"])["heads"].to_dict()
    current = inv[inv["year"] == year].set_index(["province_code", "animal"])["heads"].to_dict()
    out = np.zeros(province.shape, dtype="float64")
    for animal in VARIABLE_BY_ANIMAL:
        heads_2020, _ = read_raster(LIVESTOCK_DIR / f"livestock_heads_{animal}_{BASE_YEAR}_glw_downscaled.tif")
        for pcode in PROVINCES:
            scale = current[(pcode, animal)] / base[(pcode, animal)]
            out[province == pcode] += heads_2020[province == pcode] * scale * SHEEP_UNIT_PER_HEAD[animal]
    return out


def allocate_by_weights(
    scenario: str,
    weights: np.ndarray,
    province: np.ndarray,
    domain: np.ndarray,
    totals: dict[int, float],
    fallback_weights: np.ndarray,
) -> tuple[np.ndarray, list[dict[str, object]]]:
    out = np.zeros(province.shape, dtype="float64")
    audit_rows: list[dict[str, object]] = []
    for pcode, total in totals.items():
        mask = domain & (province == pcode)
        w = np.where(mask & np.isfinite(weights) & (weights > 0), weights, 0.0)
        used_fallback = False
        if float(np.nansum(w)) <= 0:
            w = np.where(mask & np.isfinite(fallback_weights) & (fallback_weights > 0), fallback_weights, 0.0)
            used_fallback = True
        wsum = float(np.nansum(w))
        if wsum > 0:
            out[mask] = total * w[mask] / wsum
        allocated = float(np.nansum(out[mask]))
        audit_rows.append(
            {
                "scenario": scenario,
                "province_code": pcode,
                "province": PROVINCE_LABELS[pcode],
                "target_sheep_units": total,
                "allocated_sheep_units": allocated,
                "absolute_error_sheep_units": allocated - total,
                "relative_error": (allocated - total) / total if total else np.nan,
                "valid_pixels": int(np.sum(mask)),
                "weight_sum": wsum,
                "used_fallback_weights": used_fallback,
            }
        )
    return out, audit_rows


def classify_intensity(intensity: np.ndarray, thresholds: dict) -> np.ndarray:
    light_max = float(thresholds["thresholds"]["light"]["max"])
    moderate_max = float(thresholds["thresholds"]["moderate"]["max"])
    out = np.zeros(intensity.shape, dtype="uint8")
    valid = np.isfinite(intensity) & (intensity > 0)
    out[valid & (intensity <= light_max)] = 1
    out[valid & (intensity > light_max) & (intensity <= moderate_max)] = 2
    out[valid & (intensity > moderate_max)] = 3
    return out


def h2_stock_from_intensity(
    intensity: np.ndarray,
    scs: np.ndarray,
    domain: np.ndarray,
    thresholds: dict,
    response: dict,
) -> np.ndarray:
    classes = classify_intensity(intensity, thresholds)
    loss = np.full(intensity.shape, np.nan, dtype="float64")
    for class_id, class_name in CLASS_NAMES.items():
        pct = float(response[DEPTH][class_name]["weighted_mean_percent_change"])
        mask = domain & (classes == class_id) & np.isfinite(scs)
        loss[mask] = scs[mask] * max(0.0, -pct / 100.0)
    return loss


def safe_intensity(sheep_units: np.ndarray, grass: np.ndarray, domain: np.ndarray) -> np.ndarray:
    out = np.full(sheep_units.shape, np.nan, dtype="float64")
    valid = domain & np.isfinite(sheep_units) & np.isfinite(grass) & (grass > 0)
    np.divide(sheep_units, grass, out=out, where=valid)
    return out


def summarize_scenario(
    year: int,
    scenario: str,
    sheep_units: np.ndarray,
    province: np.ndarray,
    domain: np.ndarray,
    grass: np.ndarray,
    scs: np.ndarray,
    delta: np.ndarray,
    emission: np.ndarray,
    profile: dict,
    thresholds: dict,
    response: dict,
) -> tuple[list[dict[str, object]], np.ndarray]:
    pixel_area_m2 = abs(profile["transform"].a * profile["transform"].e)
    area_m2 = np.where(np.isfinite(grass) & (grass > 0), grass * pixel_area_m2, np.nan)
    intensity = safe_intensity(sheep_units, grass, domain)
    h2_stock_kgc_m2 = h2_stock_from_intensity(intensity, scs, domain, thresholds, response)
    h1_kgco2e_m2 = delta * C_TO_CO2
    h2_stock_kgco2e_m2 = h2_stock_kgc_m2 * C_TO_CO2
    h2_annual_kgco2e_m2 = h2_stock_kgco2e_m2 / float(MAIN_RESPONSE_YEAR)
    netc = h1_kgco2e_m2 - h2_annual_kgco2e_m2 - emission
    valid = domain & np.isfinite(area_m2) & np.isfinite(netc)
    deficit = valid & (netc < -NEAR_BALANCE_THRESHOLD_KGCO2E_M2)

    rows: list[dict[str, object]] = []
    for pcode in [0, *PROVINCES.keys()]:
        mask = valid if pcode == 0 else valid & (province == pcode)
        if not np.any(mask):
            continue
        deficit_mask = deficit if pcode == 0 else deficit & (province == pcode)
        valid_area = float(np.nansum(area_m2[mask]))
        h1 = float(np.nansum(h1_kgco2e_m2[mask] * area_m2[mask]) / 1e9)
        h2_stock = float(np.nansum(h2_stock_kgco2e_m2[mask] * area_m2[mask]) / 1e9)
        h2_annual = float(np.nansum(h2_annual_kgco2e_m2[mask] * area_m2[mask]) / 1e9)
        h3 = float(np.nansum(emission[mask] * area_m2[mask]) / 1e9)
        netc_total = float(np.nansum(netc[mask] * area_m2[mask]) / 1e9)
        rows.append(
            {
                "year": year,
                "scenario": scenario,
                "scenario_label": SCENARIO_LABELS[scenario],
                "province_code": pcode,
                "province": PROVINCE_LABELS[pcode],
                "response_years": MAIN_RESPONSE_YEAR,
                "valid_grass_area_km2": valid_area / 1e6,
                "total_sheep_units": float(np.nansum(sheep_units[mask])),
                "mean_intensity_su_km2": float(np.nanmean(intensity[mask])),
                "p95_intensity_su_km2": float(np.nanpercentile(intensity[mask], 95)),
                "h1_delta_cgrass_MtCO2e_yr": h1,
                "h2_soc_stock_deficit_MtCO2e": h2_stock,
                "h2_annualized_soc_stock_deficit_MtCO2e_yr": h2_annual,
                "h3_livestock_MtCO2e_yr": h3,
                "netc_MtCO2e_yr": netc_total,
                "deficit_area_km2": float(np.nansum(area_m2[deficit_mask]) / 1e6),
                "deficit_share": float(np.nansum(area_m2[deficit_mask]) / valid_area) if valid_area > 0 else np.nan,
                "deficit_probability_proxy": float(np.nansum(area_m2[deficit_mask]) / valid_area) if valid_area > 0 else np.nan,
                "offset_ratio_h2_h3_to_h1": float((h2_annual + h3) / h1) if h1 > 0 else np.nan,
            }
        )
    return rows, netc


def hotspot_mask(netc: np.ndarray, valid: np.ndarray) -> np.ndarray:
    severity = np.where(valid & np.isfinite(netc), np.maximum(-netc, 0.0), np.nan)
    values = severity[np.isfinite(severity)]
    positive = values[values > 0]
    if positive.size == 0:
        return np.zeros(netc.shape, dtype=bool)
    threshold = float(np.nanquantile(positive, 1.0 - HOTSPOT_TOP_FRACTION))
    return valid & np.isfinite(severity) & (severity >= threshold) & (severity > 0)


def build_results() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, dict[str, np.ndarray], np.ndarray]:
    profile, study_mask = template_profile()
    province = province_raster(profile)
    scs, _ = read_raster(SOIL_PATH)
    inv = inventory_table()
    with THRESHOLD_PATH.open("r", encoding="utf-8") as f:
        thresholds = yaml.safe_load(f)
    with RESPONSE_PATH.open("r", encoding="utf-8") as f:
        response = yaml.safe_load(f)["effect_size_driven_percent_change_initial"]

    summary_rows: list[dict[str, object]] = []
    audit_rows: list[dict[str, object]] = []
    netc_2024: dict[str, np.ndarray] = {}
    valid_2024: np.ndarray | None = None

    for year in YEARS:
        grass, _ = read_raster(GRASS_DIR / f"mcd12q1_main_lc_type1_grass_fraction_{year}_epsg6933_1km.tif")
        delta, _ = read_raster(DELTA_DIR / f"delta_cgrass_dynamic_fbnpp_proxy_{year}_kgC_m2.tif")
        emission, _ = read_raster(EMISSION_DIR / f"livestock_emissions_total_ar6_{year}_kgCO2e_m2_grass.tif")
        npp, _ = read_raster(NPP_DIR / f"mod17a3hgf_npp_valid_range_{year}_epsg6933_1km.tif")
        domain = study_mask & (province > 0) & np.isfinite(grass) & (grass > 0.05)
        totals = province_total_sheep_units(inv, year)
        grass_weights = np.where(domain & np.isfinite(grass) & (grass > 0), grass, 0.0)
        npp_weights = np.where(domain & np.isfinite(npp) & (npp > 0), grass * npp, 0.0)

        glw4_weights = annual_glw4_sheep_units(inv, province, year)
        glw4, glw4_audit = allocate_by_weights(
            "glw4_allocation",
            glw4_weights,
            province,
            domain,
            totals,
            grass_weights,
        )
        uniform, uniform_audit = allocate_by_weights(
            "uniform_grassland_allocation",
            grass_weights,
            province,
            domain,
            totals,
            grass_weights,
        )
        npp_alloc, npp_audit = allocate_by_weights(
            "npp_forage_suitability_allocation",
            npp_weights,
            province,
            domain,
            totals,
            grass_weights,
        )
        scenarios = {
            "glw4_allocation": glw4,
            "uniform_grassland_allocation": uniform,
            "npp_forage_suitability_allocation": npp_alloc,
        }
        audit_rows.extend({**row, "year": year} for row in [*glw4_audit, *uniform_audit, *npp_audit])

        for scenario, sheep_units in scenarios.items():
            rows, netc = summarize_scenario(
                year,
                scenario,
                sheep_units,
                province,
                domain,
                grass,
                scs,
                delta,
                emission,
                profile,
                thresholds,
                response,
            )
            summary_rows.extend(rows)
            if year == 2024:
                netc_2024[scenario] = netc
                valid_2024 = domain & np.isfinite(netc)

    summary = pd.DataFrame(summary_rows)
    province_rows = summary["province_code"] != 0
    summary["province_netc_rank_most_negative"] = np.nan
    summary.loc[province_rows, "province_netc_rank_most_negative"] = (
        summary.loc[province_rows]
        .groupby(["year", "scenario"])["netc_MtCO2e_yr"]
        .rank(method="first", ascending=True)
    )

    if valid_2024 is None:
        raise RuntimeError("2024 validity mask was not built")

    hotspot_rows = []
    hotspot_masks = {scenario: hotspot_mask(netc, valid_2024) for scenario, netc in netc_2024.items()}
    for a in SCENARIO_LABELS:
        for b in SCENARIO_LABELS:
            ha = hotspot_masks[a]
            hb = hotspot_masks[b]
            union = ha | hb
            valid_pair = valid_2024 & np.isfinite(netc_2024[a]) & np.isfinite(netc_2024[b])
            corr = pd.Series(netc_2024[a][valid_pair]).corr(pd.Series(netc_2024[b][valid_pair]), method="spearman")
            hotspot_rows.append(
                {
                    "year": 2024,
                    "scenario_a": a,
                    "scenario_b": b,
                    "hotspot_definition": f"top {int(HOTSPOT_TOP_FRACTION * 100)}% deficit severity pixels",
                    "jaccard_overlap": float(np.sum(ha & hb) / np.sum(union)) if np.sum(union) else np.nan,
                    "spearman_rank_correlation": float(corr),
                    "scenario_a_hotspot_pixels": int(np.sum(ha)),
                    "scenario_b_hotspot_pixels": int(np.sum(hb)),
                    "overlap_pixels": int(np.sum(ha & hb)),
                }
            )

    return summary, pd.DataFrame(audit_rows), pd.DataFrame(hotspot_rows), netc_2024, valid_2024


def write_tables(summary: pd.DataFrame, audit: pd.DataFrame, hotspot: pd.DataFrame) -> None:
    CHECK_DIR.mkdir(parents=True, exist_ok=True)
    TABLE_DIR.mkdir(parents=True, exist_ok=True)
    summary.to_csv(OUT_PROVINCE, index=False, encoding="utf-8-sig")
    audit.to_csv(OUT_SCENARIOS, index=False, encoding="utf-8-sig")
    hotspot.to_csv(OUT_HOTSPOT, index=False, encoding="utf-8-sig")

    total_2024 = summary[(summary["year"] == 2024) & (summary["province_code"] == 0)].copy()
    hist_mean = (
        summary[summary["province_code"] == 0]
        .groupby("scenario", as_index=False)
        .agg(
            historical_mean_NetC_MtCO2e_yr=("netc_MtCO2e_yr", "mean"),
            historical_mean_deficit_share=("deficit_share", "mean"),
        )
    )
    table = total_2024.merge(hist_mean, on="scenario", how="left")
    table = table[
        [
            "scenario_label",
            "h2_annualized_soc_stock_deficit_MtCO2e_yr",
            "netc_MtCO2e_yr",
            "deficit_share",
            "offset_ratio_h2_h3_to_h1",
            "historical_mean_NetC_MtCO2e_yr",
            "historical_mean_deficit_share",
        ]
    ].rename(
        columns={
            "scenario_label": "allocation_scheme",
            "h2_annualized_soc_stock_deficit_MtCO2e_yr": "2024_H2_annual_MtCO2e_yr",
            "netc_MtCO2e_yr": "2024_NetC_MtCO2e_yr",
            "deficit_share": "2024_deficit_share",
            "offset_ratio_h2_h3_to_h1": "2024_offset_ratio",
        }
    )
    OUT_TABLE.write_text(
        "# Supplementary table: livestock allocation consistency\n\n"
        + markdown_table(table, ".3f")
        + "\n\n## 2024 hotspot overlap\n\n"
        + markdown_table(
            hotspot.pivot(index="scenario_a", columns="scenario_b", values="jaccard_overlap").reset_index(),
            ".3f",
        )
        + "\n",
        encoding="utf-8",
    )


def plot_results(summary: pd.DataFrame, hotspot: pd.DataFrame, netc_2024: dict[str, np.ndarray], valid_2024: np.ndarray) -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update(
        {
            "font.size": 8.5,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "figure.dpi": 160,
        }
    )
    fig, axes = plt.subplots(2, 3, figsize=(12.0, 7.0), constrained_layout=True)
    vmin, vmax = -1.5, 1.5
    for ax, scenario in zip(axes[0], SCENARIO_LABELS):
        arr = np.where(valid_2024, netc_2024[scenario], np.nan)
        shown = ax.imshow(arr, cmap="RdBu", vmin=vmin, vmax=vmax)
        ax.set_title(SCENARIO_LABELS[scenario])
        ax.set_xticks([])
        ax.set_yticks([])
    fig.colorbar(shown, ax=axes[0, :], shrink=0.75, label="NetC (kgCO2e m-2 yr-1)")

    total = summary[(summary["year"] == 2024) & (summary["province_code"] == 0)].set_index("scenario").loc[list(SCENARIO_LABELS)]
    x = np.arange(len(total))
    axes[1, 0].bar(x, total["netc_MtCO2e_yr"], color="#333333")
    axes[1, 0].axhline(0, color="#666666", linewidth=0.8)
    axes[1, 0].set_xticks(x, ["GLW4", "Uniform", "NPP"])
    axes[1, 0].set_title("2024 regional NetC")
    axes[1, 0].set_ylabel("MtCO2e yr-1")

    province = summary[(summary["year"] == 2024) & (summary["province_code"] != 0)]
    pivot = province.pivot(index="province", columns="scenario", values="netc_MtCO2e_yr")[list(SCENARIO_LABELS)]
    order = pivot["glw4_allocation"].sort_values().index
    y = np.arange(len(order))
    for i, scenario in enumerate(SCENARIO_LABELS):
        axes[1, 1].scatter(pivot.loc[order, scenario], y + (i - 1) * 0.13, s=18, label=SCENARIO_LABELS[scenario].split()[0])
    axes[1, 1].axvline(0, color="#666666", linewidth=0.8)
    axes[1, 1].set_yticks(y, order)
    axes[1, 1].set_title("2024 province NetC")
    axes[1, 1].set_xlabel("MtCO2e yr-1")
    axes[1, 1].legend(frameon=False, fontsize=7)

    hm = hotspot.pivot(index="scenario_a", columns="scenario_b", values="jaccard_overlap").loc[list(SCENARIO_LABELS), list(SCENARIO_LABELS)]
    im = axes[1, 2].imshow(hm.to_numpy(dtype=float), vmin=0, vmax=1, cmap="YlGnBu")
    axes[1, 2].set_xticks(np.arange(3), ["GLW4", "Uniform", "NPP"], rotation=25, ha="right")
    axes[1, 2].set_yticks(np.arange(3), ["GLW4", "Uniform", "NPP"])
    axes[1, 2].set_title("Hotspot Jaccard overlap")
    for i in range(3):
        for j in range(3):
            axes[1, 2].text(j, i, f"{hm.iloc[i, j]:.2f}", ha="center", va="center", fontsize=8)
    fig.colorbar(im, ax=axes[1, 2], shrink=0.72)
    fig.suptitle("Livestock spatial-allocation consistency, 2024 topsoil 0-30 cm, 20-yr annualized H2", fontsize=11)
    fig.savefig(OUT_FIG, bbox_inches="tight")
    plt.close(fig)


def write_report(summary: pd.DataFrame, audit: pd.DataFrame, hotspot: pd.DataFrame) -> None:
    total_2024 = summary[(summary["year"] == 2024) & (summary["province_code"] == 0)].set_index("scenario")
    all_negative = bool((total_2024["netc_MtCO2e_yr"] < 0).all())
    all_positive = bool((total_2024["netc_MtCO2e_yr"] > 0).all())
    if all_negative:
        sign_sentence = "stable and negative"
    elif all_positive:
        sign_sentence = "stable and positive"
    else:
        sign_sentence = "not stable"
    max_conservation_error = float(audit["relative_error"].abs().max())
    glw_vs_npp = hotspot[
        (hotspot["scenario_a"] == "glw4_allocation")
        & (hotspot["scenario_b"] == "npp_forage_suitability_allocation")
    ].iloc[0]
    lines = [
        "# Livestock spatial allocation consistency",
        "",
        f"Scope: 2001-2024 topsoil 0-30 cm. NetC uses H2 as an annualized SOC stock deficit with `T_response = {MAIN_RESPONSE_YEAR}` yr, so this sensitivity is consistent with the 2.4 annualization audit.",
        "",
        "## Allocation schemes",
        "",
        "- `glw4_allocation`: current province-animal GLW4 2020 density pattern scaled by annual provincial livestock inventories.",
        "- `uniform_grassland_allocation`: provincial sheep-unit totals distributed proportional to grassland fraction, producing uniform pressure per grassland area within each province.",
        "- `npp_forage_suitability_allocation`: provincial sheep-unit totals distributed proportional to MOD17 NPP times grassland fraction, used as a forage-availability proxy rather than observed grazing locations.",
        "",
        "## 2024 regional diagnostics",
        "",
        "| scheme | H2 annualized MtCO2e yr-1 | NetC MtCO2e yr-1 | deficit share | offset ratio |",
        "|---|---:|---:|---:|---:|",
    ]
    for scenario, row in total_2024.iterrows():
        lines.append(
            f"| {SCENARIO_LABELS[scenario]} | {row['h2_annualized_soc_stock_deficit_MtCO2e_yr']:.1f} | {row['netc_MtCO2e_yr']:.1f} | {row['deficit_share']:.3f} | {row['offset_ratio_h2_h3_to_h1']:.2f} |"
        )
    lines.extend(
        [
            "",
            "## Hotspot consistency",
            "",
            markdown_table(
                hotspot.pivot(index="scenario_a", columns="scenario_b", values="jaccard_overlap").reset_index(),
                ".3f",
            ),
            "",
            "## Acceptance checks",
            "",
            f"- Maximum absolute province conservation error: {max_conservation_error:.6f}.",
            f"- Regional NetC sign across the three schemes is {sign_sentence} in 2024.",
            f"- GLW4 vs NPP-suitability hotspot Jaccard overlap is {glw_vs_npp['jaccard_overlap']:.3f}; Spearman rank correlation is {glw_vs_npp['spearman_rank_correlation']:.3f}.",
            "- If manuscript text discusses exact pixel hotspots, it should remain framed as model-identified risk screening unless the overlap values are high enough for a stronger claim.",
            "",
            "## Manuscript insertion points",
            "",
            "- Methods 2.2: describe the three spatial weight rasters and province-total conservation.",
            "- Methods 2.4: state GLW4 is the main path and uniform/NPP-suitability are structural sensitivity schemes.",
            "- Methods 2.8: list `allocation_scheme` as a structural sensitivity.",
            "- Results 3.2 and Figure 4/Figure 5/Table 3: qualify spatial and province conclusions using this consistency check.",
            "",
            "## Outputs",
            "",
            f"- `{OUT_SCENARIOS.relative_to(ROOT)}`",
            f"- `{OUT_PROVINCE.relative_to(ROOT)}`",
            f"- `{OUT_HOTSPOT.relative_to(ROOT)}`",
            f"- `{OUT_TABLE.relative_to(ROOT)}`",
            f"- `{OUT_FIG.relative_to(ROOT)}`",
            f"- `{OUT_REPORT.relative_to(ROOT)}`",
        ]
    )
    OUT_REPORT.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    summary, audit, hotspot, netc_2024, valid_2024 = build_results()
    write_tables(summary, audit, hotspot)
    plot_results(summary, hotspot, netc_2024, valid_2024)
    write_report(summary, audit, hotspot)
    print(OUT_SCENARIOS)
    print(OUT_PROVINCE)
    print(OUT_HOTSPOT)
    print(OUT_TABLE)
    print(OUT_FIG)
    print(OUT_REPORT)


if __name__ == "__main__":
    main()
