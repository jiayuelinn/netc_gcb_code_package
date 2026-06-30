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

YEAR = 2024
C_TO_CO2 = 44.0 / 12.0
NODATA = -9999.0
NEAR_BALANCE_THRESHOLD_KGCO2E_M2 = 0.01

PROVINCES = {
    150000: "Nei Mongol",
    620000: "Gansu",
    630000: "Qinghai",
    650000: "Xinjiang Uygur",
}
PROVINCE_LABELS = {
    0: "All",
    150000: "Inner Mongolia",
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

LIVESTOCK_DIR = ROOT / "data_processed" / "livestock"
SOIL_PATH = (
    ROOT
    / "data_processed"
    / "soil"
    / "soilgrids_depth_aggregates_1km_epsg6933"
    / "scs_derived"
    / "scs_soc_bdod_derived_0_30cm_mean_epsg6933_1km.tif"
)
GRASS_PATH = (
    ROOT
    / "data_interim"
    / "landcover"
    / "mcd12q1_grassland_1km_epsg6933"
    / "main_lc_type1_grass"
    / "fraction"
    / f"mcd12q1_main_lc_type1_grass_fraction_{YEAR}_epsg6933_1km.tif"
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
THRESHOLD_PATH = ROOT / "config_grazing_intensity_thresholds.yml"
RESPONSE_PATH = ROOT / "config_grazing_response.yml"
CHECK_DIR = ROOT / "outputs" / "checks"
FIG_DIR = ROOT / "outputs" / "figures"
OUT_CSV = CHECK_DIR / "h2_spatial_allocation_sensitivity.csv"
OUT_REPORT = CHECK_DIR / "h2_spatial_allocation_sensitivity_report.md"
OUT_FIG = FIG_DIR / "h2_spatial_allocation_sensitivity.png"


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


def inventory_totals_2024() -> dict[tuple[int, str], float]:
    inv = pd.read_csv(READ_ROOT / "data_processed" / "livestock" / "livestock_inventory_province_2001_2024_interim.csv")
    inv = inv[(inv["year"] == YEAR) & inv["variable"].isin(VARIABLE_BY_ANIMAL.values())].copy()
    inv["animal"] = inv["variable"].map({v: k for k, v in VARIABLE_BY_ANIMAL.items()})
    inv["heads"] = inv["value"].astype(float) * 10000.0
    return {
        (int(row.province_code), str(row.animal)): float(row.heads)
        for row in inv.itertuples(index=False)
    }


def baseline_sheep_units_2024(province: np.ndarray) -> np.ndarray:
    inv = pd.read_csv(READ_ROOT / "data_processed" / "livestock" / "livestock_inventory_province_2001_2024_interim.csv")
    base = inv[(inv["year"] == 2020) & inv["variable"].isin(VARIABLE_BY_ANIMAL.values())].copy()
    current = inv[(inv["year"] == YEAR) & inv["variable"].isin(VARIABLE_BY_ANIMAL.values())].copy()
    base["animal"] = base["variable"].map({v: k for k, v in VARIABLE_BY_ANIMAL.items()})
    current["animal"] = current["variable"].map({v: k for k, v in VARIABLE_BY_ANIMAL.items()})
    base_heads = {(int(r.province_code), str(r.animal)): float(r.value) for r in base.itertuples(index=False)}
    current_heads = {(int(r.province_code), str(r.animal)): float(r.value) for r in current.itertuples(index=False)}

    out = np.zeros(province.shape, dtype="float64")
    for animal in VARIABLE_BY_ANIMAL:
        heads_2020, _ = read_raster(LIVESTOCK_DIR / f"livestock_heads_{animal}_2020_glw_downscaled.tif")
        for pcode in PROVINCES:
            scale = current_heads[(pcode, animal)] / base_heads[(pcode, animal)]
            out[province == pcode] += heads_2020[province == pcode] * scale * SHEEP_UNIT_PER_HEAD[animal]
    return out


def province_total_sheep_units() -> dict[int, float]:
    totals = inventory_totals_2024()
    out = {}
    for pcode in PROVINCES:
        out[pcode] = sum(totals[(pcode, animal)] * SHEEP_UNIT_PER_HEAD[animal] for animal in VARIABLE_BY_ANIMAL)
    return out


def allocate_by_weights(
    weights: np.ndarray,
    province: np.ndarray,
    domain: np.ndarray,
    totals: dict[int, float],
    fallback_weights: np.ndarray,
) -> np.ndarray:
    out = np.zeros(province.shape, dtype="float64")
    for pcode, total in totals.items():
        mask = domain & (province == pcode)
        w = np.where(mask & np.isfinite(weights) & (weights > 0), weights, 0.0)
        if float(np.nansum(w)) <= 0:
            w = np.where(mask & np.isfinite(fallback_weights) & (fallback_weights > 0), fallback_weights, 0.0)
        wsum = float(np.nansum(w))
        if wsum > 0:
            out[mask] = total * w[mask] / wsum
    return out


def classify_intensity(intensity: np.ndarray, thresholds: dict) -> np.ndarray:
    light_max = float(thresholds["thresholds"]["light"]["max"])
    moderate_max = float(thresholds["thresholds"]["moderate"]["max"])
    out = np.zeros(intensity.shape, dtype="uint8")
    valid = np.isfinite(intensity) & (intensity > 0)
    out[valid & (intensity <= light_max)] = 1
    out[valid & (intensity > light_max) & (intensity <= moderate_max)] = 2
    out[valid & (intensity > moderate_max)] = 3
    return out


def h2_loss_from_intensity(intensity: np.ndarray, scs: np.ndarray, domain: np.ndarray, thresholds: dict, response: dict) -> np.ndarray:
    classes = classify_intensity(intensity, thresholds)
    loss = np.full(intensity.shape, np.nan, dtype="float64")
    for class_id, class_name in CLASS_NAMES.items():
        pct = float(response["topsoil_0_30cm"][class_name]["weighted_mean_percent_change"])
        mask = domain & (classes == class_id) & np.isfinite(scs)
        loss[mask] = scs[mask] * max(0.0, -pct / 100.0)
    return loss


def safe_intensity(sheep_units: np.ndarray, grass: np.ndarray, domain: np.ndarray) -> np.ndarray:
    out = np.full(sheep_units.shape, np.nan, dtype="float64")
    valid = domain & np.isfinite(sheep_units) & np.isfinite(grass) & (grass > 0)
    np.divide(sheep_units, grass, out=out, where=valid)
    return out


def summarize(
    scenario: str,
    scenario_label: str,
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
) -> list[dict[str, object]]:
    area_m2 = grass * abs(profile["transform"].a * profile["transform"].e)
    intensity = safe_intensity(sheep_units, grass, domain)
    h2_loss_kgc_m2 = h2_loss_from_intensity(intensity, scs, domain, thresholds, response)
    h1_kgco2e_m2 = delta * C_TO_CO2
    h2_kgco2e_m2 = h2_loss_kgc_m2 * C_TO_CO2
    valid = domain & np.isfinite(area_m2) & np.isfinite(h1_kgco2e_m2) & np.isfinite(h2_kgco2e_m2) & np.isfinite(emission)
    netc = np.full(domain.shape, np.nan, dtype="float64")
    netc[valid] = h1_kgco2e_m2[valid] - h2_kgco2e_m2[valid] - emission[valid]
    deficit = valid & (netc < -NEAR_BALANCE_THRESHOLD_KGCO2E_M2)

    rows: list[dict[str, object]] = []
    for pcode in [0, *PROVINCES.keys()]:
        mask = valid if pcode == 0 else valid & (province == pcode)
        if not np.any(mask):
            continue
        deficit_mask = deficit if pcode == 0 else deficit & (province == pcode)
        total_area = float(np.nansum(area_m2[mask]) / 1e6)
        h1_total = float(np.nansum(h1_kgco2e_m2[mask] * area_m2[mask]) / 1e9)
        h2_total = float(np.nansum(h2_kgco2e_m2[mask] * area_m2[mask]) / 1e9)
        h3_total = float(np.nansum(emission[mask] * area_m2[mask]) / 1e9)
        netc_total = float(np.nansum(netc[mask] * area_m2[mask]) / 1e9)
        rows.append(
            {
                "year": YEAR,
                "scenario": scenario,
                "scenario_label": scenario_label,
                "province_code": pcode,
                "province": PROVINCE_LABELS[pcode],
                "valid_grass_area_km2": total_area,
                "total_sheep_units": float(np.nansum(sheep_units[mask])),
                "mean_intensity_su_km2": float(np.nanmean(intensity[mask])),
                "p95_intensity_su_km2": float(np.nanpercentile(intensity[mask], 95)),
                "h1_delta_cgrass_MtCO2e": h1_total,
                "h2_grazing_loss_MtCO2e": h2_total,
                "h3_livestock_MtCO2e": h3_total,
                "netc_MtCO2e": netc_total,
                "deficit_area_km2": float(np.nansum(area_m2[deficit_mask]) / 1e6),
                "deficit_share": float(np.nansum(area_m2[deficit_mask]) / np.nansum(area_m2[mask])),
                "offset_ratio_h2_h3_to_h1": float((h2_total + h3_total) / h1_total) if h1_total > 0 else np.nan,
            }
        )
    return rows


def build_scenarios(province: np.ndarray, domain: np.ndarray, grass: np.ndarray) -> dict[str, tuple[str, np.ndarray]]:
    totals = province_total_sheep_units()
    baseline = baseline_sheep_units_2024(province)
    pixel_weights = np.where(domain, 1.0, 0.0)
    grass_weights = np.where(domain & np.isfinite(grass) & (grass > 0), grass, 0.0)

    intensity = safe_intensity(baseline, grass, domain)
    capped_weight = np.zeros(baseline.shape, dtype="float64")
    for pcode in PROVINCES:
        mask = domain & (province == pcode) & np.isfinite(intensity) & (intensity > 0)
        cap = float(np.nanpercentile(intensity[mask], 95))
        capped_intensity = np.minimum(intensity, cap)
        capped_weight[province == pcode] = np.where(
            mask[province == pcode],
            capped_intensity[province == pcode] * grass[province == pcode],
            0.0,
        )

    return {
        "baseline_glw2020_scaled": ("Baseline GLW4 2020 weights scaled to 2024 inventories", baseline),
        "uniform_pixel": ("Uniform allocation across valid grassland pixels within each province", allocate_by_weights(pixel_weights, province, domain, totals, grass_weights)),
        "glw_p95_capped": ("GLW4 allocation after province-level P95 intensity capping and redistribution", allocate_by_weights(capped_weight, province, domain, totals, grass_weights)),
        "grass_area_weighted": ("Allocation proportional to grassland fraction within each province", allocate_by_weights(grass_weights, province, domain, totals, grass_weights)),
    }


def plot_results(df: pd.DataFrame) -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    total = df[df["province_code"] == 0].copy()
    province = df[df["province_code"] != 0].copy()

    scenario_order = [
        "baseline_glw2020_scaled",
        "uniform_pixel",
        "glw_p95_capped",
        "grass_area_weighted",
    ]
    labels = ["Baseline", "Uniform\npixel", "P95\ncapped", "Grass-area\nweighted"]
    total = total.set_index("scenario").loc[scenario_order].reset_index()

    plt.rcParams.update({
        "font.size": 9,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "figure.dpi": 160,
    })
    fig, axes = plt.subplots(2, 2, figsize=(9.0, 6.4), constrained_layout=True)
    x = np.arange(len(scenario_order))

    axes[0, 0].bar(x, total["netc_MtCO2e"], color="#333333")
    axes[0, 0].axhline(0, color="#666666", linewidth=0.8)
    axes[0, 0].set_title("2024 NetC")
    axes[0, 0].set_ylabel("MtCO2e yr-1")
    axes[0, 0].set_xticks(x, labels)

    axes[0, 1].bar(x, total["h2_grazing_loss_MtCO2e"], color="#b44a3c")
    axes[0, 1].set_title("H2 grazing SOC loss")
    axes[0, 1].set_ylabel("MtCO2e yr-1")
    axes[0, 1].set_xticks(x, labels)

    axes[1, 0].bar(x, total["deficit_share"] * 100.0, color="#4b7f83")
    axes[1, 0].set_title("Carbon-deficit area share")
    axes[1, 0].set_ylabel("% of valid grassland area")
    axes[1, 0].set_xticks(x, labels)

    pivot = province.pivot(index="province", columns="scenario", values="netc_MtCO2e")[scenario_order]
    province_order = pivot["baseline_glw2020_scaled"].sort_values().index
    y = np.arange(len(province_order))
    for i, scenario in enumerate(scenario_order):
        axes[1, 1].scatter(pivot.loc[province_order, scenario], y + (i - 1.5) * 0.12, s=18, label=labels[i].replace("\n", " "))
    axes[1, 1].axvline(0, color="#666666", linewidth=0.8)
    axes[1, 1].set_yticks(y, province_order)
    axes[1, 1].set_title("Province NetC ranking")
    axes[1, 1].set_xlabel("MtCO2e yr-1")
    axes[1, 1].legend(frameon=False, fontsize=7)

    fig.suptitle("H2 spatial-allocation sensitivity, 2024 topsoil 0-30 cm", fontsize=11)
    fig.savefig(OUT_FIG, bbox_inches="tight")
    plt.close(fig)


def write_report(df: pd.DataFrame) -> None:
    total = df[df["province_code"] == 0].set_index("scenario")
    base = total.loc["baseline_glw2020_scaled"]
    lines = [
        "# H2 spatial allocation sensitivity",
        "",
        "Scope: 2024 topsoil 0-30 cm. H1, H3, SCS, Ren et al. class response, grass mask, and province inventories are held fixed; only within-province livestock spatial allocation changes.",
        "",
        "## Scenarios",
        "",
        "- `baseline_glw2020_scaled`: current GLW4 2020 animal-density weights scaled to 2024 province inventories.",
        "- `uniform_pixel`: province livestock totals are distributed equally across valid grassland pixels.",
        "- `glw_p95_capped`: baseline GLW4 intensity is capped at province-level P95, then redistributed to conserve province totals.",
        "- `grass_area_weighted`: province livestock totals are distributed proportional to grassland fraction, yielding nearly uniform pressure per grassland km2 within province.",
        "",
        "## Main diagnostics",
        "",
        "| scenario | NetC MtCO2e | H2 MtCO2e | deficit share | offset ratio | NetC change vs baseline |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for scenario, row in total.iterrows():
        lines.append(
            f"| {scenario} | {row['netc_MtCO2e']:.1f} | {row['h2_grazing_loss_MtCO2e']:.1f} | {row['deficit_share']:.3f} | {row['offset_ratio_h2_h3_to_h1']:.2f} | {row['netc_MtCO2e'] - base['netc_MtCO2e']:+.1f} |"
        )
    all_negative = bool((total["netc_MtCO2e"] < 0).all())
    lines.extend(
        [
            "",
            "## Interpretation guardrail",
            "",
            f"- NetC sign is {'unchanged and negative in all scenarios' if all_negative else 'not stable across all scenarios'} under this 2024 topsoil test.",
            "- Magnitudes remain allocation-dependent, so province ranking and exact H2 totals should be framed as scenario-sensitive.",
            "- This script does not change the baseline product; it creates a sensitivity audit for manuscript qualification.",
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
    profile, study_mask = template_profile()
    province = province_raster(profile)
    grass, _ = read_raster(GRASS_PATH)
    scs, _ = read_raster(SOIL_PATH)
    delta, _ = read_raster(DELTA_PATH)
    emission, _ = read_raster(EMISSION_PATH)
    domain = study_mask & (province > 0) & np.isfinite(grass) & (grass > 0.05)
    with THRESHOLD_PATH.open("r", encoding="utf-8") as f:
        thresholds = yaml.safe_load(f)
    with RESPONSE_PATH.open("r", encoding="utf-8") as f:
        response = yaml.safe_load(f)["effect_size_driven_percent_change_initial"]

    scenarios = build_scenarios(province, domain, grass)
    rows: list[dict[str, object]] = []
    for scenario, (label, sheep_units) in scenarios.items():
        rows.extend(
            summarize(
                scenario,
                label,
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
        )
    df = pd.DataFrame(rows)
    province_rows = df["province_code"] != 0
    df["province_netc_rank_most_negative"] = np.nan
    df.loc[province_rows, "province_netc_rank_most_negative"] = (
        df.loc[province_rows]
        .groupby("scenario")["netc_MtCO2e"]
        .rank(method="first", ascending=True)
    )
    df.to_csv(OUT_CSV, index=False, encoding="utf-8-sig")
    plot_results(df)
    write_report(df)
    print(OUT_CSV)
    print(OUT_FIG)
    print(OUT_REPORT)


if __name__ == "__main__":
    main()
