from __future__ import annotations

import os
from pathlib import Path

import geopandas as gpd
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import rasterio
import rasterio.features
from rasterio.crs import CRS


ROOT = Path(__file__).resolve().parents[1]
ASCII_ROOT = Path(os.environ.get("NETC_ASCII_ROOT", ROOT))
READ_ROOT = ASCII_ROOT if ASCII_ROOT.exists() else ROOT
PROJ_DATA = ROOT / ".python_packages" / "rasterio" / "proj_data"
if PROJ_DATA.exists():
    os.environ.setdefault("PROJ_LIB", str(PROJ_DATA))
    os.environ.setdefault("PROJ_DATA", str(PROJ_DATA))

YEARS = range(2001, 2025)
DEPTH = "topsoil_0_30cm"
RESPONSE_YEARS = [10, 20, 30]
MAIN_RESPONSE_YEAR = 20
C_TO_CO2 = 44.0 / 12.0
NEAR_BALANCE_THRESHOLD_KGCO2E_M2 = 0.01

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

DELTA_DIR = ROOT / "data_processed" / "grass_carbon" / "full_raster_delta_cgrass_proxy"
LOSS_DIR = ROOT / "data_processed" / "grazing_loss" / "historical_empirical"
EMISSION_DIR = ROOT / "data_processed" / "emissions" / "spatial_livestock_emissions"
GRASS_DIR = (
    ROOT
    / "data_interim"
    / "landcover"
    / "mcd12q1_grassland_1km_epsg6933"
    / "main_lc_type1_grass"
    / "fraction"
)
CHECK_DIR = ROOT / "outputs" / "checks"
TABLE_DIR = ROOT / "outputs" / "tables"
FIG_DIR = ROOT / "outputs" / "figures"

OUT_CSV = CHECK_DIR / "h2_soc_stock_annualization_sensitivity.csv"
OUT_TABLE = TABLE_DIR / "supplementary_table_soc_annualization_sensitivity.md"
OUT_REPORT = CHECK_DIR / "h2_soc_stock_annualization_report.md"
OUT_FIG = FIG_DIR / "h2_soc_stock_annualization_sensitivity.png"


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


def summarize_mask(
    year: int,
    response_years: int,
    pcode: int,
    mask: np.ndarray,
    area_m2: np.ndarray,
    h1_kgco2e_m2: np.ndarray,
    h2_stock_kgco2e_m2: np.ndarray,
    h3_kgco2e_m2: np.ndarray,
) -> dict[str, object]:
    h2_annual = h2_stock_kgco2e_m2 / float(response_years)
    netc = h1_kgco2e_m2 - h2_annual - h3_kgco2e_m2
    valid = mask & np.isfinite(area_m2) & np.isfinite(netc)
    deficit = valid & (netc < -NEAR_BALANCE_THRESHOLD_KGCO2E_M2)
    valid_area_m2 = float(np.nansum(area_m2[valid]))
    h1 = float(np.nansum(h1_kgco2e_m2[valid] * area_m2[valid]) / 1e9)
    h2_stock = float(np.nansum(h2_stock_kgco2e_m2[valid] * area_m2[valid]) / 1e9)
    h2_ann = float(np.nansum(h2_annual[valid] * area_m2[valid]) / 1e9)
    h3 = float(np.nansum(h3_kgco2e_m2[valid] * area_m2[valid]) / 1e9)
    netc_total = float(np.nansum(netc[valid] * area_m2[valid]) / 1e9)
    return {
        "year": year,
        "depth": DEPTH,
        "response_years": response_years,
        "is_main_response_path": response_years == MAIN_RESPONSE_YEAR,
        "province_code": pcode,
        "province": PROVINCE_LABELS[pcode],
        "valid_grass_area_km2": valid_area_m2 / 1e6,
        "h1_delta_cgrass_MtCO2e_yr": h1,
        "h2_soc_stock_deficit_MtCO2e": h2_stock,
        "h2_annualized_soc_stock_deficit_MtCO2e_yr": h2_ann,
        "h3_livestock_MtCO2e_yr": h3,
        "netc_MtCO2e_yr": netc_total,
        "deficit_area_km2": float(np.nansum(area_m2[deficit]) / 1e6),
        "deficit_share": float(np.nansum(area_m2[deficit]) / valid_area_m2) if valid_area_m2 > 0 else np.nan,
        "deficit_probability_proxy": float(np.nansum(area_m2[deficit]) / valid_area_m2) if valid_area_m2 > 0 else np.nan,
        "offset_ratio_h2_h3_to_h1": float((h2_ann + h3) / h1) if h1 > 0 else np.nan,
    }


def build_results() -> pd.DataFrame:
    profile, study_mask = template_profile()
    province = province_raster(profile)
    pixel_area_m2 = abs(profile["transform"].a * profile["transform"].e)
    rows: list[dict[str, object]] = []

    for year in YEARS:
        delta, _ = read_raster(DELTA_DIR / f"delta_cgrass_dynamic_fbnpp_proxy_{year}_kgC_m2.tif")
        h2_stock_kgc_m2, _ = read_raster(
            LOSS_DIR / f"cgrazing_loss_{DEPTH}_{year}_empirical_class_mean_kgC_m2.tif"
        )
        h3_kgco2e_m2, _ = read_raster(
            EMISSION_DIR / f"livestock_emissions_total_ar6_{year}_kgCO2e_m2_grass.tif"
        )
        grass, _ = read_raster(
            GRASS_DIR / f"mcd12q1_main_lc_type1_grass_fraction_{year}_epsg6933_1km.tif"
        )
        area_m2 = np.where(np.isfinite(grass) & (grass > 0), grass * pixel_area_m2, np.nan)
        h1_kgco2e_m2 = delta * C_TO_CO2
        h2_stock_kgco2e_m2 = h2_stock_kgc_m2 * C_TO_CO2
        base_valid = study_mask & (province > 0)

        for response_years in RESPONSE_YEARS:
            for pcode in [0, *PROVINCES.keys()]:
                mask = base_valid if pcode == 0 else base_valid & (province == pcode)
                rows.append(
                    summarize_mask(
                        year,
                        response_years,
                        pcode,
                        mask,
                        area_m2,
                        h1_kgco2e_m2,
                        h2_stock_kgco2e_m2,
                        h3_kgco2e_m2,
                    )
                )

    df = pd.DataFrame(rows)
    province_rows = df["province_code"] != 0
    df["province_netc_rank_most_negative"] = np.nan
    df.loc[province_rows, "province_netc_rank_most_negative"] = (
        df.loc[province_rows]
        .groupby(["year", "response_years"])["netc_MtCO2e_yr"]
        .rank(method="first", ascending=True)
    )
    return df


def write_supplementary_table(df: pd.DataFrame) -> None:
    TABLE_DIR.mkdir(parents=True, exist_ok=True)
    rows = []
    for response_years in RESPONSE_YEARS:
        total_2024 = df[
            (df["year"] == 2024) & (df["response_years"] == response_years) & (df["province_code"] == 0)
        ].iloc[0]
        hist_total = df[(df["response_years"] == response_years) & (df["province_code"] == 0)]
        rows.append(
            {
                "T_response_yr": response_years,
                "2024_H2_annual_MtCO2e_yr": total_2024["h2_annualized_soc_stock_deficit_MtCO2e_yr"],
                "2024_NetC_MtCO2e_yr": total_2024["netc_MtCO2e_yr"],
                "2024_deficit_share": total_2024["deficit_share"],
                "2024_offset_ratio": total_2024["offset_ratio_h2_h3_to_h1"],
                "historical_mean_NetC_MtCO2e_yr": hist_total["netc_MtCO2e_yr"].mean(),
                "historical_mean_deficit_share": hist_total["deficit_share"].mean(),
            }
        )
    table = pd.DataFrame(rows)
    OUT_TABLE.write_text(
        "# Supplementary table: SOC annualization response-time sensitivity\n\n"
        + markdown_table(table, ".3f")
        + "\n",
        encoding="utf-8",
    )


def plot_results(df: pd.DataFrame) -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    total = df[df["province_code"] == 0].copy()
    p2024 = df[(df["year"] == 2024) & (df["province_code"] != 0)].copy()
    plt.rcParams.update(
        {
            "font.size": 9,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "figure.dpi": 160,
        }
    )
    fig, axes = plt.subplots(1, 3, figsize=(12.0, 3.8), constrained_layout=True)
    for response_years, group in total.groupby("response_years"):
        group = group.sort_values("year")
        label = f"{response_years} yr"
        axes[0].plot(group["year"], group["netc_MtCO2e_yr"], marker="o", markersize=2.5, label=label)
    axes[0].axhline(0, color="#666666", linewidth=0.8)
    axes[0].set_title("Annualized NetC")
    axes[0].set_ylabel("MtCO2e yr-1")
    axes[0].legend(frameon=False)

    t2024 = total[total["year"] == 2024].sort_values("response_years")
    x = np.arange(len(t2024))
    axes[1].bar(x, t2024["h2_annualized_soc_stock_deficit_MtCO2e_yr"], color="#b44a3c")
    axes[1].set_xticks(x, [f"{int(v)} yr" for v in t2024["response_years"]])
    axes[1].set_title("2024 H2 annualized stock deficit")
    axes[1].set_ylabel("MtCO2e yr-1")

    pivot = p2024.pivot(index="province", columns="response_years", values="netc_MtCO2e_yr")
    province_order = pivot[MAIN_RESPONSE_YEAR].sort_values().index
    y = np.arange(len(province_order))
    for i, response_years in enumerate(RESPONSE_YEARS):
        axes[2].scatter(pivot.loc[province_order, response_years], y + (i - 1) * 0.14, s=22, label=f"{response_years} yr")
    axes[2].axvline(0, color="#666666", linewidth=0.8)
    axes[2].set_yticks(y, province_order)
    axes[2].set_title("2024 province NetC")
    axes[2].set_xlabel("MtCO2e yr-1")
    axes[2].legend(frameon=False, fontsize=7)
    fig.suptitle("SOC stock-deficit annualization sensitivity, topsoil 0-30 cm", fontsize=11)
    fig.savefig(OUT_FIG, bbox_inches="tight")
    plt.close(fig)


def write_report(df: pd.DataFrame) -> None:
    total_2024 = df[(df["year"] == 2024) & (df["province_code"] == 0)].sort_values("response_years")
    main = total_2024[total_2024["response_years"] == MAIN_RESPONSE_YEAR].iloc[0]
    sign_stable = bool((total_2024["netc_MtCO2e_yr"] < 0).all())
    rank_table = (
        df[(df["year"] == 2024) & (df["province_code"] != 0)]
        .pivot(index="province", columns="response_years", values="province_netc_rank_most_negative")
        .sort_values(MAIN_RESPONSE_YEAR)
    )
    lines = [
        "# H2 SOC stock annualization sensitivity",
        "",
        "Scope: historical 2001-2024, topsoil 0-30 cm. This audit treats the Ren et al.-derived grazing SOC response as a stock difference and converts it to an annual account item by dividing by a response time.",
        "",
        "Formula used:",
        "",
        "`SOC_loss_annual = SCS * |R_grazing| * 44/12 / T_response`",
        "",
        f"Main response path for downstream checks: `{MAIN_RESPONSE_YEAR}` yr. Sensitivity paths: `{', '.join(map(str, RESPONSE_YEARS))}` yr.",
        "",
        "## 2024 regional result",
        "",
        "| T_response | H2 annualized MtCO2e yr-1 | NetC MtCO2e yr-1 | deficit share | offset ratio |",
        "|---:|---:|---:|---:|---:|",
    ]
    for row in total_2024.itertuples(index=False):
        lines.append(
            f"| {int(row.response_years)} | {row.h2_annualized_soc_stock_deficit_MtCO2e_yr:.1f} | {row.netc_MtCO2e_yr:.1f} | {row.deficit_share:.3f} | {row.offset_ratio_h2_h3_to_h1:.2f} |"
        )
    lines.extend(
        [
            "",
            "## Province rank, 2024",
            "",
            markdown_table(rank_table.reset_index(), ".0f"),
            "",
            "## Interpretation boundary",
            "",
            f"- NetC sign across 10/20/30 yr response paths is {'stable and negative' if sign_stable else 'not stable'} at the regional 2024 level.",
            f"- Under the main {MAIN_RESPONSE_YEAR}-yr path, 2024 H2 annualized SOC stock deficit is {main['h2_annualized_soc_stock_deficit_MtCO2e_yr']:.1f} MtCO2e yr-1 and NetC is {main['netc_MtCO2e_yr']:.1f} MtCO2e yr-1.",
            "- This is an annualized SOC stock deficit for regional accounting, not a directly observed annual SOC flux.",
            "",
            "## Manuscript insertion points",
            "",
            "- Methods 2.4: define `annualized grazing SOC loss` immediately after the stock-loss equation.",
            "- Methods 2.6: use `SOC_loss_annual` in the NetC equation.",
            "- Methods 2.8: list 10/20/30 yr response-time sensitivity.",
            "- Results 3.2 and Figure 4/Table 3: use the selected annualized H2 path.",
            "",
            "## Outputs",
            "",
            f"- `{OUT_CSV.relative_to(ROOT)}`",
            f"- `{OUT_TABLE.relative_to(ROOT)}`",
            f"- `{OUT_FIG.relative_to(ROOT)}`",
            f"- `{OUT_REPORT.relative_to(ROOT)}`",
        ]
    )
    OUT_REPORT.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    CHECK_DIR.mkdir(parents=True, exist_ok=True)
    df = build_results()
    df.to_csv(OUT_CSV, index=False, encoding="utf-8-sig")
    write_supplementary_table(df)
    plot_results(df)
    write_report(df)
    print(OUT_CSV)
    print(OUT_TABLE)
    print(OUT_FIG)
    print(OUT_REPORT)


if __name__ == "__main__":
    main()
