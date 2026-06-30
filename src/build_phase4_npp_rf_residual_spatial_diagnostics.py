from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pandas as pd
import rasterio
from rasterio.crs import CRS


ROOT = Path(__file__).resolve().parents[1]
ASCII_ROOT = Path(os.environ.get("NETC_ASCII_ROOT", ROOT))
READ_ROOT = ASCII_ROOT if ASCII_ROOT.exists() else ROOT
OUT_DIR = ROOT / "outputs" / "phase4_npp_model" / "residual_spatial_diagnostics"
CHECK_DIR = ROOT / "outputs" / "checks"
PROJ_DATA = ROOT / ".python_packages" / "rasterio" / "proj_data"
if PROJ_DATA.exists():
    os.environ.setdefault("PROJ_LIB", str(PROJ_DATA))
    os.environ.setdefault("PROJ_DATA", str(PROJ_DATA))


def template_profile() -> dict:
    mask = ROOT / "data_interim" / "spatial_base" / "study_area_mask_1km_epsg6933.tif"
    with rasterio.open(mask) as src:
        profile = src.profile.copy()
    profile["crs"] = CRS.from_epsg(6933)
    return profile


def join_predictions() -> pd.DataFrame:
    sample = pd.read_csv(
        READ_ROOT / "data_processed" / "model_inputs" / "phase4_npp_model_sample_2001_2024_with_spatial_cv.csv",
        usecols=[
            "sample_id",
            "year",
            "row",
            "col",
            "x_epsg6933_m",
            "y_epsg6933_m",
            "lon",
            "lat",
            "spatial_block_id_100km",
            "spatial_cv_fold_100km",
            "npp_kgC_m2_yr",
            "precip_mm_growing_season",
            "ndvi_growing_mean",
        ],
    )
    pred = pd.read_csv(READ_ROOT / "outputs" / "phase4_npp_model" / "phase4_npp_rf_spatial_cv_predictions.csv")
    df = pred.merge(
        sample.drop(columns=["year", "spatial_cv_fold_100km"]),
        on="sample_id",
        how="left",
        validate="one_to_one",
    )
    df["abs_residual"] = df["residual_pred_minus_obs"].abs()
    return df


def moran_i_block(block: pd.DataFrame) -> float:
    coords = block["spatial_block_id_100km"].str.split("_", expand=True).astype(int)
    values = block["mean_residual"].to_numpy(dtype=float)
    centered = values - values.mean()
    denom = float(np.sum(centered**2))
    if denom == 0 or len(values) < 3:
        return float("nan")
    coord_to_idx = {(int(x), int(y)): i for i, (x, y) in enumerate(coords.to_numpy())}
    w_sum = 0
    num = 0.0
    for (x, y), i in coord_to_idx.items():
        for dx in [-1, 0, 1]:
            for dy in [-1, 0, 1]:
                if dx == 0 and dy == 0:
                    continue
                j = coord_to_idx.get((x + dx, y + dy))
                if j is None:
                    continue
                w_sum += 1
                num += centered[i] * centered[j]
    if w_sum == 0:
        return float("nan")
    return float((len(values) / w_sum) * (num / denom))


def write_sparse_rasters(df: pd.DataFrame) -> None:
    profile = template_profile()
    height = int(profile["height"])
    width = int(profile["width"])
    sum_arr = np.zeros((height, width), dtype="float64")
    count_arr = np.zeros((height, width), dtype="uint16")
    rows = df["row"].to_numpy(dtype=int)
    cols = df["col"].to_numpy(dtype=int)
    residuals = df["residual_pred_minus_obs"].to_numpy(dtype=float)
    np.add.at(sum_arr, (rows, cols), residuals)
    np.add.at(count_arr, (rows, cols), 1)
    mean_arr = np.divide(sum_arr, count_arr, out=np.full_like(sum_arr, np.nan), where=count_arr > 0).astype("float32")

    out_profile = profile.copy()
    out_profile.update(driver="GTiff", count=1, dtype="float32", nodata=-9999.0, compress="deflate", predictor=2)
    with rasterio.open(OUT_DIR / "phase4_npp_rf_residual_mean_sample_pixels_epsg6933_1km.tif", "w", **out_profile) as dst:
        dst.write(np.where(np.isfinite(mean_arr), mean_arr, -9999.0).astype("float32"), 1)
    count_profile = profile.copy()
    count_profile.update(driver="GTiff", count=1, dtype="uint16", nodata=0, compress="deflate")
    with rasterio.open(OUT_DIR / "phase4_npp_rf_residual_sample_count_epsg6933_1km.tif", "w", **count_profile) as dst:
        dst.write(count_arr, 1)


def write_reports(df: pd.DataFrame) -> None:
    block = df.groupby("spatial_block_id_100km", as_index=False).agg(
        n=("sample_id", "size"),
        mean_residual=("residual_pred_minus_obs", "mean"),
        median_residual=("residual_pred_minus_obs", "median"),
        mean_abs_residual=("abs_residual", "mean"),
        rmse=("residual_pred_minus_obs", lambda x: float(np.sqrt(np.mean(np.square(x))))),
        x_mean=("x_epsg6933_m", "mean"),
        y_mean=("y_epsg6933_m", "mean"),
        lon_mean=("lon", "mean"),
        lat_mean=("lat", "mean"),
        precip_gs_mean_mm=("precip_mm_growing_season", "mean"),
        ndvi_gs_mean=("ndvi_growing_mean", "mean"),
    )
    year = df.groupby("year", as_index=False).agg(
        n=("sample_id", "size"),
        mean_residual=("residual_pred_minus_obs", "mean"),
        mean_abs_residual=("abs_residual", "mean"),
        rmse=("residual_pred_minus_obs", lambda x: float(np.sqrt(np.mean(np.square(x))))),
    )
    fold = df.groupby("spatial_cv_fold_100km", as_index=False).agg(
        n=("sample_id", "size"),
        mean_residual=("residual_pred_minus_obs", "mean"),
        mean_abs_residual=("abs_residual", "mean"),
        rmse=("residual_pred_minus_obs", lambda x: float(np.sqrt(np.mean(np.square(x))))),
    )
    block_sd = block["mean_residual"].std(ddof=0)
    block["mean_residual_z"] = (block["mean_residual"] - block["mean_residual"].mean()) / block_sd if block_sd > 0 else 0.0
    hotspots = block.reindex(block["mean_residual_z"].abs().sort_values(ascending=False).index).head(25)
    moran = moran_i_block(block)

    block.to_csv(OUT_DIR / "phase4_npp_rf_residual_by_100km_block.csv", index=False, encoding="utf-8-sig")
    year.to_csv(OUT_DIR / "phase4_npp_rf_residual_by_year.csv", index=False, encoding="utf-8-sig")
    fold.to_csv(OUT_DIR / "phase4_npp_rf_residual_by_fold.csv", index=False, encoding="utf-8-sig")
    hotspots.to_csv(OUT_DIR / "phase4_npp_rf_residual_spatial_hotspots.csv", index=False, encoding="utf-8-sig")

    overall_rmse = float(np.sqrt(np.mean(np.square(df["residual_pred_minus_obs"]))))
    overall_bias = float(df["residual_pred_minus_obs"].mean())
    lines = [
        "# Phase 4 RF residual spatial diagnostics",
        "",
        "This checks whether the H1 NPP model has spatially structured residuals after 100 km spatial cross-validation. It is a model-diagnostics step, not a NetC result.",
        "",
        "## Overall Residuals",
        "",
        f"- Samples: {len(df):,}",
        f"- Bias, predicted minus observed: {overall_bias:.6f} kgC m-2 yr-1",
        f"- RMSE: {overall_rmse:.6f} kgC m-2 yr-1",
        f"- Mean absolute residual: {float(df['abs_residual'].mean()):.6f} kgC m-2 yr-1",
        "",
        "## Spatial Structure",
        "",
        f"- 100 km blocks: {len(block):,}",
        f"- Block mean residual SD: {float(block['mean_residual'].std()):.6f} kgC m-2 yr-1",
        f"- Approximate queen-adjacency Moran's I on block mean residuals: {moran:.4f}",
        "",
        "## Largest Absolute Block Biases",
        "",
        "| block | n | mean residual | z | lon | lat |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for _, row in hotspots.head(10).iterrows():
        lines.append(
            f"| {row['spatial_block_id_100km']} | {int(row['n'])} | {row['mean_residual']:.5f} | {row['mean_residual_z']:.2f} | {row['lon_mean']:.2f} | {row['lat_mean']:.2f} |"
        )
    lines.extend(
        [
            "",
            "## Outputs",
            "",
            "- `outputs/phase4_npp_model/residual_spatial_diagnostics/phase4_npp_rf_residual_by_100km_block.csv`",
            "- `outputs/phase4_npp_model/residual_spatial_diagnostics/phase4_npp_rf_residual_spatial_hotspots.csv`",
            "- `outputs/phase4_npp_model/residual_spatial_diagnostics/phase4_npp_rf_residual_mean_sample_pixels_epsg6933_1km.tif`",
            "- `outputs/phase4_npp_model/residual_spatial_diagnostics/phase4_npp_rf_residual_sample_count_epsg6933_1km.tif`",
            "",
            "## Guardrail",
            "",
            "If residual hotspots overlap future high grazing pressure or livestock-emission regions, they should be carried into uncertainty propagation. The model still estimates only productivity; net climate benefit requires H2 and H3 offsets.",
        ]
    )
    (OUT_DIR / "phase4_npp_rf_residual_spatial_diagnostics.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    (CHECK_DIR / "phase4_npp_rf_residual_spatial_diagnostics.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    df = join_predictions()
    write_reports(df)
    write_sparse_rasters(df)
    print(OUT_DIR / "phase4_npp_rf_residual_spatial_diagnostics.md")


if __name__ == "__main__":
    main()
