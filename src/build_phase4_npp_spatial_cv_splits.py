from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
ASCII_ROOT = Path(os.environ.get("NETC_ASCII_ROOT", ROOT))
READ_ROOT = ASCII_ROOT if ASCII_ROOT.exists() else ROOT
OUT_DIR = ROOT / "data_processed" / "model_inputs"
CHECK_DIR = ROOT / "outputs" / "checks"

BLOCK_SIZE_M = 100_000
N_FOLDS = 5
RANDOM_SEED = 20260428


import os
def assign_spatial_folds(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out["spatial_block_x_100km"] = np.floor(out["x_epsg6933_m"] / BLOCK_SIZE_M).astype(int)
    out["spatial_block_y_100km"] = np.floor(out["y_epsg6933_m"] / BLOCK_SIZE_M).astype(int)
    out["spatial_block_id_100km"] = (
        out["spatial_block_x_100km"].astype(str) + "_" + out["spatial_block_y_100km"].astype(str)
    )

    block_counts = out.groupby("spatial_block_id_100km").size().sort_values(ascending=False)
    fold_loads = {fold: 0 for fold in range(N_FOLDS)}
    block_to_fold = {}
    for block_id, count in block_counts.items():
        fold = min(fold_loads, key=fold_loads.get)
        block_to_fold[block_id] = fold
        fold_loads[fold] += int(count)
    out["spatial_cv_fold_100km"] = out["spatial_block_id_100km"].map(block_to_fold).astype(int)
    out["spatial_holdout_role"] = np.where(out["spatial_cv_fold_100km"] == 0, "test", "train")

    rng = np.random.default_rng(RANDOM_SEED)
    random_values = rng.random(len(out))
    out["random_baseline_split"] = np.where(random_values < 0.2, "test", "train")
    return out


def write_summary(df: pd.DataFrame) -> None:
    fold_summary = df.groupby("spatial_cv_fold_100km", as_index=False).agg(
        rows=("sample_id", "size"),
        blocks=("spatial_block_id_100km", "nunique"),
        npp_mean_kgC_m2_yr=("npp_kgC_m2_yr", "mean"),
        precip_gs_mean_mm=("precip_mm_growing_season", "mean"),
        ndvi_gs_mean=("ndvi_growing_mean", "mean"),
    )
    year_fold = df.groupby(["year", "spatial_cv_fold_100km"], as_index=False).size().rename(columns={"size": "rows"})
    block_summary = df.groupby("spatial_block_id_100km", as_index=False).agg(
        rows=("sample_id", "size"),
        fold=("spatial_cv_fold_100km", "first"),
        x_min=("x_epsg6933_m", "min"),
        x_max=("x_epsg6933_m", "max"),
        y_min=("y_epsg6933_m", "min"),
        y_max=("y_epsg6933_m", "max"),
    )
    fold_summary.to_csv(CHECK_DIR / "phase4_npp_spatial_cv_fold_summary.csv", index=False, encoding="utf-8-sig")
    year_fold.to_csv(CHECK_DIR / "phase4_npp_spatial_cv_year_fold_counts.csv", index=False, encoding="utf-8-sig")
    block_summary.to_csv(CHECK_DIR / "phase4_npp_spatial_cv_block_summary.csv", index=False, encoding="utf-8-sig")

    lines = [
        "# Phase 4 NPP spatial cross-validation split",
        "",
        "This file locks the validation design before training any productivity model. The goal is to avoid overstating H1 by letting nearby pixels leak between training and test data.",
        "",
        "## Design",
        "",
        f"- Spatial block size: {BLOCK_SIZE_M / 1000:.0f} km in EPSG:6933 coordinates",
        f"- Folds: {N_FOLDS}",
        "- Fold assignment: greedy block-level balancing by sample count",
        "- Default holdout role: fold 0 is `test`, folds 1-4 are `train`",
        "- Random split column is retained only as an optimistic baseline diagnostic, not as the main validation result",
        "",
        "## Fold Summary",
        "",
        "| fold | rows | blocks | mean NPP kgC m-2 yr-1 | mean growing-season precip mm |",
        "|---:|---:|---:|---:|---:|",
    ]
    for _, row in fold_summary.iterrows():
        lines.append(
            f"| {int(row['spatial_cv_fold_100km'])} | {int(row['rows'])} | {int(row['blocks'])} | {row['npp_mean_kgC_m2_yr']:.4f} | {row['precip_gs_mean_mm']:.2f} |"
        )
    lines.extend(
        [
            "",
            "## Guardrail",
            "",
            "This split prepares model evaluation only. Even a well-validated NPP model still proves only the carbon-gain side; the fixed storyline still requires comparison against grazing soil carbon loss and livestock CH4/N2O emissions.",
        ]
    )
    (CHECK_DIR / "phase4_npp_spatial_cv_split_readme.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    CHECK_DIR.mkdir(parents=True, exist_ok=True)
    src = READ_ROOT / "data_processed" / "model_inputs" / "phase4_npp_model_sample_2001_2024.csv"
    df = pd.read_csv(src)
    split = assign_spatial_folds(df)
    out_path = OUT_DIR / "phase4_npp_model_sample_2001_2024_with_spatial_cv.csv"
    split.to_csv(out_path, index=False, encoding="utf-8-sig")
    write_summary(split)
    print(out_path)
    print(CHECK_DIR / "phase4_npp_spatial_cv_split_readme.md")


if __name__ == "__main__":
    main()
