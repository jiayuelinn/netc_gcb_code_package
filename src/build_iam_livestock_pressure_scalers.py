from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
RAW_PATH = ROOT / "data_raw" / "iam" / "ar6_public_selected_priority_variables_regions.csv"
ANNUAL_PATH = ROOT / "data_interim" / "iam" / "iam_ar6_selected_priority_annual_2030_2100.csv"
OUT_DIR = ROOT / "data_interim" / "iam"
CHECK_DIR = ROOT / "outputs" / "checks"

CANDIDATE_PATH = OUT_DIR / "iam_livestock_pressure_scaler_candidates_2030_2100.csv"
SELECTED_PATH = OUT_DIR / "iam_livestock_pressure_scalers_selected_2030_2100.csv"
SUMMARY_PATH = CHECK_DIR / "iam_livestock_pressure_scalers_summary.csv"
GAP_PATH = CHECK_DIR / "iam_livestock_pressure_scalers_missing_or_invalid_baseline.csv"

BASELINE_YEAR = 2020
TARGET_YEARS = set(range(2030, 2101))

REGION_PRIORITY = {
    "China": 1,
    "Countries of centrally-planned Asia; primarily China": 2,
    "World": 3,
}

VARIABLE_ROLE_PRIORITY = {
    "Agricultural Production|Non-Energy|Livestock": ("livestock_activity", 1),
    "Agricultural Demand|Livestock": ("livestock_activity", 2),
    "Food Demand|Livestock": ("livestock_activity", 3),
    "Food Energy Supply|Livestock": ("livestock_activity", 4),
    "Agricultural Demand|Livestock|Food": ("livestock_activity_secondary", 5),
    "Agricultural Demand|Livestock|Other": ("livestock_activity_secondary", 6),
    "Land Cover|Pasture": ("pasture_area", 7),
    "Population": ("socioeconomic_proxy", 8),
    "GDP|PPP": ("socioeconomic_proxy", 9),
    "GDP|MER": ("socioeconomic_proxy", 10),
}

EMISSION_VARIABLES = {
    "Emissions|CH4|AFOLU|Agriculture|Livestock": "livestock_ch4_total",
    "Emissions|CH4|AFOLU|Agriculture|Livestock|Enteric Fermentation": "enteric_ch4",
    "Emissions|CH4|AFOLU|Agriculture|Livestock|Manure Management": "manure_ch4",
    "Emissions|N2O|AFOLU|Agriculture|Livestock|Manure Management": "manure_n2o",
    "Emissions|CH4|AFOLU|Agriculture": "agriculture_ch4",
    "Emissions|N2O|AFOLU|Agriculture": "agriculture_n2o",
    "Emissions|CO2|AFOLU|Land": "afolu_land_co2",
}

GROUP_COLS = [
    "target_ssp",
    "mapping_tier",
    "model_family",
    "model",
    "scenario",
    "region",
    "variable",
    "unit",
]


def baseline_values(raw: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for keys, group in raw.groupby(GROUP_COLS, dropna=False, sort=False):
        group = group.copy()
        group["year"] = pd.to_numeric(group["year"], errors="coerce")
        group["value"] = pd.to_numeric(group["value"], errors="coerce")
        source = (
            group.dropna(subset=["year", "value"])
            .groupby("year", as_index=False)["value"]
            .mean()
            .sort_values("year")
        )
        key_data = dict(zip(GROUP_COLS, keys))
        if source.empty:
            rows.append({**key_data, "baseline_year": BASELINE_YEAR, "baseline_value": np.nan, "baseline_status": "no_source_values"})
            continue
        years = source["year"].astype(int).to_numpy()
        values = source["value"].astype(float).to_numpy()
        if years.min() <= BASELINE_YEAR <= years.max():
            value = float(np.interp(BASELINE_YEAR, years, values))
            status = "original" if BASELINE_YEAR in set(years.tolist()) else "interpolated"
        else:
            value = np.nan
            status = "outside_source_range"
        rows.append({**key_data, "baseline_year": BASELINE_YEAR, "baseline_value": value, "baseline_status": status})
    return pd.DataFrame(rows)


def classify_variable(variable: str) -> tuple[str, int, bool]:
    if variable in VARIABLE_ROLE_PRIORITY:
        role, priority = VARIABLE_ROLE_PRIORITY[variable]
        return role, priority, True
    if variable in EMISSION_VARIABLES:
        return EMISSION_VARIABLES[variable], 50, False
    return "other", 99, False


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    CHECK_DIR.mkdir(parents=True, exist_ok=True)

    raw = pd.read_csv(RAW_PATH)
    annual = pd.read_csv(ANNUAL_PATH)
    annual = annual[annual["year"].astype(int).isin(TARGET_YEARS)].copy()

    base = baseline_values(raw)
    data = annual.merge(base, on=GROUP_COLS, how="left")
    classified = data["variable"].apply(classify_variable)
    data["scaler_role"] = [item[0] for item in classified]
    data["variable_priority"] = [item[1] for item in classified]
    data["eligible_livestock_pressure_driver"] = [item[2] for item in classified]
    data["region_priority"] = data["region"].map(REGION_PRIORITY).fillna(99).astype(int)

    data["baseline_valid"] = data["baseline_value"].notna() & (data["baseline_value"] != 0)
    data["scaler_vs_2020"] = np.where(
        data["baseline_valid"],
        data["value"].astype(float) / data["baseline_value"].astype(float),
        np.nan,
    )
    data["scaler_baseline_year"] = BASELINE_YEAR
    data.to_csv(CANDIDATE_PATH, index=False, encoding="utf-8-sig")

    invalid = data[~data["baseline_valid"]].copy()
    invalid.to_csv(GAP_PATH, index=False, encoding="utf-8-sig")

    eligible = data[
        data["eligible_livestock_pressure_driver"]
        & data["baseline_valid"]
        & data["scaler_vs_2020"].notna()
    ].copy()
    selected = (
        eligible.sort_values(
            [
                "target_ssp",
                "mapping_tier",
                "model_family",
                "model",
                "scenario",
                "year",
                "region_priority",
                "variable_priority",
            ]
        )
        .drop_duplicates(
            subset=["target_ssp", "mapping_tier", "model_family", "model", "scenario", "year"],
            keep="first",
        )
        .copy()
    )
    selected["selection_rule"] = (
        "Choose China before broader regions; within a region choose livestock production/demand before pasture, population, or GDP proxy."
    )
    selected.to_csv(SELECTED_PATH, index=False, encoding="utf-8-sig")

    summary = (
        selected.groupby(["target_ssp", "mapping_tier", "model_family", "region", "variable", "scaler_role"])
        .agg(
            n_models=("model", "nunique"),
            n_scenarios=("scenario", "nunique"),
            n_years=("year", "nunique"),
            min_scaler=("scaler_vs_2020", "min"),
            median_scaler=("scaler_vs_2020", "median"),
            max_scaler=("scaler_vs_2020", "max"),
            n_interpolated_value_rows=("is_interpolated", "sum"),
            n_interpolated_baseline=("baseline_status", lambda x: int((x == "interpolated").sum())),
        )
        .reset_index()
    )
    summary.to_csv(SUMMARY_PATH, index=False, encoding="utf-8-sig")

    print(f"candidate rows: {len(data)}")
    print(f"selected livestock-pressure rows: {len(selected)}")
    print("selected by target SSP:")
    print(selected.groupby("target_ssp")["scenario"].nunique().to_string())
    print("selected variable roles:")
    print(selected["scaler_role"].value_counts().to_string())


if __name__ == "__main__":
    main()
