from __future__ import annotations

import os
import sys
from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]

# pyam was installed in a cache directory because pip --target under the Desktop
# project path produced unreadable package directories on this Windows setup.
PYAM_UNPACKED = ROOT / "data_raw" / "iam" / "packages" / "pyam_iamc_unpacked"
IAM_PACKAGES = Path(os.environ.get("PYAM_IAM_PACKAGES", ROOT / ".venv" / "iam_packages"))
sys.path.insert(0, str(PYAM_UNPACKED))
sys.path.insert(1, str(IAM_PACKAGES))

os.environ.setdefault("XDG_DATA_HOME", str(ROOT / ".cache" / "xdg_data"))
os.environ.setdefault("XDG_CONFIG_HOME", str(ROOT / ".cache" / "xdg_config"))

from pyam.iiasa import read_iiasa  # noqa: E402


MAPPING_PATH = ROOT / "outputs" / "checks" / "iam_ar6_ssp_climate_scenario_mapping_selected.csv"
OUT_RAW = ROOT / "data_raw" / "iam" / "ar6_public_selected_priority_variables_regions.csv"
OUT_META = ROOT / "outputs" / "checks" / "iam_ar6_selected_priority_meta.csv"
OUT_SUMMARY = ROOT / "outputs" / "checks" / "iam_ar6_selected_priority_region_variable_summary.csv"

PRIORITY_TIERS = {"primary", "family_adjacent_climate"}

VARIABLES = [
    "Population",
    "GDP|PPP",
    "GDP|MER",
    "Land Cover|Pasture",
    "Agricultural Demand|Livestock",
    "Agricultural Demand|Livestock|Food",
    "Agricultural Demand|Livestock|Other",
    "Agricultural Production|Non-Energy|Livestock",
    "Food Demand|Livestock",
    "Food Energy Supply|Livestock",
    "Emissions|CH4|AFOLU|Agriculture|Livestock",
    "Emissions|CH4|AFOLU|Agriculture|Livestock|Enteric Fermentation",
    "Emissions|CH4|AFOLU|Agriculture|Livestock|Manure Management",
    "Emissions|N2O|AFOLU|Agriculture|Livestock|Manure Management",
    "Emissions|CH4|AFOLU|Agriculture",
    "Emissions|N2O|AFOLU|Agriculture",
    "Emissions|CO2|AFOLU|Land",
]

REGIONS = [
    "China",
    "CHN",
    "R10CHINA+",
    "Countries of centrally-planned Asia; primarily China",
    "R5ASIA",
    "World",
]


def main() -> None:
    mapping = pd.read_csv(MAPPING_PATH)
    priority = mapping[mapping["mapping_tier"].isin(PRIORITY_TIERS)].copy()
    pairs = priority[["model", "scenario"]].drop_duplicates()
    models = sorted(pairs["model"].dropna().astype(str).unique())
    scenarios = sorted(pairs["scenario"].dropna().astype(str).unique())

    print(f"priority model-scenario pairs: {len(pairs)}")
    print(f"models: {len(models)}, scenarios: {len(scenarios)}")

    iam = read_iiasa(
        "ar6-public",
        model=models,
        scenario=scenarios,
        variable=VARIABLES,
        region=REGIONS,
        meta=True,
    )
    data = iam.data.copy()
    data = data.merge(
        priority[
            [
                "target_ssp",
                "mapping_tier",
                "model_family",
                "model",
                "scenario",
                "Category",
                "Ssp_family",
                "warming_2100",
            ]
        ].drop_duplicates(),
        on=["model", "scenario"],
        how="left",
    )
    data.to_csv(OUT_RAW, index=False, encoding="utf-8-sig")

    meta = iam.meta.reset_index() if hasattr(iam, "meta") else pd.DataFrame()
    meta.to_csv(OUT_META, index=False, encoding="utf-8-sig")

    summary = (
        data.groupby(["target_ssp", "mapping_tier", "model_family", "region", "variable"])
        .agg(
            n_models=("model", "nunique"),
            n_scenarios=("scenario", "nunique"),
            n_years=("year", "nunique"),
            min_year=("year", "min"),
            max_year=("year", "max"),
            unit=("unit", lambda x: ";".join(sorted(set(map(str, x))))),
        )
        .reset_index()
    )
    summary.to_csv(OUT_SUMMARY, index=False, encoding="utf-8-sig")

    print(f"rows: {len(data)}")
    print(summary.groupby("region")["n_scenarios"].sum().sort_values(ascending=False).to_string())


if __name__ == "__main__":
    main()
