from __future__ import annotations

from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
META_PATH = ROOT / "outputs" / "checks" / "iam_ar6_target_probe_meta.csv"
DATA_PATH = ROOT / "data_raw" / "iam" / "ar6_public_target_iam_variable_probe_world.csv"
OUT_DIR = ROOT / "outputs" / "checks"


TARGETS = {
    "ssp126": {
        "ssp_family": "1",
        "core_categories": {"C3", "C4"},
        "adjacent_categories": {"C2", "C5"},
        "warming_min": 1.3,
        "warming_max": 2.3,
        "logic": "SSP1 socioeconomics with AR6 C3-C4 or 1.3-2.3 degC 2100 warming; C2/C5 retained as adjacent sensitivity.",
    },
    "ssp245": {
        "ssp_family": "2",
        "core_categories": {"C5", "C6"},
        "adjacent_categories": {"C4", "C7"},
        "warming_min": 2.0,
        "warming_max": 3.2,
        "logic": "SSP2 socioeconomics with AR6 C5-C6 or 2.0-3.2 degC 2100 warming; C4/C7 retained as adjacent sensitivity.",
    },
    "ssp370": {
        "ssp_family": "3",
        "core_categories": {"C7"},
        "adjacent_categories": {"C6", "C8"},
        "warming_min": 3.0,
        "warming_max": 4.2,
        "logic": "SSP3 socioeconomics with AR6 C7 or 3.0-4.2 degC 2100 warming; C6/C8 retained as adjacent sensitivity.",
    },
    "ssp585": {
        "ssp_family": "5",
        "core_categories": {"C8", "C7"},
        "adjacent_categories": {"C6"},
        "warming_min": 3.5,
        "warming_max": 6.0,
        "logic": "SSP5 socioeconomics with high-end AR6 C7-C8 or >=3.5 degC 2100 warming; C6 retained as adjacent sensitivity.",
    },
}


VARIABLE_GROUPS = {
    "population": {"Population"},
    "gdp": {"GDP|PPP", "GDP|MER"},
    "pasture": {"Land Cover|Pasture"},
    "livestock_activity": {
        "Agricultural Demand|Livestock",
        "Agricultural Demand|Livestock|Food",
        "Agricultural Demand|Livestock|Other",
        "Agricultural Production|Non-Energy|Livestock",
        "Food Demand|Livestock",
        "Food Energy Supply|Livestock",
    },
    "livestock_emissions": {
        "Emissions|CH4|AFOLU|Agriculture|Livestock",
        "Emissions|CH4|AFOLU|Agriculture|Livestock|Enteric Fermentation",
        "Emissions|CH4|AFOLU|Agriculture|Livestock|Manure Management",
        "Emissions|N2O|AFOLU|Agriculture|Livestock|Manure Management",
    },
    "agriculture_emissions": {
        "Emissions|CH4|AFOLU|Agriculture",
        "Emissions|N2O|AFOLU|Agriculture",
    },
    "afolu_land": {
        "Emissions|CO2|AFOLU|Land",
    },
}


def normalize_ssp_family(value: object) -> str:
    if pd.isna(value):
        return ""
    text = str(value).strip()
    if text.endswith(".0"):
        text = text[:-2]
    return text


def to_float(value: object) -> float | None:
    try:
        if pd.isna(value):
            return None
        return float(value)
    except (TypeError, ValueError):
        return None


def classify(target: dict, row: pd.Series) -> tuple[str, str]:
    family_match = row["ssp_family_norm"] == target["ssp_family"]
    category = row.get("Category", "")
    warming = row.get("warming_2100")
    core_category = category in target["core_categories"]
    adjacent_category = category in target["adjacent_categories"]
    warming_match = (
        warming is not None
        and target["warming_min"] <= warming <= target["warming_max"]
    )

    if family_match and (core_category or warming_match):
        return "primary", "same SSP family and matching AR6 warming class"
    if family_match and adjacent_category:
        return "family_adjacent_climate", "same SSP family and adjacent AR6 warming class"
    if family_match:
        return "family_only", "same SSP family but climate class is outside target range"
    if core_category and warming_match:
        return "climate_analog", "different/missing SSP family but matching AR6 warming class"
    if adjacent_category:
        return "adjacent_climate", "different/missing SSP family and adjacent AR6 warming class"
    return "not_selected", "outside SSP family and warming-class rule"


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    meta = pd.read_csv(META_PATH)
    data = pd.read_csv(DATA_PATH)

    scenario_vars = (
        data.groupby(["model_family", "model", "scenario"])["variable"]
        .agg(lambda x: set(x.dropna().astype(str)))
        .reset_index(name="variables_available")
    )
    for group, variables in VARIABLE_GROUPS.items():
        scenario_vars[f"has_{group}"] = scenario_vars["variables_available"].apply(
            lambda values, variables=variables: bool(values & variables)
        )
    scenario_vars["n_variables_available"] = scenario_vars["variables_available"].apply(len)
    scenario_vars["variables_available"] = scenario_vars["variables_available"].apply(
        lambda values: ";".join(sorted(values))
    )

    keep_cols = [
        "model",
        "scenario",
        "version",
        "Ssp_family",
        "Category",
        "Category_name",
        "Category_subset",
        "Category_FaIRv1.6.2",
        "Median warming in 2100 (FaIRv1.6.2)",
        "Median warming in 2100 (MAGICCv7.5.3)",
        "Median peak warming (FaIRv1.6.2)",
        "Policy_category",
        "Policy_category_name",
        "IMP_marker",
        "Scenario_scope",
        "Regional_scope",
        "Sectoral_scope",
        "Vetting_historical",
        "Vetting_future",
        "Time horizon",
    ]
    keep_cols = [col for col in keep_cols if col in meta.columns]
    meta = meta[keep_cols].drop_duplicates(subset=["model", "scenario"])
    meta["ssp_family_norm"] = meta.get("Ssp_family", "").apply(normalize_ssp_family)
    meta["warming_2100"] = meta.get("Median warming in 2100 (FaIRv1.6.2)", pd.Series([None] * len(meta))).apply(to_float)
    magicc = meta.get("Median warming in 2100 (MAGICCv7.5.3)", pd.Series([None] * len(meta))).apply(to_float)
    meta["warming_2100"] = meta["warming_2100"].where(meta["warming_2100"].notna(), magicc)

    base = scenario_vars.merge(meta, on=["model", "scenario"], how="left")

    rows = []
    for target_name, target in TARGETS.items():
        temp = base.copy()
        temp["target_ssp"] = target_name
        temp["mapping_rule"] = target["logic"]
        classified = temp.apply(lambda row: classify(target, row), axis=1)
        temp["mapping_tier"] = [item[0] for item in classified]
        temp["mapping_reason"] = [item[1] for item in classified]
        rows.append(temp)
    mapping = pd.concat(rows, ignore_index=True)
    mapping.to_csv(
        OUT_DIR / "iam_ar6_ssp_climate_scenario_mapping_all_tiers.csv",
        index=False,
        encoding="utf-8-sig",
    )

    selected = mapping[mapping["mapping_tier"] != "not_selected"].copy()
    selected.to_csv(
        OUT_DIR / "iam_ar6_ssp_climate_scenario_mapping_selected.csv",
        index=False,
        encoding="utf-8-sig",
    )

    summary = (
        selected.groupby(["target_ssp", "mapping_tier", "model_family"])
        .agg(
            n_models=("model", "nunique"),
            n_scenarios=("scenario", "nunique"),
            n_with_population=("has_population", "sum"),
            n_with_gdp=("has_gdp", "sum"),
            n_with_pasture=("has_pasture", "sum"),
            n_with_livestock_activity=("has_livestock_activity", "sum"),
            n_with_livestock_emissions=("has_livestock_emissions", "sum"),
            n_with_agriculture_emissions=("has_agriculture_emissions", "sum"),
            n_with_afolu_land=("has_afolu_land", "sum"),
        )
        .reset_index()
    )
    summary.to_csv(
        OUT_DIR / "iam_ar6_ssp_climate_scenario_mapping_summary.csv",
        index=False,
        encoding="utf-8-sig",
    )

    rule_rows = [
        {
            "target_ssp": name,
            "ssp_family": target["ssp_family"],
            "core_categories": ";".join(sorted(target["core_categories"])),
            "adjacent_categories": ";".join(sorted(target["adjacent_categories"])),
            "warming_min": target["warming_min"],
            "warming_max": target["warming_max"],
            "logic": target["logic"],
        }
        for name, target in TARGETS.items()
    ]
    pd.DataFrame(rule_rows).to_csv(
        OUT_DIR / "iam_ar6_ssp_climate_mapping_rules.csv",
        index=False,
        encoding="utf-8-sig",
    )

    print("selected rows:", len(selected))
    print(summary.groupby("target_ssp")["n_scenarios"].sum().to_string())


if __name__ == "__main__":
    main()
