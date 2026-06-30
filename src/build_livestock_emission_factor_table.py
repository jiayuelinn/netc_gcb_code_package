"""
Build an interim livestock emission factor table from extracted guideline text.

Main source:
- China 2025 Provincial GHG Inventory Guidelines, Chapter 4.

Sensitivity / international comparability source:
- IPCC 2019 Refinement, Volume 4, Chapter 10.

The table keeps feeding-system and animal-stage detail whenever the guideline
provides it. Later activity-data processing must decide how to aggregate these
factors when only total province-level livestock inventories are available.
"""

from __future__ import annotations

import csv
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "data_processed" / "emission_factors"
CHECK_DIR = ROOT / "outputs" / "checks"


def add_row(
    rows: list[dict],
    source: str,
    table: str,
    process: str,
    gas: str,
    animal: str,
    value: float | None,
    unit: str,
    feeding_system: str = "all",
    stage: str = "all",
    region: str = "China",
    scope: str = "main",
    note: str = "",
) -> None:
    rows.append(
        {
            "source": source,
            "source_table": table,
            "region": region,
            "process": process,
            "gas": gas,
            "animal": animal,
            "feeding_system": feeding_system,
            "stage": stage,
            "emission_factor": "" if value is None else value,
            "unit": unit,
            "analysis_scope": scope,
            "note": note,
        }
    )


def add_china_enteric(rows: list[dict]) -> None:
    source = "China 2025 Provincial GHG Inventory Guidelines"
    table = "Table 4.2"
    unit = "kg CH4 head-1 yr-1"
    data = {
        "dairy_cattle": {
            "intensive": {"breeding_female": 132.6, "young": 23.2, "other": 64.4},
            "household": {"breeding_female": 131.0, "young": 26.0, "other": 82.0},
            "grazing": {"breeding_female": 130.2, "young": 18.6, "other": 87.4},
        },
        "beef_cattle": {
            "intensive": {"breeding_female": 83.9, "young": 29.2, "other": 112.4},
            "household": {"breeding_female": 89.8, "young": 26.5, "other": 122.9},
            "grazing": {"breeding_female": 96.0, "young": 29.3, "other": 96.4},
        },
        "buffalo": {
            "intensive": {"breeding_female": 97.5, "young": 28.7, "other": 110.6},
            "household": {"breeding_female": 98.0, "young": 27.5, "other": 121.6},
        },
        "sheep": {
            "intensive": {"breeding_female": 16.4, "young": 8.4},
            "household": {"breeding_female": 15.2, "young": 8.2},
            "grazing": {"breeding_female": 12.3, "young": 7.6},
        },
        "goat": {
            "intensive": {"breeding_female": 15.5, "young": 7.0},
            "household": {"breeding_female": 12.2, "young": 6.4},
            "grazing": {"breeding_female": 12.3, "young": 6.5},
        },
    }
    for animal, systems in data.items():
        for system, stages in systems.items():
            for stage, value in stages.items():
                add_row(
                    rows,
                    source,
                    table,
                    "enteric_fermentation",
                    "CH4",
                    animal,
                    value,
                    unit,
                    feeding_system=system,
                    stage=stage,
                    region="China",
                    scope="main" if animal in {"beef_cattle", "sheep", "goat"} else "optional",
                )

    for animal, value in {
        "pig": 1.5,
        "yak": 30.0,
        "horse": 18.0,
        "donkey_mule": 10.0,
        "camel": 46.0,
    }.items():
        add_row(
            rows,
            source,
            "Table 4.3",
            "enteric_fermentation",
            "CH4",
            animal,
            value,
            unit,
            region="China",
            scope="optional",
        )


def add_china_manure_ch4(rows: list[dict]) -> None:
    source = "China 2025 Provincial GHG Inventory Guidelines"
    table = "Table 4.8"
    unit = "kg CH4 head-1 yr-1"
    region = "China Northwest"
    data = {
        "intensive": {
            "dairy_cattle": {"breeding_female": 18.25, "young": 3.20, "other": 8.57},
            "beef_cattle": {"breeding_female": 6.73, "young": 2.06, "other": 8.19},
            "sheep": {"breeding_female": 0.88, "young": 0.60},
            "goat": {"breeding_female": 0.47, "young": 0.23},
            "pig": {"breeding_female": 14.29, "young": 9.32},
        },
        "household": {
            "dairy_cattle": {"breeding_female": 8.29, "young": 1.32, "other": 4.05},
            "beef_cattle": {"breeding_female": 2.79, "young": 0.57, "other": 3.07},
            "buffalo": {"breeding_female": 4.08, "young": 1.12, "other": 5.14},
            "sheep": {"breeding_female": 0.43, "young": 0.29},
            "goat": {"breeding_female": 0.64, "young": 0.31},
            "pig": {"breeding_female": 5.11, "young": 4.22},
        },
        "grazing": {
            "dairy_cattle": {"breeding_female": 1.53, "young": 0.19, "other": 1.27},
            "beef_cattle": {"breeding_female": 0.60, "young": 0.17, "other": 0.62},
            "sheep": {"breeding_female": 0.11, "young": 0.08},
            "goat": {"breeding_female": 0.06, "young": 0.06},
        },
    }
    for system, animals in data.items():
        for animal, stages in animals.items():
            for stage, value in stages.items():
                add_row(
                    rows,
                    source,
                    table,
                    "manure_management",
                    "CH4",
                    animal,
                    value,
                    unit,
                    feeding_system=system,
                    stage=stage,
                    region=region,
                    scope="main" if animal in {"beef_cattle", "sheep", "goat"} else "optional",
                )

    for animal, value in {
        "yak": 1.0,
        "poultry": 0.012,
        "horse": 1.1,
        "donkey_mule": 0.6,
        "camel": 1.3,
        "rabbit": 0.08,
    }.items():
        add_row(
            rows,
            source,
            "Table 4.4",
            "manure_management",
            "CH4",
            animal,
            value,
            unit,
            region="China cold climate zone (North/Northeast/Northwest)",
            scope="optional",
        )


def add_china_manure_n2o(rows: list[dict]) -> None:
    source = "China 2025 Provincial GHG Inventory Guidelines"
    direct = {
        "dairy_cattle": 1.44,
        "beef_cattle": 0.94,
        "buffalo": 1.24,
        "sheep": 0.10,
        "goat": 0.09,
        "pig": 0.11,
        "poultry": 0.02,
        "horse": 1.45,
        "donkey_mule": 1.45,
        "camel": 1.45,
        "rabbit": 0.04,
    }
    indirect = {
        "dairy_cattle": 0.31,
        "beef_cattle": 0.18,
        "buffalo": 0.18,
        "sheep": 0.015,
        "goat": 0.015,
        "pig": 0.047,
        "poultry": 0.018,
        "horse": 0.19,
        "donkey_mule": 0.19,
        "camel": 0.19,
        "rabbit": 0.005,
    }
    for animal, value in direct.items():
        add_row(
            rows,
            source,
            "Table 4.11",
            "manure_management_direct",
            "N2O",
            animal,
            value,
            "kg N2O head-1 yr-1",
            region="China",
            scope="main" if animal in {"beef_cattle", "sheep", "goat"} else "optional",
            note="Guideline says grazing animal manure-management N2O is excluded here and reported under agricultural soils.",
        )
    for animal, value in indirect.items():
        add_row(
            rows,
            source,
            "Table 4.12",
            "manure_management_indirect",
            "N2O",
            animal,
            value,
            "kg N2O head-1 yr-1",
            region="China",
            scope="main" if animal in {"beef_cattle", "sheep", "goat"} else "optional",
            note="Indirect N2O from volatilisation/deposition and leaching/runoff before manure is applied to soils.",
        )


def add_ipcc_2019(rows: list[dict]) -> None:
    source = "IPCC 2019 Refinement Vol.4 Ch.10"
    unit = "kg CH4 head-1 yr-1"
    for animal, values in {
        "dairy_cattle": {"tier1_asia": 78.0, "high_productivity": 96.0, "low_productivity": 71.0},
        "other_cattle": {"tier1_asia": 54.0, "high_productivity": 43.0, "low_productivity": 56.0},
        "buffalo": {"tier1_asia": 68.0},
    }.items():
        for system, value in values.items():
            add_row(
                rows,
                source,
                "Table 10.11",
                "enteric_fermentation",
                "CH4",
                animal,
                value,
                unit,
                feeding_system=system,
                region="Asia",
                scope="sensitivity",
            )
    for animal, high, low in [("sheep", 9.0, 5.0), ("goat", 9.0, 5.0), ("pig", 1.5, 1.0)]:
        for system, value in [("high_productivity", high), ("low_productivity", low)]:
            add_row(
                rows,
                source,
                "Table 10.10",
                "enteric_fermentation",
                "CH4",
                animal,
                value,
                unit,
                feeding_system=system,
                region="global; low productivity recommended for regions outside North America, Europe and Oceania",
                scope="sensitivity",
            )


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    CHECK_DIR.mkdir(parents=True, exist_ok=True)

    rows: list[dict] = []
    add_china_enteric(rows)
    add_china_manure_ch4(rows)
    add_china_manure_n2o(rows)
    add_ipcc_2019(rows)

    fields = [
        "source",
        "source_table",
        "region",
        "process",
        "gas",
        "animal",
        "feeding_system",
        "stage",
        "emission_factor",
        "unit",
        "analysis_scope",
        "note",
    ]
    out = OUT_DIR / "livestock_emission_factors_interim.csv"
    with out.open("w", newline="", encoding="utf-8-sig") as fh:
        writer = csv.DictWriter(fh, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)

    summary = {}
    for row in rows:
        key = (row["source"], row["process"], row["gas"], row["analysis_scope"])
        summary[key] = summary.get(key, 0) + 1
    with (CHECK_DIR / "livestock_emission_factors_interim_summary.csv").open(
        "w", newline="", encoding="utf-8-sig"
    ) as fh:
        writer = csv.DictWriter(
            fh,
            fieldnames=["source", "process", "gas", "analysis_scope", "n_rows"],
        )
        writer.writeheader()
        for (source, process, gas, scope), n_rows in sorted(summary.items()):
            writer.writerow(
                {
                    "source": source,
                    "process": process,
                    "gas": gas,
                    "analysis_scope": scope,
                    "n_rows": n_rows,
                }
            )


if __name__ == "__main__":
    main()
