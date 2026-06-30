"""
Build a first province-level livestock inventory panel for 2001-2024.

This is an interim activity-data collector for Phase 2.6. It combines:
- AskCI area pages: visible 2013-2024 values.
- OweiData province pages: visible 2000-2016 values.

The output is not treated as a final citation-ready table yet. It is the
working baseline panel used to proceed with spatial allocation, while later
steps should cross-check key years against official statistical yearbooks or
the National Bureau of Statistics API if access becomes available.
"""

from __future__ import annotations

import csv
import re
import time
import urllib.request
from io import StringIO
from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT / "data_raw" / "livestock" / "statistics"
PROCESSED_DIR = ROOT / "data_processed" / "livestock"
CHECK_DIR = ROOT / "outputs" / "checks"

PROVINCES = {
    "150000": "Inner Mongolia",
    "620000": "Gansu",
    "630000": "Qinghai",
    "650000": "Xinjiang",
}

INDICATORS = {
    "large_livestock_end_head_10k": {
        "label": "大牲畜年底头数(万头)",
        "unit": "10k head",
        "group": "inventory",
    },
    "cattle_end_head_10k": {
        "label": "牛期末数量(万头)",
        "unit": "10k head",
        "group": "inventory",
    },
    "horse_end_head_10k": {
        "label": "马期末数量(万头)",
        "unit": "10k head",
        "group": "inventory",
    },
    "pig_end_head_10k": {
        "label": "猪年底头数(万头)",
        "unit": "10k head",
        "group": "inventory",
    },
    "sheep_goat_end_head_10k": {
        "label": "羊年底只数(万头)",
        "unit": "10k head",
        "group": "inventory",
    },
    "goat_end_head_10k": {
        "label": "山羊期末数量(万头)",
        "unit": "10k head",
        "group": "inventory",
    },
    "sheep_end_head_10k": {
        "label": "绵羊期末数量(万头)",
        "unit": "10k head",
        "group": "inventory",
    },
    "pig_slaughter_10k_head": {
        "label": "猪出栏数量(万头)",
        "unit": "10k head",
        "group": "slaughter",
    },
    "cattle_slaughter_10k_head": {
        "label": "牛出栏数量(万头)",
        "unit": "10k head",
        "group": "slaughter",
    },
    "sheep_goat_slaughter_10k_head": {
        "label": "羊出栏数量(万只)",
        "unit": "10k head",
        "group": "slaughter",
    },
    "poultry_slaughter_10k_head": {
        "label": "家禽出栏量(万只)",
        "unit": "10k head",
        "group": "slaughter_optional",
    },
    "pork_production_10k_t": {
        "label": "猪肉产量(万吨)",
        "unit": "10k tonnes",
        "group": "production",
    },
    "beef_production_10k_t": {
        "label": "牛肉产量(万吨)",
        "unit": "10k tonnes",
        "group": "production",
    },
    "mutton_production_10k_t": {
        "label": "羊肉产量(万吨)",
        "unit": "10k tonnes",
        "group": "production",
    },
    "milk_production_10k_t": {
        "label": "牛奶产量(万吨)",
        "unit": "10k tonnes",
        "group": "production",
    },
    "husbandry_gross_output_100m_cny": {
        "label": "牧业总产值(亿元)",
        "unit": "100 million CNY",
        "group": "economic",
    },
}

ASKCI_URL = "https://s.askci.com/data/area/{code}/"
OWEI_URL = "https://www.oweidata.com/provinces/{code}"


def download(url: str, path: Path, retries: int = 4) -> None:
    if path.exists() and path.stat().st_size > 0:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    request = urllib.request.Request(
        url,
        headers={"User-Agent": "Mozilla/5.0 (research data download)"},
    )
    tmp = path.with_suffix(path.suffix + ".part")
    if tmp.exists():
        tmp.unlink()
    last_error: Exception | None = None
    for attempt in range(1, retries + 1):
        try:
            with urllib.request.urlopen(request, timeout=180) as response:
                tmp.write_bytes(response.read())
            if tmp.stat().st_size == 0:
                raise RuntimeError("downloaded HTML is empty")
            tmp.replace(path)
            time.sleep(1)
            return
        except Exception as exc:  # noqa: BLE001
            last_error = exc
            if tmp.exists():
                tmp.unlink()
            if attempt < retries:
                time.sleep(5 * attempt)
    raise RuntimeError(f"failed to download {url}: {last_error}")


def read_tables(path: Path) -> list[pd.DataFrame]:
    html = path.read_text(encoding="utf-8", errors="ignore")
    return pd.read_html(StringIO(html))


def find_oweidata_detail_urls(path: Path) -> dict[str, str]:
    html = path.read_text(encoding="utf-8", errors="ignore")
    urls: dict[str, str] = {}
    for variable, spec in INDICATORS.items():
        label = spec["label"]
        escaped_label = re.escape(label)
        pattern = (
            r'<td class="dataxm"><a href="(?P<url>https://www\.oweidata\.com/'
            r'projectDetail/provinces/[^"]+)">'
            f"{escaped_label}</a></td>"
        )
        match = re.search(pattern, html)
        if match:
            urls[variable] = match.group("url")
    return urls


def extract_year(value: object) -> int | None:
    text = str(value)
    match = re.search(r"(19|20)\d{2}", text)
    if not match:
        return None
    year = int(match.group(0))
    if 1900 <= year <= 2100:
        return year
    return None


def clean_indicator(value: object) -> str:
    text = str(value)
    text = re.sub(r"\s+", "", text)
    return text


def clean_number(value: object) -> float | None:
    if pd.isna(value):
        return None
    text = str(value).strip().replace(",", "")
    if text in {"", "nan", "点击查看"}:
        return None
    try:
        return float(text)
    except ValueError:
        return None


def extract_indicator_rows(
    tables: list[pd.DataFrame],
    province_code: str,
    province_name: str,
    source: str,
) -> list[dict]:
    rows: list[dict] = []
    label_to_variable = {
        spec["label"]: variable for variable, spec in INDICATORS.items()
    }
    target_texts = set(label_to_variable)

    for table_index, table in enumerate(tables):
        if table.shape[1] < 3 or table.empty:
            if table.shape[1] == 2 and len(table) >= 2:
                label = clean_indicator(table.iat[0, 1])
                if label in target_texts:
                    variable = label_to_variable[label]
                    for row_index in range(1, len(table)):
                        year = extract_year(table.iat[row_index, 0])
                        value = clean_number(table.iat[row_index, 1])
                        if year is None or value is None:
                            continue
                        rows.append(
                            {
                                "province_code": province_code,
                                "province_name": province_name,
                                "year": year,
                                "variable": variable,
                                "group": INDICATORS[variable]["group"],
                                "label": label,
                                "value": value,
                                "unit": INDICATORS[variable]["unit"],
                                "source": source,
                                "table_index": table_index,
                            }
                        )
            continue

        # AskCI stores years in the first row; OweiData often stores years in
        # the parsed DataFrame column names. Handle both layouts.
        column_year_positions = [
            (col_index, year)
            for col_index, value in enumerate(table.columns)
            if (year := extract_year(value)) is not None
        ]
        first_row_year_positions = [
            (col_index, year)
            for col_index, value in enumerate(list(table.iloc[0]))
            if (year := extract_year(value)) is not None
        ]

        if column_year_positions:
            year_positions = column_year_positions
            first_data_row = 0
        elif first_row_year_positions:
            year_positions = first_row_year_positions
            first_data_row = 1
        else:
            continue

        for row_index in range(first_data_row, len(table)):
            indicator_text = clean_indicator(table.iat[row_index, 0])
            if indicator_text not in target_texts:
                continue
            variable = label_to_variable[indicator_text]
            for col_index, year in year_positions:
                value = clean_number(table.iat[row_index, col_index])
                if value is None:
                    continue
                rows.append(
                    {
                        "province_code": province_code,
                        "province_name": province_name,
                        "year": year,
                        "variable": variable,
                        "group": INDICATORS[variable]["group"],
                        "label": indicator_text,
                        "value": value,
                        "unit": INDICATORS[variable]["unit"],
                        "source": source,
                        "table_index": table_index,
                    }
                )
    return rows


def source_priority(source: str) -> int:
    # AskCI is used for 2013-2024 because its page exposes those latest years.
    # OweiData detail pages fill the older 2001-2012 segment.
    return {"askci": 0, "oweidata_detail": 1, "oweidata": 2}.get(source, 99)


def main() -> None:
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    CHECK_DIR.mkdir(parents=True, exist_ok=True)

    all_rows: list[dict] = []
    page_rows: list[dict] = []
    for code, province in PROVINCES.items():
        askci_path = RAW_DIR / f"askci_{code}.html"
        owei_path = RAW_DIR / f"oweidata_{code}.html"
        download(ASKCI_URL.format(code=code), askci_path)
        download(OWEI_URL.format(code=code), owei_path)

        for source, path in [("askci", askci_path), ("oweidata", owei_path)]:
            tables = read_tables(path)
            extracted = extract_indicator_rows(tables, code, province, source)
            all_rows.extend(extracted)
            page_rows.append(
                {
                    "province_code": code,
                    "province_name": province,
                    "source": source,
                    "url": ASKCI_URL.format(code=code)
                    if source == "askci"
                    else OWEI_URL.format(code=code),
                    "html_file": str(path.relative_to(ROOT)),
                    "table_count": len(tables),
                    "extracted_values": len(extracted),
                }
            )

        detail_urls = find_oweidata_detail_urls(owei_path)
        for variable, url in detail_urls.items():
            detail_path = RAW_DIR / f"oweidata_{code}_{variable}.html"
            download(url, detail_path)
            tables = read_tables(detail_path)
            extracted = extract_indicator_rows(
                tables, code, province, "oweidata_detail"
            )
            all_rows.extend(extracted)
            page_rows.append(
                {
                    "province_code": code,
                    "province_name": province,
                    "source": "oweidata_detail",
                    "url": url,
                    "html_file": str(detail_path.relative_to(ROOT)),
                    "table_count": len(tables),
                    "extracted_values": len(extracted),
                }
            )

    raw_df = pd.DataFrame(all_rows)
    raw_path = RAW_DIR / "livestock_statistics_province_raw_sources.csv"
    raw_df.to_csv(raw_path, index=False, encoding="utf-8-sig")

    if raw_df.empty:
        raise RuntimeError("No livestock inventory values extracted")

    panel = raw_df.copy()
    panel["priority"] = panel["source"].map(source_priority)
    panel = panel.sort_values(
        ["province_code", "variable", "year", "priority", "source"]
    )
    panel = panel.drop_duplicates(
        ["province_code", "variable", "year"], keep="first"
    )
    panel = panel[(panel["year"] >= 2001) & (panel["year"] <= 2024)]
    panel = panel.drop(columns=["priority"])

    processed_path = (
        PROCESSED_DIR / "livestock_statistics_province_2001_2024_interim.csv"
    )
    panel.to_csv(processed_path, index=False, encoding="utf-8-sig")

    inventory = panel[panel["group"] == "inventory"].copy()
    inventory.to_csv(
        PROCESSED_DIR / "livestock_inventory_province_2001_2024_interim.csv",
        index=False,
        encoding="utf-8-sig",
    )

    coverage = (
        panel.groupby(["province_code", "province_name", "group", "variable"])
        .agg(
            year_min=("year", "min"),
            year_max=("year", "max"),
            n_years=("year", "nunique"),
            n_values=("value", "count"),
        )
        .reset_index()
    )
    coverage.to_csv(
        CHECK_DIR / "livestock_statistics_interim_coverage.csv",
        index=False,
        encoding="utf-8-sig",
    )
    coverage[coverage["group"] == "inventory"].to_csv(
        CHECK_DIR / "livestock_inventory_interim_coverage.csv",
        index=False,
        encoding="utf-8-sig",
    )

    with (CHECK_DIR / "livestock_inventory_source_pages.csv").open(
        "w", newline="", encoding="utf-8-sig"
    ) as fh:
        writer = csv.DictWriter(
            fh,
            fieldnames=[
                "province_code",
                "province_name",
                "source",
                "url",
                "html_file",
                "table_count",
                "extracted_values",
            ],
        )
        writer.writeheader()
        writer.writerows(page_rows)


if __name__ == "__main__":
    main()
