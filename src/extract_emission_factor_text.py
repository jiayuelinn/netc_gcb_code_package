"""
Extract searchable text snippets from IPCC and China inventory guideline PDFs.

This script does not try to perfectly recover all table structure. It creates
plain-text evidence files and a keyword index so emission-factor tables can be
manually/semiautomatically checked before building the parameter CSV.
"""

from __future__ import annotations

import csv
from pathlib import Path

from pypdf import PdfReader


ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT / "data_raw" / "emission_factors"
OUT_DIR = ROOT / "data_interim" / "emission_factors" / "pdf_text"
CHECK_DIR = ROOT / "outputs" / "checks"

PDFS = {
    "ipcc_2006_ch10": RAW_DIR
    / "ipcc"
    / "IPCC_2006GL_Vol4_Ch10_Livestock.pdf",
    "ipcc_2019_ch10": RAW_DIR
    / "ipcc"
    / "IPCC_2019Refinement_Vol4_Ch10_Livestock.pdf",
    "china_2025_guideline": RAW_DIR
    / "china_inventory_guidelines"
    / "China_Provincial_GHG_Inventory_Guidelines_2025.pdf",
}

KEYWORDS = [
    "Table 10.",
    "Enteric Fermentation",
    "Manure Management",
    "Emission Factors",
    "Methane",
    "Nitrous Oxide",
    "Cattle",
    "Sheep",
    "Goats",
    "奶牛",
    "肉牛",
    "绵羊",
    "山羊",
    "肠道发酵",
    "粪便管理",
    "甲烷",
    "氧化亚氮",
    "排放因子",
]


def normalize(text: str) -> str:
    cleaned = text.encode("utf-8", errors="replace").decode("utf-8")
    return "\n".join(line.rstrip() for line in cleaned.splitlines())


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    CHECK_DIR.mkdir(parents=True, exist_ok=True)

    rows = []
    for doc_id, pdf_path in PDFS.items():
        reader = PdfReader(str(pdf_path))
        full_text_parts = []
        for page_index, page in enumerate(reader.pages, start=1):
            text = normalize(page.extract_text() or "")
            full_text_parts.append(f"\n\n=== PAGE {page_index} ===\n{text}")
            lower = text.lower()
            for keyword in KEYWORDS:
                if keyword.lower() in lower:
                    rows.append(
                        {
                            "doc_id": doc_id,
                            "pdf_file": str(pdf_path.relative_to(ROOT)),
                            "page": page_index,
                            "keyword": keyword,
                            "snippet": text[:1200],
                        }
                    )
        (OUT_DIR / f"{doc_id}.txt").write_text(
            "\n".join(full_text_parts), encoding="utf-8", errors="replace"
        )

    with (CHECK_DIR / "emission_factor_pdf_keyword_index.csv").open(
        "w", newline="", encoding="utf-8-sig"
    ) as fh:
        writer = csv.DictWriter(
            fh, fieldnames=["doc_id", "pdf_file", "page", "keyword", "snippet"]
        )
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
