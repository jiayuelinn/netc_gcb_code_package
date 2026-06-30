from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
CHECK_DIR = ROOT / "outputs" / "checks"
OUT_CSV = CHECK_DIR / "phase10_result_output_standards_audit.csv"
OUT_MD = CHECK_DIR / "phase10_result_output_standards_audit.md"


CHECKS = [
    {
        "standard": "Each core result has mean/median and uncertainty interval",
        "status": "partial",
        "evidence": "Figure 5, Figure 6, Table 3, and MC outputs include q05/q50/q95 or probability; Figures 2-4 are deterministic proxy drafts.",
        "required_next_action": "When writing Results, attach CI/probability to NetC claims and label Figure 2-4 as deterministic or pair them with Figure 6/Table 3.",
        "mainline_boundary": "Do not infer net climate benefit from H1 greening trends alone.",
    },
    {
        "standard": "Each future result distinguishes SSP",
        "status": "mostly complete",
        "evidence": "Figure 5, Table 3, Phase 8/9 future summaries, and future MC rasters are keyed by SSP126/245/370/585.",
        "required_next_action": "Keep SSP labels in all future text, captions, and filenames; avoid pooling SSPs except when explicitly reporting a range.",
        "mainline_boundary": "Future carbon-deficit risk must remain scenario-specific and screening-qualified.",
    },
    {
        "standard": "Each map has units, projection, and color-scale notes",
        "status": "partial",
        "evidence": "Raster filenames carry units and EPSG:6933 is the analysis projection; Figure 1-6 reports note draft-map boundaries.",
        "required_next_action": "Before submission, add formal cartographic labels, colorbars, projection notes, province boundaries, and scale/ north annotations where relevant.",
        "mainline_boundary": "Draft maps can support internal diagnosis, but manuscript claims need visible units and map metadata.",
    },
    {
        "standard": "Each regional statistic reports sample range and area weighting",
        "status": "partial",
        "evidence": "Table 3 includes valid_area_km2 and area-weighted deficit probability; Figure 4 province summaries include valid area and component totals.",
        "required_next_action": "Add explicit area-weighting sentence to captions and Methods; ecological-zone rows remain pending until a reproducible zone layer is locked.",
        "mainline_boundary": "Regional comparison should report NetC balance and probability, not only greening or productivity change.",
    },
]


def markdown_table(df: pd.DataFrame) -> str:
    cols = ["standard", "status", "evidence", "required_next_action", "mainline_boundary"]
    lines = ["| " + " | ".join(cols) + " |", "| " + " | ".join(["---"] * len(cols)) + " |"]
    for _, row in df.iterrows():
        cells = [str(row[col]).replace("\n", " ").replace("|", "/") for col in cols]
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def main() -> None:
    CHECK_DIR.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(CHECKS)
    df.insert(0, "check_id", [f"10.3.{i}" for i in range(1, len(df) + 1)])
    df.to_csv(OUT_CSV, index=False, encoding="utf-8-sig")
    md = [
        "# Phase 10.3 Result Output Standards Audit",
        "",
        "This audit checks whether the current figures and tables are ready to support the fixed storyline: Northwest grassland greening does not necessarily deliver net climate benefit because H1 gains can be offset by H2 grazing soil-carbon loss and H3 livestock CH4/N2O emissions.",
        "",
        markdown_table(df),
        "",
        "Interpretation: the output-standard layer is partially closed. Future SSP labeling and regional NetC probability reporting are now strong, but deterministic figures and draft maps still need final uncertainty pairing and manuscript cartography.",
    ]
    OUT_MD.write_text("\n".join(md) + "\n", encoding="utf-8")
    print(OUT_CSV)
    print(OUT_MD)


if __name__ == "__main__":
    main()
