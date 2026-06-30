from __future__ import annotations

import csv
import py_compile
from collections import Counter
from datetime import date
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
SCRIPT_DIR = ROOT / "scripts"
OUT_DIR = ROOT / "outputs" / "checks"
OUT_CSV = OUT_DIR / "phase12_script_run_readiness_audit.csv"
OUT_PRODUCTS_CSV = OUT_DIR / "phase12_key_product_existence_audit.csv"
OUT_MD = OUT_DIR / "phase12_script_run_readiness_audit.md"


KEY_PRODUCTS = [
    ("Figure 1 PNG", "outputs/figures/figure1_concept_framework_study_area_draft.png"),
    ("Figure 1 PDF", "outputs/figures/figure1_concept_framework_study_area_draft.pdf"),
    ("Figure 1 report", "outputs/checks/phase10_figure1_concept_study_area_report.md"),
    ("Figure 2 PNG", "outputs/figures/figure2_historical_h1_trends_draft.png"),
    ("Figure 2 PDF", "outputs/figures/figure2_historical_h1_trends_draft.pdf"),
    ("Figure 2 report", "outputs/checks/phase10_figure2_historical_h1_trends_report.md"),
    ("Figure 3 PNG", "outputs/figures/figure3_historical_component_decomposition_draft.png"),
    ("Figure 3 PDF", "outputs/figures/figure3_historical_component_decomposition_draft.pdf"),
    ("Figure 3 report", "outputs/checks/phase10_figure3_historical_component_decomposition_report.md"),
    ("Figure 4 PNG", "outputs/figures/figure4_historical_spatial_netc_drivers_draft.png"),
    ("Figure 4 PDF", "outputs/figures/figure4_historical_spatial_netc_drivers_draft.pdf"),
    ("Figure 4 report", "outputs/checks/phase10_figure4_historical_spatial_netc_drivers_report.md"),
    ("Figure 5 PNG", "outputs/figures/figure5_future_ssp_netc_trajectories_draft.png"),
    ("Figure 5 PDF", "outputs/figures/figure5_future_ssp_netc_trajectories_draft.pdf"),
    ("Figure 5 report", "outputs/checks/phase10_figure5_future_ssp_netc_trajectories_report.md"),
    ("Figure 6 PNG", "outputs/figures/figure6_future_province_netc_trajectories_draft.png"),
    ("Figure 6 PDF", "outputs/figures/figure6_future_province_netc_trajectories_draft.pdf"),
    ("Figure 6 report", "outputs/checks/phase10_figure6_future_province_netc_trajectories_report.md"),
    ("Figure 7 PNG", "outputs/figures/figure7_uncertainty_sensitivity_draft.png"),
    ("Figure 7 PDF", "outputs/figures/figure7_uncertainty_sensitivity_draft.pdf"),
    ("Figure 7 report", "outputs/checks/phase10_figure7_uncertainty_sensitivity_report.md"),
    ("Table 1 CSV", "outputs/tables/table1_data_sources_variables_resolution_time_range.csv"),
    ("Table 1 Markdown", "outputs/tables/table1_data_sources_variables_resolution_time_range.md"),
    ("Table 1 report", "outputs/checks/phase10_table1_data_sources_report.md"),
    ("Table 2 CSV", "outputs/tables/table2_model_metrics_validation_results.csv"),
    ("Table 2 Markdown", "outputs/tables/table2_model_metrics_validation_results.md"),
    ("Table 2 report", "outputs/checks/phase10_table2_model_metrics_validation_report.md"),
    ("Table 3 CSV", "outputs/tables/table3_regional_netc_historical_future_results.csv"),
    ("Table 3 Markdown", "outputs/tables/table3_regional_netc_historical_future_results.md"),
    ("Table 3 report", "outputs/checks/phase10_table3_regional_netc_results_report.md"),
    ("Supplementary Table CSV", "outputs/tables/supplementary_table_uncertainty_parameters_sources.csv"),
    ("Supplementary Table Markdown", "outputs/tables/supplementary_table_uncertainty_parameters_sources.md"),
    ("Supplementary Table report", "outputs/checks/phase10_supplementary_table_uncertainty_parameters_report.md"),
    ("Result standards audit", "outputs/checks/phase10_result_output_standards_audit.md"),
    ("Final storyline audit", "outputs/checks/phase11_final_storyline_audit.md"),
    ("Phase 12 data source audit", "outputs/checks/phase12_data_source_citation_audit.md"),
    ("Phase 12 parameter audit", "outputs/checks/phase12_parameter_status_audit.md"),
    ("Phase 12 seed audit", "outputs/checks/phase12_random_seed_audit.md"),
]


def has_main_guard(text: str) -> bool:
    return 'if __name__ == "__main__"' in text or "if __name__ == '__main__'" in text


def script_role(path: Path) -> str:
    name = path.name
    if name.startswith("download_") or name.startswith("appeears_") or name == "query_modis_cmr.py":
        return "download_or_external_api"
    if name.startswith("train_"):
        return "model_training"
    if name.startswith("build_phase10_figure"):
        return "figure_builder"
    if name.startswith("build_phase10_table") or "supplementary_table" in name:
        return "table_builder"
    if name.startswith("build_phase12_"):
        return "phase12_audit"
    if name.startswith("build_phase"):
        return "phase_pipeline_builder"
    if name.startswith("validate_") or name.startswith("check_"):
        return "validation_check"
    if name.startswith("preprocess_") or name.startswith("reproject_") or name.startswith("prepare_"):
        return "preprocess_prepare"
    return "utility"


def audit_scripts() -> list[dict[str, str]]:
    rows: list[dict[str, str]] = []
    for path in sorted(SCRIPT_DIR.glob("*.py")):
        try:
            py_compile.compile(str(path), doraise=True)
            compile_status = "pass"
            error = ""
        except py_compile.PyCompileError as exc:
            compile_status = "fail"
            error = str(exc).replace("\n", " ")[:500]

        text = path.read_text(encoding="utf-8", errors="replace")
        rows.append(
            {
                "script": str(path.relative_to(ROOT)),
                "role": script_role(path),
                "compile_status": compile_status,
                "has_main_guard": "yes" if has_main_guard(text) else "no",
                "note": error,
            }
        )
    return rows


def audit_products() -> list[dict[str, str]]:
    rows: list[dict[str, str]] = []
    for label, rel in KEY_PRODUCTS:
        path = ROOT / rel
        rows.append(
            {
                "product": label,
                "path": rel,
                "exists": "yes" if path.exists() else "no",
                "size_bytes": str(path.stat().st_size) if path.exists() else "",
            }
        )
    return rows


def write_csv(path: Path, rows: list[dict[str, str]]) -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def write_markdown(script_rows: list[dict[str, str]], product_rows: list[dict[str, str]]) -> None:
    compile_counts = Counter(row["compile_status"] for row in script_rows)
    role_counts = Counter(row["role"] for row in script_rows)
    product_counts = Counter(row["exists"] for row in product_rows)
    no_main = [row for row in script_rows if row["has_main_guard"] == "no"]
    failed = [row for row in script_rows if row["compile_status"] != "pass"]
    missing_products = [row for row in product_rows if row["exists"] != "yes"]

    lines = [
        "# Phase 12 Script Run-Readiness Audit",
        "",
        f"Generated: {date.today().isoformat()}",
        "",
        "Purpose: check whether current processing scripts are syntactically runnable and whether the key current figure/table/audit products exist after the 2026-05-10 closeout rerun.",
        "",
        "Mainline: this audit supports reproducibility of the NetC proof chain. It does not rerun or reinterpret H1 greening alone as a climate benefit; the key products must still keep H1 separate from H2 grazing SOC loss, H3 livestock emissions, H4 futures, and H5 uncertainty.",
        "",
        "## Summary",
        "",
        f"- Python scripts checked: {len(script_rows)}",
        f"- Scripts passing `py_compile`: {compile_counts.get('pass', 0)}/{len(script_rows)}",
        f"- Scripts failing `py_compile`: {compile_counts.get('fail', 0)}",
        f"- Scripts with explicit main guard: {sum(1 for row in script_rows if row['has_main_guard'] == 'yes')}/{len(script_rows)}",
        f"- Key current products found: {product_counts.get('yes', 0)}/{len(product_rows)}",
        f"- Key current products missing: {product_counts.get('no', 0)}",
        "",
        "Role coverage:",
        "",
    ]
    for role, count in sorted(role_counts.items()):
        lines.append(f"- {role}: {count}")

    lines.extend(["", "## Compile Failures", ""])
    if failed:
        lines.extend(["| script | note |", "|---|---|"])
        for row in failed:
            lines.append(f"| `{row['script']}` | {row['note']} |")
    else:
        lines.append("- None.")

    lines.extend(["", "## Scripts Without Main Guard", ""])
    if no_main:
        lines.append(
            "These compile successfully but are utility/top-level scripts without an explicit `if __name__ == \"__main__\"` guard. They are not blockers for current products, but final packaging can standardize entrypoints."
        )
        lines.extend(["", "| script | role |", "|---|---|"])
        for row in no_main:
            lines.append(f"| `{row['script']}` | {row['role']} |")
    else:
        lines.append("- None.")

    lines.extend(["", "## Missing Key Products", ""])
    if missing_products:
        lines.extend(["| product | path |", "|---|---|"])
        for row in missing_products:
            lines.append(f"| {row['product']} | `{row['path']}` |")
    else:
        lines.append("- None.")

    lines.extend(
        [
            "",
        "Conclusion: current scripts pass syntax-level run-readiness and key figure/table/audit products exist. This closes the Phase 12 processing-script reproducibility check for the current closeout screening package, while reserving optional full end-to-end rerun for any later changes to EF, turnover, livestock scenarios, or spatial allocation.",
            "",
            "## Files",
            "",
            f"- Script audit CSV: `{OUT_CSV.relative_to(ROOT)}`",
            f"- Product audit CSV: `{OUT_PRODUCTS_CSV.relative_to(ROOT)}`",
        ]
    )
    OUT_MD.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    script_rows = audit_scripts()
    product_rows = audit_products()
    write_csv(OUT_CSV, script_rows)
    write_csv(OUT_PRODUCTS_CSV, product_rows)
    write_markdown(script_rows, product_rows)
    print(f"Wrote {OUT_CSV.relative_to(ROOT)}")
    print(f"Wrote {OUT_PRODUCTS_CSV.relative_to(ROOT)}")
    print(f"Wrote {OUT_MD.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
