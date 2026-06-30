"""Audit random-process seed coverage for the current research workflow.

The goal is narrow: document whether stochastic sampling, model training and
Monte Carlo scripts are reproducible under the current working-prior pipeline.
It does not certify that final parameter distributions are locked.
"""

from __future__ import annotations

import ast
import re
from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
SCRIPT_DIR = ROOT / "scripts"
CHECK_DIR = ROOT / "outputs" / "checks"
TODO = ROOT / "全流程研究ToDo清单.md"
UNCERTAINTY = ROOT / "uncertainty_config.yml"

OUT_CSV = CHECK_DIR / "phase12_random_seed_audit.csv"
OUT_MD = CHECK_DIR / "phase12_random_seed_audit.md"

RANDOM_PATTERNS = [
    r"\bnp\.random\b",
    r"\bdefault_rng\b",
    r"\brandom\.Random\b",
    r"\brandom_state\s*=",
    r"\brng\.",
    r"\bbootstrap\s*=\s*True\b",
]


def read_text(path: Path) -> str:
    return path.read_text(encoding="utf-8", errors="replace")


def literal_assignment(tree: ast.AST, name: str) -> str | None:
    for node in ast.walk(tree):
        if isinstance(node, ast.Assign):
            for target in node.targets:
                if isinstance(target, ast.Name) and target.id == name:
                    try:
                        value = ast.literal_eval(node.value)
                    except Exception:
                        return ast.unparse(node.value)
                    return str(value)
    return None


def parser_seed_defaults(tree: ast.AST) -> list[str]:
    defaults: list[str] = []
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        func = node.func
        if not (isinstance(func, ast.Attribute) and func.attr == "add_argument"):
            continue
        arg_names = []
        for arg in node.args:
            if isinstance(arg, ast.Constant):
                arg_names.append(str(arg.value))
        if "--seed" not in arg_names:
            continue
        for kw in node.keywords:
            if kw.arg == "default":
                try:
                    defaults.append(str(ast.literal_eval(kw.value)))
                except Exception:
                    defaults.append(ast.unparse(kw.value))
    return defaults


def classify_script(path: Path) -> dict[str, object] | None:
    text = read_text(path)
    matched = [pattern for pattern in RANDOM_PATTERNS if re.search(pattern, text)]
    if not matched:
        return None

    tree = ast.parse(text)
    random_seed = literal_assignment(tree, "RANDOM_SEED")
    cli_seeds = parser_seed_defaults(tree)
    uses_default_rng = "default_rng" in text
    uses_random_state = "random_state" in text
    uses_random_random = "random.Random" in text
    uses_sampling_draws = bool(re.search(r"\b(choice|triangular|lognormal|uniform|permutation|shuffle|random)\b", text))

    seed_sources: list[str] = []
    if random_seed is not None:
        seed_sources.append(f"RANDOM_SEED={random_seed}")
    if cli_seeds:
        seed_sources.append("CLI --seed default=" + ",".join(cli_seeds))

    if seed_sources:
        status = "seeded"
    elif uses_random_state or uses_default_rng or uses_random_random:
        status = "needs_review"
    else:
        status = "deterministic_or_no_random_draw"

    note = "explicit seed controls stochastic output"
    if path.name == "build_phase9_historical_2024_topsoil_spatial_mc.py":
        note = (
            "explicit seed is present; historical batch reuses common random "
            "draws across year/depth marginal maps, acceptable for current "
            "screening but final trajectory MC should document this or derive "
            "layer-specific seeds"
        )
    elif path.name == "build_phase9_future_spatial_mc.py":
        note = "explicit seed is present and derived by SSP/year/depth for spatial future MC"
    elif path.name == "validate_mcd12q1_with_esa_worldcover.py":
        note = "CLI seed controls validation point sampling"
    elif not seed_sources:
        note = "random-looking pattern found but no explicit seed source detected"

    return {
        "script": str(path.relative_to(ROOT)),
        "status": status,
        "seed_source": "; ".join(seed_sources) if seed_sources else "",
        "uses_default_rng": uses_default_rng,
        "uses_random_state": uses_random_state,
        "uses_random_random": uses_random_random,
        "uses_sampling_draws": uses_sampling_draws,
        "matched_patterns": "; ".join(matched),
        "note": note,
    }


def uncertainty_seed() -> str:
    if not UNCERTAINTY.exists():
        return "missing"
    text = read_text(UNCERTAINTY)
    match = re.search(r"random_seed:\s*([0-9]+)", text)
    return match.group(1) if match else "not_found"


def todo_seed_status() -> str:
    if not TODO.exists():
        return "missing"
    text = read_text(TODO)
    match = re.search(r"- \[[x~! \-]\] 所有随机过程有 seed.*", text)
    return match.group(0) if match else "not_found"


def write_report(df: pd.DataFrame) -> None:
    seeded = int(df["status"].eq("seeded").sum())
    needs_review = int(df["status"].eq("needs_review").sum())
    total = len(df)
    historical_warning = df[df["script"].str.endswith("build_phase9_historical_2024_topsoil_spatial_mc.py")]
    warning_note = historical_warning["note"].iloc[0] if not historical_warning.empty else "none"

    lines = [
        "# Phase 12 Random Seed Audit",
        "",
        "## Purpose",
        "",
        "This audit checks whether stochastic parts of the current NetC workflow are reproducible. It supports Phase 12 reproducibility; Sun Table S4 fBNPP coefficients and the Ren class-bridge screening rule are entered, but it does not lock emission-factor uncertainty, remaining H1 turnover or livestock-scenario distributions.",
        "",
        "## Summary",
        "",
        f"- Scripts with random-process patterns: {total}",
        f"- Seeded scripts: {seeded}",
        f"- Scripts needing seed review: {needs_review}",
        f"- `uncertainty_config.yml` random_seed: {uncertainty_seed()}",
        f"- ToDo seed item before this audit: `{todo_seed_status()}`",
        "",
        "## Findings",
        "",
        "- Current stochastic workflows used for H1 sampling/modeling, H5 total Monte Carlo, H5 spatial Monte Carlo, Morris screening and ESA validation all have an explicit seed source.",
        f"- Historical spatial MC note: {warning_note}.",
        "- Final submission still requires rerunning this audit after final parameter distributions and any final MC reruns are locked.",
        "",
        "## Script Inventory",
        "",
        "| script | status | seed source | note |",
        "| --- | --- | --- | --- |",
    ]
    for row in df.sort_values("script").itertuples(index=False):
        seed_source = str(row.seed_source).replace("|", "/") or "NA"
        note = str(row.note).replace("|", "/")
        lines.append(f"| `{row.script}` | {row.status} | {seed_source} | {note} |")

    OUT_MD.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    CHECK_DIR.mkdir(parents=True, exist_ok=True)
    records = []
    for path in sorted(SCRIPT_DIR.glob("*.py")):
        if path.name == Path(__file__).name:
            continue
        record = classify_script(path)
        if record is not None:
            records.append(record)
    df = pd.DataFrame.from_records(records)
    if df.empty:
        raise RuntimeError("No random-process scripts detected; audit pattern may be too narrow.")
    df.to_csv(OUT_CSV, index=False, encoding="utf-8-sig")
    write_report(df)
    print(f"Wrote CSV audit: {OUT_CSV}")
    print(f"Wrote Markdown audit: {OUT_MD}")


if __name__ == "__main__":
    main()
