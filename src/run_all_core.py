from __future__ import annotations

import subprocess
import sys
from datetime import datetime
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
LOG_DIR = ROOT / "logs"
LOG_PATH = LOG_DIR / f"run_all_core_{datetime.now():%Y%m%d}.log"

CORE_STEPS = [
    ("future_livestock_activity_annual", "scripts/build_phase8_future_livestock_activity_baseline.py"),
    ("future_livestock_emissions_annual", "scripts/build_phase8_future_livestock_emissions_envelope.py"),
    ("future_h1_annual_gcm", "scripts/build_phase8_future_npp_delta_cgrass_proxy.py"),
    ("future_netc_annual", "scripts/build_phase8_future_netc_with_future_h1_proxy.py"),
    ("future_regional_netc_cross_gcm", "scripts/build_phase8_future_regional_netc_gcm.py"),
    ("total_netc_monte_carlo_annual", "scripts/build_phase9_total_netc_monte_carlo.py"),
    ("table1_data_sources", "scripts/build_phase10_table1_data_sources.py"),
    ("table2_model_metrics_validation", "scripts/build_phase10_table2_model_metrics_validation.py"),
    ("table3_regional_netc_results", "scripts/build_phase10_table3_regional_netc_results.py"),
    ("figure2_historical_trends", "scripts/build_phase10_figure2_historical_h1_trends.py"),
    ("figure3_component_decomposition", "scripts/build_phase10_figure3_historical_component_decomposition.py"),
    ("figure4_spatial_netc_drivers", "scripts/build_phase10_figure4_historical_spatial_netc_drivers.py"),
    ("figure5_future_ssp_trajectories", "scripts/build_phase10_figure5_future_ssp_netc_trajectories.py"),
    ("figure6_future_province_trajectories", "scripts/build_phase10_table3_province_netc_line_figure.py"),
    ("figure7_uncertainty_sensitivity", "scripts/build_phase10_figure6_uncertainty_sensitivity.py"),
]

EXPECTED_OUTPUTS = [
    "outputs/checks/phase8_future_livestock_activity_envelope_2030_2100_snapshots.csv",
    "outputs/checks/phase8_future_livestock_emissions_envelope_total_2030_2100_snapshots.csv",
    "outputs/checks/phase8_future_npp_fbnpp_delta_cgrass_proxy_summary.csv",
    "outputs/checks/phase8_future_netc_with_future_h1_proxy_2030_2100_snapshots.csv",
    "outputs/checks/phase8_future_regional_netc_gcm_summary.csv",
    "outputs/checks/phase8_future_regional_netc_gcm_members.csv",
    "outputs/uncertainty/total_netc_monte_carlo/phase9_future_total_netc_mc_summary.csv",
    "outputs/tables/table1_data_sources_variables_resolution_time_range.csv",
    "outputs/tables/table1_data_sources_variables_resolution_time_range.md",
    "outputs/tables/table2_model_metrics_validation_results.csv",
    "outputs/tables/table3_regional_netc_historical_future_results.csv",
    "outputs/tables/table3_regional_netc_historical_future_results.md",
    "outputs/figures/figure2_historical_h1_trends_draft.png",
    "outputs/figures/figure2_historical_h1_trends_draft.pdf",
    "outputs/figures/figure3_historical_component_decomposition_draft.png",
    "outputs/figures/figure3_historical_component_decomposition_draft.pdf",
    "outputs/figures/figure4_historical_spatial_netc_drivers_draft.png",
    "outputs/figures/figure4_historical_spatial_netc_drivers_draft.pdf",
    "outputs/figures/figure5_future_ssp_netc_trajectories_draft.png",
    "outputs/figures/figure5_future_ssp_netc_trajectories_draft.pdf",
    "outputs/figures/figure6_future_province_netc_trajectories_draft.png",
    "outputs/figures/figure6_future_province_netc_trajectories_draft.pdf",
    "outputs/figures/figure7_uncertainty_sensitivity_draft.png",
    "outputs/figures/figure7_uncertainty_sensitivity_draft.pdf",
]


def append_log(text: str) -> None:
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    with LOG_PATH.open("a", encoding="utf-8") as f:
        f.write(text)
        if not text.endswith("\n"):
            f.write("\n")


def run_step(label: str, script: str) -> None:
    script_path = ROOT / script
    if not script_path.exists():
        raise FileNotFoundError(f"Missing script for {label}: {script}")

    append_log(f"\n## {datetime.now():%Y-%m-%d %H:%M:%S} START {label}")
    proc = subprocess.run(
        [sys.executable, str(script_path)],
        cwd=ROOT,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    append_log("[stdout]\n" + (proc.stdout or ""))
    append_log("[stderr]\n" + (proc.stderr or ""))
    append_log(f"## {datetime.now():%Y-%m-%d %H:%M:%S} END {label} exit={proc.returncode}")
    if proc.returncode != 0:
        raise RuntimeError(f"{label} failed with exit code {proc.returncode}; see {LOG_PATH}")


def verify_outputs() -> None:
    missing = [path for path in EXPECTED_OUTPUTS if not (ROOT / path).exists()]
    if missing:
        lines = "\n".join(f"- {p}" for p in missing)
        raise FileNotFoundError(f"Core run finished but expected outputs are missing:\n{lines}")
    append_log("\n## Expected outputs verified")
    for path in EXPECTED_OUTPUTS:
        p = ROOT / path
        append_log(f"{path}\t{p.stat().st_size} bytes")


def main() -> int:
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    LOG_PATH.write_text(
        f"# run_all_core log\nstarted={datetime.now():%Y-%m-%d %H:%M:%S}\nroot={ROOT}\n",
        encoding="utf-8",
    )
    try:
        for label, script in CORE_STEPS:
            run_step(label, script)
        verify_outputs()
    except Exception as exc:
        append_log(f"\nFAILED: {exc}")
        print(f"FAILED: {exc}")
        print(f"See log: {LOG_PATH}")
        return 1

    append_log(f"\nSUCCESS: completed={datetime.now():%Y-%m-%d %H:%M:%S}")
    print(f"Core products rebuilt successfully. Log: {LOG_PATH}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
