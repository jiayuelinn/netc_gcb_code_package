from __future__ import annotations

from pathlib import Path

import yaml


ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "config_grazing_response.yml"
OUT = ROOT / "outputs" / "checks" / "phase5_grazing_response_ren2024_extraction.md"


def main() -> None:
    with CONFIG.open("r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    ref = cfg["primary_reference"]
    lines = [
        "# Phase 5.3 Ren et al. grazing-response extraction",
        "",
        "This file records the current extraction state for the grazing-to-soil-carbon response module. It is a model-configuration checkpoint, not a final SOC-loss result.",
        "",
        "## Source",
        "",
        f"- Citation: {ref['citation']}",
        f"- DOI: {ref['doi']}",
        f"- URL: {ref['url']}",
        f"- Extraction status: {ref['extraction_status']}",
        "",
        "## Response Variable",
        "",
        f"- Primary response: {cfg['response_variable']['primary']}",
        f"- Initial route: {cfg['response_variable']['selected_initial_route']}",
        "- Supported forms:",
    ]
    for item in cfg["response_variable"]["model_scale_options"]:
        lines.append(f"  - `{item}`")

    lines.extend(
        [
            "",
            "## Grazing Intensity Bridge",
            "",
            f"- Ren GI definition: {cfg['grazing_intensity']['ren_definition']}",
            f"- Local proxy: {cfg['grazing_intensity']['local_proxy']}",
            f"- Local class config: `{cfg['grazing_intensity']['local_class_config']}`",
            f"- Mapping status: {cfg['grazing_intensity']['mapping_status']}",
            "",
            "## Modifiers To Carry Forward",
            "",
        ]
    )
    for item in cfg["mechanistic_direction"]["modifiers"]:
        lines.append(f"- {item}")

    lines.extend(
        [
            "",
            "## Working-Prior Warning",
            "",
            "The current light/moderate/heavy percent-change distributions are placeholders. They exist so the NetC uncertainty architecture has a named slot, but final H2 inference must replace them with coefficients extracted from Ren et al. figures/supplements or a calibrated emulator.",
            "",
            "## Guardrail",
            "",
            "This step only prepares the H2 response function. It does not prove that grazing losses already offset H1 carbon gains, and it says nothing about livestock CH4/N2O until Phase 6 is joined in NetC.",
        ]
    )
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(OUT)


if __name__ == "__main__":
    main()
