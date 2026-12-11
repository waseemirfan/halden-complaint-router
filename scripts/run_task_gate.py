from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from halden_router.core import (
    load_complaints,
    load_config,
    render_prompt,
    request_route,
    reserve_call,
    validate_provider,
)

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    parser = argparse.ArgumentParser(description="Capture the required Tier C LLM task gate.")
    parser.add_argument("--eval40", type=Path, default=ROOT / "data" / "eval40.csv")
    parser.add_argument("--index", type=int, required=True, help="Zero-based row index from eval-40")
    parser.add_argument("--config", type=Path, default=ROOT / "config.json")
    args = parser.parse_args()

    config = load_config(args.config)
    eval40 = load_complaints(args.eval40)
    if len(eval40) != 40:
        raise ValueError(f"Expected exactly 40 eval complaints; found {len(eval40)}")
    if not 0 <= args.index < len(eval40):
        raise ValueError("--index must be between 0 and 39")

    complaint = eval40.iloc[args.index]
    original_prompt = render_prompt(str(complaint["narrative"]))
    ledger_path = ROOT / "outputs" / "call_ledger.json"
    validate_provider(config["provider"], config["model"])
    reserve_call(config["provider"], int(config["daily_call_budget"]), ledger_path)
    original_response = request_route(config["provider"], config["model"], original_prompt)
    print(f"Original response: {original_response}")
    output_path = ROOT / "outputs" / "task_gate.json"
    output_path.parent.mkdir(parents=True, exist_ok=True)
    evidence = {
        "eval40_row_index_zero_based": args.index,
        "complaint_id": str(complaint["complaint_id"]),
        "expected_desk": str(complaint["desk"]),
        "original_prompt": original_prompt,
        "original_response": original_response,
    }
    output_path.write_text(json.dumps(evidence, indent=2) + "\n", encoding="utf-8")
    print("Enter two specific weaknesses in the prompt or its response.")
    weakness_one = input("Weakness 1: ").strip()
    weakness_two = input("Weakness 2: ").strip()
    if not weakness_one or not weakness_two or weakness_one == weakness_two:
        raise ValueError("Provide two distinct, specific weaknesses for the task gate.")
    evidence["critique"] = [weakness_one, weakness_two]
    output_path.write_text(json.dumps(evidence, indent=2) + "\n", encoding="utf-8")

    corrected_template = input(
        "Enter your corrected prompt template; use {{complaint}} where the text belongs: "
    )
    if "{{complaint}}" not in corrected_template:
        raise ValueError("Corrected prompt must contain the {{complaint}} placeholder.")
    corrected_prompt = corrected_template.replace(
        "{{complaint}}", str(complaint["narrative"])
    )
    evidence["corrected_prompt"] = corrected_prompt
    output_path.write_text(json.dumps(evidence, indent=2) + "\n", encoding="utf-8")
    validate_provider(config["provider"], config["model"])
    reserve_call(config["provider"], int(config["daily_call_budget"]), ledger_path)
    corrected_response = request_route(config["provider"], config["model"], corrected_prompt)
    evidence["corrected_response"] = corrected_response
    output_path.write_text(json.dumps(evidence, indent=2) + "\n", encoding="utf-8")
    print(f"Task-gate evidence saved to {output_path}")


if __name__ == "__main__":
    main()

