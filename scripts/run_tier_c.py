from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import mlflow
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from halden_router import DESKS
from halden_router.core import (
    audit_data,
    count_cross_split_prefix_matches,
    count_cross_split_prefix_groups,
    load_complaints,
    load_config,
    parse_desk,
    render_prompt,
    request_route,
    reserve_call,
    score_predictions,
    stratified_split,
    train_classical,
    validate_provider,
    write_rows,
)

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the Tier C router comparison.")
    parser.add_argument("--eval40", type=Path, required=True, help="Learner-specific eval-40 CSV")
    parser.add_argument("--config", type=Path, default=ROOT / "config.json")
    args = parser.parse_args()
    config = load_config(args.config)
    sample = load_complaints(ROOT / "data" / "halden_sample.csv")
    eval40 = load_complaints(args.eval40)
    if len(eval40) != 40:
        raise ValueError(f"Expected exactly 40 eval complaints; found {len(eval40)}")

    output_dir = ROOT / "outputs"
    output_dir.mkdir(exist_ok=True)
    tracking_dir = (ROOT / config["tracking_directory"]).resolve()
    tracking_dir.mkdir(parents=True, exist_ok=True)
    tracking_database = tracking_dir / "mlflow.db"
    mlflow.set_tracking_uri(f"sqlite:///{tracking_database}")
    mlflow.set_experiment("Halden-Credit-Tier-C")

    audit = audit_data(sample)
    train, heldout = stratified_split(sample, int(config["seed"]))
    audit["train_rows"] = len(train)
    audit["heldout_rows"] = len(heldout)
    audit["first_60_prefix_groups_shared_across_split"] = count_cross_split_prefix_groups(
        train, heldout
    )
    audit["heldout_rows_sharing_first_60_with_train"] = count_cross_split_prefix_matches(
        train, heldout
    )
    (output_dir / "audit.json").write_text(json.dumps(audit, indent=2) + "\n", encoding="utf-8")
    model = train_classical(train, int(config["seed"]))
    heldout_predictions = model.predict(heldout["narrative"].astype(str)).tolist()
    heldout_scores = score_predictions(heldout["desk"], heldout_predictions)
    classical_eval_predictions = model.predict(eval40["narrative"].astype(str)).tolist()
    classical_eval_scores = score_predictions(eval40["desk"], classical_eval_predictions)
    confusion = pd.DataFrame(heldout_scores["confusion_matrix"], index=DESKS, columns=DESKS)
    confusion.index.name = "actual"
    confusion.to_csv(output_dir / "classical_heldout_confusion.csv")

    with mlflow.start_run(run_name="classical-tfidf-logistic-regression"):
        mlflow.log_params(
            {
                "model": "TF-IDF + logistic regression",
                "ngram_range": "(1, 2)",
                "min_df": 2,
                "sublinear_tf": True,
                "max_iter": 1000,
                "seed": int(config["seed"]),
                "test_size": 0.2,
                "stratified": True,
            }
        )
        mlflow.log_metrics(
            {
                "heldout_accuracy": heldout_scores["accuracy"],
                "heldout_macro_f1": heldout_scores["macro_f1"],
                "eval40_accuracy": classical_eval_scores["accuracy"],
                "eval40_macro_f1": classical_eval_scores["macro_f1"],
                "eval40_misroutes_per_1000": classical_eval_scores["misroutes_per_1000"],
                "majority_baseline_accuracy": audit["majority_baseline_accuracy"],
            }
        )
        mlflow.log_artifact(str(output_dir / "classical_heldout_confusion.csv"))
        mlflow.log_dict(audit, "audit.json")

    classical_rows = []
    for row, prediction in zip(eval40.itertuples(index=False), classical_eval_predictions, strict=True):
        classical_rows.append(
            {
                "complaint_id": row.complaint_id,
                "expected_desk": row.desk,
                "predicted_desk": prediction,
                "correct": prediction == row.desk,
            }
        )
    write_rows(output_dir / "classical_eval40.csv", classical_rows)

    ledger_path = output_dir / "call_ledger.json"
    llm_rows = []
    validate_provider(config["provider"], config["model"])
    with mlflow.start_run(run_name=f"llm-{config['provider']}-{config['model']}"):
        mlflow.log_params(
            {
                "provider": config["provider"],
                "model": config["model"],
                "prompt_version": "tier-c-v1",
                "temperature": 0,
                "eval_examples": len(eval40),
            }
        )
        mlflow.log_text(render_prompt("<COMPLAINT_TEXT>"), "prompt.txt")
        for index, row in enumerate(eval40.itertuples(index=False), start=1):
            validate_provider(config["provider"], config["model"])
            call_number = reserve_call(
                config["provider"], int(config["daily_call_budget"]), ledger_path
            )
            started = time.monotonic()
            exact_prompt = render_prompt(str(row.narrative))
            response = request_route(
                config["provider"], config["model"], exact_prompt
            )
            parsed = parse_desk(response)
            llm_rows.append(
                {
                    "complaint_id": row.complaint_id,
                    "expected_desk": row.desk,
                    "prompt": exact_prompt,
                    "raw_response": response,
                    "predicted_desk": parsed or "",
                    "correct": parsed == row.desk,
                    "parseable": parsed is not None,
                    "provider": config["provider"],
                    "model": config["model"],
                    "call_number_today": call_number,
                    "latency_seconds": round(time.monotonic() - started, 3),
                }
            )
            write_rows(output_dir / "llm_eval40.csv", llm_rows)
            print(f"LLM calls completed: {index}/{len(eval40)}")
        llm_scores = score_predictions(
            eval40["desk"], [row["predicted_desk"] or None for row in llm_rows]
        )
        mlflow.log_metrics(
            {
                "eval40_accuracy": llm_scores["accuracy"],
                "eval40_macro_f1": llm_scores["macro_f1"],
                "eval40_misroutes_per_1000": llm_scores["misroutes_per_1000"],
                "unparseable_answers": sum(not row["parseable"] for row in llm_rows),
                "llm_calls_this_run": len(llm_rows),
                "provider_calls_used_today": llm_rows[-1]["call_number_today"],
                "mean_latency_seconds": sum(row["latency_seconds"] for row in llm_rows)
                / len(llm_rows),
            }
        )
        mlflow.log_artifact(str(output_dir / "llm_eval40.csv"))

    comparison = [
        {
            "router": "Classical TF-IDF + logistic regression",
            "accuracy": classical_eval_scores["accuracy"],
            "macro_f1": classical_eval_scores["macro_f1"],
            "misroutes_per_1000": classical_eval_scores["misroutes_per_1000"],
        },
        {
            "router": f"LLM ({config['provider']} / {config['model']})",
            "accuracy": llm_scores["accuracy"],
            "macro_f1": llm_scores["macro_f1"],
            "misroutes_per_1000": llm_scores["misroutes_per_1000"],
        },
    ]
    write_rows(output_dir / "comparison.csv", comparison)
    print(
        json.dumps(
            {"audit": audit, "heldout_classical": heldout_scores, "eval40": comparison},
            indent=2,
        )
    )


if __name__ == "__main__":
    main()

