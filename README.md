# Halden Credit: Complaint Desk Triage

A small, reproducible Tier C POC comparing a TF-IDF/logistic-regression complaint router with a configurable LLM router. It uses only the course-provided, scrubbed complaint pack. It is not a production credit-decision system.

## Setup

Use Python 3.12, then create an isolated environment:

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -e .
```

Set one provider key in the shell; never put a real key in this repository:

```bash
export GOOGLE_API_KEY="your-own-key"
```

Supported providers are `google_ai_studio` (`GOOGLE_API_KEY`), `groq` (`GROQ_API_KEY`) and `openrouter` (`OPENROUTER_API_KEY`). Update the provider and current model name in [config.json](config.json) before running; free-tier availability and model IDs change. The request client makes one request per complaint and does not retry.
On the provider limits screen, record the daily quota shown for each key before running.

## Data and Tier C run

The included `data/halden_sample.csv` and `data/drift_window.csv` are the permitted course inputs. Keep the course-provided `eval_pool.csv` outside this repo. Do not open or inspect that pool directly. Generate your personal eval-40 using the supplied script and your learner ID:

```bash
python scripts/make_eval40.py /path/to/course-pack/eval_pool.csv YOUR_LEARNER_ID data/eval40.csv
```

The helper follows the course-provided `make_eval40.py` sampling rule; it reads the supplied pool only to draw five rows per desk and writes only the eval-40. Then run the complete Tier C comparison:

```bash
python scripts/run_tier_c.py --eval40 data/eval40.csv
```

The run audits the sample; makes a stratified, fixed-seed 80/20 split; trains and evaluates TF-IDF plus logistic regression; evaluates both routers on the same eval-40; and logs the classical and LLM runs to local MLflow. The audit distinguishes all rows in repeated first-60-character groups from held-out rows whose first 60 characters also occur in training. The LLM run logs the exact prompt and raw answers. Unparseable outputs count as errors, not correct labels.

Open the tracking UI with:

```bash
mlflow ui --backend-store-uri sqlite:///.mlflow/mlflow.db
```

Generated evidence is written to ignored `outputs/` and `.mlflow/` directories: the audit, held-out confusion matrix, per-example predictions, comparison metrics, and local provider call ledger. Record all provider calls made outside this runner (including the task gate) against the provider's displayed quota. The local ledger counts requests before sending them and resets by local calendar date; provider reset times may differ, so use the provider's limits screen as the authority. Tier C's hard cap is 50 calls. Stop at the cap; do not create extra accounts.

## Required LLM task gate

Choose a misrouted eval-40 complaint (or the weakest-reason example if all 40 were correct), using its zero-based row index:

```bash
python scripts/run_task_gate.py --index 0
```

The script records the exact initial prompt/response, asks you to write two distinct weaknesses and a corrected prompt template containing `{{complaint}}`, then records the corrected response in `outputs/task_gate.json`. This makes two additional provider calls and adds them to the call ledger. Do not include personal details from outside the course pack.

## Memo and interpretation

Complete [memo.md](memo.md) after the run. Interpret accuracy against the majority-desk baseline; report accuracy, macro-F1 and misroutes per 1,000 for both routers. Explain what the results mean for Halden's re-route queue, recommend what you would deploy, and name the number that would change your recommendation. Do not claim production readiness from this POC.

