# Halden Credit: Complaint Desk Triage

## Situation
Halden must route free-text complaints to one of eight desks. The course sample is imbalanced; use the measured majority-desk baseline to put accuracy in context.

## What I built
TODO: Describe the classical and LLM routers, fixed-seed split, eval-40, and MLflow evidence in your own words.

## Results
| Router | Accuracy | Macro-F1 | Misroutes per 1,000 |
|---|---:|---:|---:|
| TF-IDF + logistic regression | TODO | TODO | TODO |
| LLM (provider/model) | TODO | TODO | TODO |

TODO: Add the majority-desk baseline and one evidence-based observation about the re-route queue.

## What I would deploy
TODO: Choose a router and say which measured result would change your recommendation. Keep a human review path for uncertain cases.

## Risks
TODO: Describe observed failure modes, the task-gate critique, and who is affected by a misroute.

## What I would monitor
TODO: Name a small weekly set of quality, failure, quota/cost, latency, and desk-mix checks.
