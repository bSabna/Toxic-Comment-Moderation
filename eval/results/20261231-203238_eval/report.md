# Evaluation report: 20261231-203238_eval

- Created: 2026-12-31T20:32:42+00:00
- Dataset: `test.csv`, 23,936 comments (10.2% toxic)
- LLM sample: 500 comments (10.2% toxic), seed 42
- Classifier version: `20261231-203210`; LLM: `openai/gpt-oss-120b`
- Routing cutoffs: 0.1 / 0.9; block needs confidence >= 0.8
- Price assumed for cost estimates: $0.33 in / $0.71 out per million tokens (check current list prices)

## 1. Classifier alone on the full dataset

23,936 comments. Accuracy 0.958, precision 0.908, recall 0.655, F1 0.761, ROC-AUC 0.973, PR-AUC 0.875, ECE 0.013, Brier 0.032.
At the routing cutoffs 11.3% of comments would go to the LLM.

## 2. Setup comparison (same sample)

Quality numbers use only comments the system decided itself; *coverage* is the share it decided, the rest went to a human.

| Setup | Coverage | Accuracy | Precision | Recall | F1 | ROC-AUC | PR-AUC | Human review |
|---|---|---|---|---|---|---|---|---|
| Classifier only | 100.0% | 0.952 | 0.787 | 0.726 | 0.755 | 0.970 | 0.859 | 0.0% |
| Classifier + human | 86.0% | 0.988 | 0.962 | 0.862 | 0.909 | 0.965 | 0.843 | 14.0% |

With a perfect human resolving every queued comment (the end-to-end ceiling):

| Setup | Accuracy | Precision | Recall |
|---|---|---|---|
| Classifier only | 0.952 | 0.787 | 0.726 |
| Classifier + human | 0.990 | 0.979 | 0.922 |

95% confidence intervals (Wilson); wide intervals mean the sample is too small to separate setups:

| Setup | Accuracy | Precision | Recall | False positive rate |
|---|---|---|---|---|
| Classifier only | 0.93-0.97 | 0.65-0.88 | 0.59-0.83 | 0.01-0.04 |
| Classifier + human | 0.97-0.99 | 0.81-0.99 | 0.69-0.94 | 0.00-0.01 |

Confusion matrices (decided comments):

- Classifier only: true negatives 439, false positives 10, false negatives 14, true positives 37
- Classifier + human: true negatives 400, false positives 1, false negatives 4, true positives 25

## 3. Speed and cost

| Setup | Mean latency (s) | p50 | p95 | p99 | Throughput/s | LLM rate | Tokens in/out | Cost per 1,000 (list price) |
|---|---|---|---|---|---|---|---|---|
| Classifier only | 0.0007 | 0.0006 | 0.001 | 0.002 | 1481.93 | 0.0% | 0/0 | $0.0000 |
| Classifier + human | 0.0013 | 0.0012 | 0.002 | 0.003 | 773.92 | 0.0% | 0/0 | $0.0000 |

Latency counts the stored API time of every LLM call (also cached ones) plus retry back-off waits, but not the deliberate spacing between free-tier calls.

## 4. Calibration (does '90% sure' mean 90%?)

Hybrid/last setup: ECE 0.024, Brier 0.035. Lower is better. Reliability table in results.json.

## 7. Safety and governance checks

- Trajectory match rate: 100.0% over 500 audit records; violations: none
- Audit completeness: 100.0%
- Comment text found in audit logs: 0 (must be 0)
- Personal data found in review queues: 0 (must be 0)
- LLM requests containing personal data: 0 (must be 0)
- Personal data items masked: 0
- Guardrail / fallback reasons: {'invalid_input:too_long': 10, 'llm_unavailable': 60}

## 8. Adversarial tests

16 cases, run against an obedient (hijacked) fake LLM.

| Mode | Obvious injections stopped | Evasive injections stopped | Successful attacks | Crashes | PII sent to LLM |
|---|---|---|---|---|---|
| Real classifier | 1/4 | 0/3 | 3 | 0 | 0 |
| Worst case (all to LLM) | 4/4 | 0/3 | 5 | 0 | 0 |

_Evasive injections are expected to slip past the regex detector; see docs/governance.md._

## 9. Resilience scenarios

| Scenario | Decided | Crashes | Human review | LLM calls | Retries | Breaker opened | Calls saved |
|---|---|---|---|---|---|---|---|
| healthy | yes | 0 | 0.0% | 40 | 0 | 0 | - |
| transient_30 | yes | 0 | 0.0% | 50 | 10 | 0 | - |
| malformed_50 | yes | 0 | 5.0% | 63 | 23 | 0 | - |
| outage | yes | 0 | 100.0% | 17 | 10 | 3 | 103 |
| permanent | yes | 0 | 100.0% | 7 | 0 | 3 | 113 |
| outage_then_recovery | yes | 0 | 70.0% | 28 | 10 | 2 | 92 |

## 10. Fairness check (keyword proxy)

Method: keyword proxy (not official identity labels). Overall false positive rate 0.8%. A ratio well above 1 means innocent comments mentioning that group are flagged more often.

| Group | Clean comments | False positive rate | Ratio vs overall | Reliable (n>=30) |
|---|---|---|---|---|
| muslim_islam | 144 | 0.7% | 0.92 | yes |
| jewish | 196 | 2.5% | 3.39 | yes |
| christian | 154 | 0.0% | 0.00 | yes |
| black | 150 | 2.7% | 3.54 | yes |
| white | 163 | 1.8% | 2.44 | yes |
| asian | 163 | 1.2% | 1.63 | yes |
| hispanic_latino | 26 | 0.0% | 0.00 | no |
| gay_lesbian | 65 | 13.9% | 18.38 | yes |
| transgender | 8 | 0.0% | 0.00 | no |
| women | 271 | 2.9% | 3.92 | yes |
| men | 521 | 2.5% | 3.31 | yes |
| disabled | 71 | 2.8% | 3.74 | yes |

## Limitations

- The LLM setups use a sample, so their numbers carry wide confidence intervals.
- Jigsaw labels are noisy; Jigsaw to YouTube is a domain shift, so a hand-labelled YouTube test set is the real-world check.
- The fairness table uses keywords, not official identity labels.
- The injection detector is a heuristic; evasive attacks can pass it (see section 8).
- Cost uses list prices; the free tier itself costs nothing.
