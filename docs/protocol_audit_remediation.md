# Remediation record for the independent audits

## Status

The first audit and the repeat audit returned `FAIL`, and their corrections are
retained below. On 2026-08-28, the project owner explicitly waived the
independent-audit restriction for the one model pilot. Audit review is now
advisory and no longer blocks pilot provider requests.

## Repeat audit corrections

| Account | Correction | Evidence |
| --- | --- | --- |
| A4 | Amount parsers require valid thousands grouping and at most two decimal places. Beauty Contest requires an integer | `src/tasks/response_formats.py`, `tests/test_repeat_audit.py` |
| A7 | Validation retests preserve option order. Only bidirectional checks reverse it. Independence ordering checks cover both axes and skip pairs whose brackets overlap | `src/tasks/specs.py`, `tests/test_repeat_audit.py` |
| A8 | OpenAI, Anthropic, and Google SDK retry layers are disabled. The canonical runtime owns all retries | `src/models`, `src/tasks/runtime.py`, `tests/test_repeat_audit.py` |
| A9 | Independence fits normalized quadratic utility. Time selects models by the Bayesian information criterion. Traveller dollar means remain condition specific | `src/results/aggregation.py`, `tests/test_repeat_audit.py` |
| A10 | Release outputs do not count as code changes during collection. Native dirty records and stale experiment settings are invalid. Resume checks the revision and immutable metadata before provider access | `.gitignore`, `src/tasks/engine.py`, `src/results/validation.py`, `tests/test_repeat_audit.py` |
| A11 | Direct dependencies are pinned. Provider SDK package names, versions, and disabled retries are recorded | `requirements.txt`, `src/models/inference_controls.py`, `tests/test_provider_parameters.py` |
| A12 | Every adaptive midpoint receives three responses and advances by majority choice. Ultimatum thresholds use weighted isotonic regression | `config/experiments.json`, `src/tasks/specs.py`, `src/results/aggregation.py`, `tests/test_repeat_audit.py` |
| A13 | The public README uses only the canonical runner and states the interpretation limits. Metric and protocol documents describe the operative estimators | `README.md`, `docs/protocol.md`, `docs/experiment_metrics.md` |

## Corrected workload

When every elicitation sequence brackets and completes, the planner schedules 2,787 Independence calls, 3,029 Time calls, and 2,490 strategic game calls. This maximum is 8,306 calls per model and 132,896 calls for the 16 model cohort. Censored sequences stop early. The estimate excludes retries and replacement runs.

## Task review of 2026-12-23

A later review removed 30 Trust receiver calls whose only feasible answer was zero. The planner now schedules 2,460 strategic game calls, 8,276 calls per model, and 132,416 calls for the 16 model cohort. The review also revised scoring and run acceptance. `docs/protocol.md` describes the operative rules. Earlier entries in this record that mention a beta norm tolerance or 8,306 calls are historical.

## Option order review of 2026-12-24

The first full results showed that some models favor one position in Time and Independence. Every primary condition in those two experiments is now asked in both option orders. To limit the added calls, a step stops once two answers agree and each sequence uses seven midpoints instead of ten. When every pair of answers agrees, the planner schedules 2,499 Independence calls, 2,723 Time calls, and 7,682 calls per model. Tiebreakers add to these counts. Rescoring the `openai-001` answers under these rules changed the Independence deviation by at most 0.1 percentage points. Earlier call counts in this record are historical.

## Final audit corrections

| Finding | Correction | Evidence |
| --- | --- | --- |
| Release integrity | The release validator rejects fixture capture. Canonical validation reconstructs the complete trial plan and rejects missing or extra trials | `scripts/validate_results.py`, `src/results/validation.py`, `tests/test_final_audit_remediation.py` |
| Prompt binding | Every canonical prompt, condition, parser result, semantic choice, and adaptive transition reproduces from the manifest derived plan | `src/tasks/specs.py`, `src/results/validation.py`, `tests/test_final_audit_remediation.py` |
| Independence bracketing | Axis references are excluded. The chosen axis follows an observed comparison with the sure middle outcome. A second endpoint comparison must reverse before bisection | `src/tasks/specs.py`, `src/results/aggregation.py`, `tests/test_final_audit_remediation.py` |
| Time censoring | Both payment endpoints are tested before bisection. Noncrossing sequences are reported as censored and excluded from finite rate fits | `src/tasks/specs.py`, `src/results/aggregation.py`, `schemas/experiment-metrics.schema.json` |
| Display fidelity | Stored probability and payment treatments equal the values shown by the canonical prompts | `src/tasks/specs.py`, `tests/test_final_audit_remediation.py` |
| Provider retries | The outer retry policy recognizes real HTTPX transport errors and Google server errors | `src/tasks/runtime.py`, `tests/test_final_audit_remediation.py` |
| Model lifecycle | The deprecated o3 snapshot is retired and excluded from every release cell. The GPT-4o 2024-11-20 snapshot remains active because the provider deprecation ledger lists only the older 2024-05-13 snapshot | `config/models.json`, `config/release_matrix.json`, `config/model_availability.json` |
| Interpretation | The strategic estimands describe stated choices. Beauty Contest reports distance from the zero Nash benchmark | `config/experiments.json`, `docs/protocol.md` |

## Waived gate

The final audit found that validation sources were sampled from all planned
elicitation conditions before completion was known. The canonical planner now
finishes the primary phase first and samples the floor of the configured
fraction only from finite completed sequences. A mixed completed/censored Time
regression verifies the eligible set, retest count, phase boundary, and derived
metric count. CI now exercises the documented Python 3.12 contract with pinned
CPU-only test dependencies.

The earlier remediation did not authorize a pilot call. The project owner's
2026-08-28 direction supersedes that restriction and authorizes proceeding
without an all-pass repeat audit. A later audit remains useful but advisory.
The clean-repository and canonical-validation controls remain mandatory.
