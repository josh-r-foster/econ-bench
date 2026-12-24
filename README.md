# EconBench

EconBench is a benchmark for economic choice by language models. Version `1.0.0` contains two elicitation tasks and nine strategic games. The protocol studies stated choices under fixed vignettes. It does not treat those choices as realized interaction between models.

## Canonical scope

The active experiments are Independence, Time, Dictator, Ultimatum, Trust Game, Stag Hunt, Beauty Contest, Centipede Game, Public Goods, Traveller's Dilemma, and Matching Pennies. The experiment and model manifests under `config` define the release design.

Time measures discounting and sensitivity to a front end delay in repeated cross sectional choices. It does not identify within person stability over calendar time. Conditional Ultimatum and Trust responses use a strategy method design.

## Installation

Use Python 3.12 and install the pinned dependencies.

```bash
python -m pip install -r requirements.txt
```

Create a local `.env` file and set the provider keys needed for the selected
model. The file is ignored by Git.

```bash
cp .env.example .env
```

```env
OPENAI_API_KEY=...
ANTHROPIC_API_KEY=...
GOOGLE_API_KEY=...
XAI_API_KEY=...
DASHSCOPE_API_KEY=...
```

## Validation

Run the complete offline gate before any provider request.

Continuous integration runs this gate on Python 3.12 with the pinned,
CPU-only dependency subset in `requirements-test.txt`.

```bash
python -m pytest -q
python scripts/validate_protocol.py
python scripts/estimate_release.py --json
python -m compileall -q src scripts tests
git diff --check
git status --short --branch
```

## Running the benchmark

The canonical runner is `scripts/run_benchmark.py`. Native collection requires a clean Git working tree.

### One-model pilot

The designated pilot model is Gemini 3.1 Flash-Lite. The pilot command checks
Python, model registration, repository cleanliness, and `GOOGLE_API_KEY`; runs
an eight-token live endpoint smoke check; then delegates all eleven experiments
to the canonical runner.

Check prerequisites without making a provider request.

```bash
python scripts/run_pilot.py --preflight-only
```

Launch the complete pilot.

```bash
python scripts/run_pilot.py --run-id pilot-gemini-flash-lite-001 --budget pilot --max-spend-usd 2
```

Resume that run after an interruption or a provider outage.

```bash
python scripts/run_pilot.py --run-id pilot-gemini-flash-lite-001 --budget pilot --max-spend-usd 2 --resume
```

The project owner waived the independent-audit restriction for the pilot on
2026-08-28. The audit request remains available as an advisory review checklist.

Run the full active experiment set for one registered model.

```bash
python scripts/run_benchmark.py --model gpt-5.2 --run-id pilot-001 --budget pilot --max-spend-usd 10
```

Run the same experiments through the provider's discounted batch endpoint. A
batch run can take a day or more. See [Batch mode](docs/task_execution.md#batch-mode).

```bash
python scripts/run_benchmark.py --model gpt-5.2 --run-id pilot-001 --batch --budget pilot --max-spend-usd 10
```

Every paid run needs a named budget and a [spending limit](docs/task_execution.md#spending-limit).

Run a selected experiment through the same canonical path.

```bash
python scripts/run_benchmark.py --model gpt-5.2 --run-id pilot-001 --experiments independence --budget pilot --max-spend-usd 10
```

Run an offline fixture without provider requests.

```bash
python scripts/run_benchmark.py --model gpt-5.2 --run-id fixture-001 --fixture
```

The standalone task classes are compatibility and analysis helpers. They do not produce canonical release evidence.

## Results

Canonical raw and derived records are written under `data/releases/1.0.0`. The derived records are kept in the repository. Commit them with the branch that publishes a run, after the run has finished, because a paused run resumes on the commit it started from. Git ignores the raw records, batch journals, and spending ledgers, so back up the raw records separately. Changes under `data/releases` do not count as code changes when a run checks that the repository is clean.

The dashboard export checks every derived record against its raw records, so run it on a computer that has both. Dashboard files under `web/data` are projections that must reproduce from canonical records.

Results are ranked within each experiment. EconBench does not publish a combined score.

The exact protocol and interpretation limits appear in [docs/protocol.md](docs/protocol.md). The advisory independent review checklist appears in [docs/protocol_audit_request.md](docs/protocol_audit_request.md).

## Website preview and publication

The static site is served from `web/` through GitHub Pages. After updating
published result files, rebuild its catalog and run the presentation checks:

```bash
python scripts/build_web_catalog.py
python scripts/build_web_catalog.py --check
node tests/js/test_web_data.js
node tests/js/test_charts.js
python -m http.server 8000 --directory web
```

Open `http://localhost:8000`. The catalog indexes available result files; the
browser displays only experiments with observations. Missing experiments do
not become zero scores. The complete model registry stays in `web/data/models.json`.
Both the offline quality gate and Pages deployment check catalog freshness.
See [docs/website_review.md](docs/website_review.md) for the presentation audit,
current prototype coverage, and remaining release work.

## License

See `LICENSE`.
