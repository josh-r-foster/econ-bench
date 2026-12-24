# Canonical task execution

## Execution path

All active task commands use the shared engine in `src/tasks/engine.py`. The engine reads the model and experiment manifests before loading a provider. The stable benchmark model identifier remains in result metadata. The provider receives the pinned endpoint recorded in the model manifest.

Each task module retains its prompt builders, response parsers, and analysis helpers. The task command delegates collection to the shared engine. Strategic game helpers receive a model interface through their constructor and do not rely on mutable module state. The older adaptive elicitation analysis classes remain available for compatibility. Their command path does not run them.

## Results

The shared path resolver in `src/tasks/config.py` constructs every canonical raw and derived location. A run identifier is required by the engine and is shared by the raw trial records and the derived aggregate. Every observed trial is checkpointed before the next request begins.

Resume loads the existing raw file for the same model, experiment, and run identifier. Valid and invalid records remain unchanged. An interrupted or provider failure record holds no response, so it is removed and the same trial is requested again. A trial that received a response is never requested twice.

## Failures

Provider exceptions receive at most two retries after the initial request. The waits follow the frozen two and four second schedule. An exhausted or nonretryable call is recorded as a provider error trial with an empty metric object. The run is then marked interrupted, and the command stops with a nonzero exit code before any further request. Resume the same run identifier once the provider is available. The run attempt number increases on each resume.

A returned completion is parsed once. An ambiguous or infeasible completion becomes an invalid response trial. It is not retried and is never replaced with a default choice. A failed bisection step prevents an estimate for its full sequence.

## Batch mode

`python scripts/run_benchmark.py --model MODEL --batch` sends questions through the provider's batch endpoint, which costs less than live calls. It supports OpenAI, Anthropic, Google, xAI, and hosted Qwen models on Alibaba. The prompts, request parameters, parsers, and metrics are the same as in a live run. Each run records `request_mode` as `live` or `batch` in its provider options.

A round contains every question that can be asked with the answers seen so far. The nine fixed experiments need one round. Independence and Time advance all of their sequences together and share rounds. A full run needs at least 19 rounds. Each tiebreaker adds a round to its sequence, and retries add one for each round of retries. Most providers finish a batch within hours but allow 24 hours or more, so the command can run for days. The first two responses in a step are requested together, and a third only if they disagree. If the first is invalid, the second is left out of the canonical records, because a live run would not have requested it.

The journal at `data/releases/1.0.0/batches/{model_key}/{run_id}.jsonl` records every submission before it is sent and every answer received. Stopping the command does not stop a batch that was already submitted. Repeat the command with the same run identifier and `--resume` to collect it. The canonical raw file is written when the run pauses or completes, with trials in plan order.

An answer from a model other than the requested one pauses the run and is not sent again until it is resumed.

A failed or expired question is sent again in the next round, up to the same three attempts as a live call. After that the run pauses. Batch trials record no latency, because queueing time says nothing about the model.

If the connection fails while a batch is being submitted, the runner looks for the batch by name before sending it again. Anthropic batches have no name, so that run pauses. Check the Anthropic console, cancel the batch if it exists, then resume with `--resubmit-unconfirmed`.

## Spending limit

A paid run needs `--budget NAME` and `--max-spend-usd AMOUNT`. Runs that share a name share one limit, across models and across live and batch mode. The ledger at `data/releases/spending/{name}.jsonl` keeps the limit it was created with.

Before a question is sent, its highest possible cost is set aside, using the full output limit and the price in `config/model_pricing.json`. When the answer arrives, that amount is replaced by the cost of the tokens used. A question that does not fit is not sent. In batch mode, a round that does not fit is split into smaller batches, and the run stops when fewer than 25 questions fit. A stopped run keeps its answers and can resume. The limit is only as accurate as the recorded prices, so review them first.

`python scripts/report_spending.py NAME` shows what each model cost and what a full batch run would cost at the same answer length.

## Metrics

Canonical aggregation excludes every nonvalid trial from substantive denominators. Trial counts retain all validity states. Repeated strategic estimates include a standard error for the primary pooled estimand. Valid and invalid response rates include binomial standard errors.

## Offline execution

The benchmark runner provides a deterministic fixture provider. It exercises the same prompts, parsers, checkpoints, schemas, aggregation, and validation as a hosted run. It makes no network request.
