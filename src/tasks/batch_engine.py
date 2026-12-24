"""Run experiments through provider batch endpoints, one round at a time.

A round holds every question that can be asked with the answers seen so far. The
nine fixed experiments need one round. The two adaptive experiments advance all
of their sequences together, one step per round.

The journal is the durable record of a batch run. It stores each submission
before it is sent and each answer as it is collected, so an interrupted run
resumes without paying for the same question twice. Canonical records are
rebuilt from the journal in plan order.
"""

from __future__ import annotations

import copy
import hashlib
import json
import os
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Callable

from src.models.batching import (
    BatchAnswer,
    BatchLookupUnsupported,
    BatchRequest,
    BatchSender,
    create_batch_sender,
)
from src.models.spending import Budget, SpendingLimitReached, model_price
from src.results.io import read_jsonl, write_jsonl
from src.results.provenance import require_clean_repository, utc_now
from src.results.records import build_trial_result
from src.tasks.config import (
    PROJECT_ROOT,
    RunPaths,
    active_experiments,
    canonical_run_paths,
    experiment_config,
    model_config,
)
from src.tasks.engine import (
    FixtureModel,
    ProviderOutageError,
    _metadata,
    _trial_from_completion,
    check_resume_metadata,
    complete_run,
    load_completed_run,
)
from src.tasks.runtime import (
    CompletionResult,
    is_retryable_transport_error,
    load_model_interface,
)
from src.tasks.specs import (
    BISECTION_EXPERIMENTS,
    TrialPlan,
    bidirectional_bisection_conditions,
    bisection_conditions,
    bisection_plan,
    completed_bisection_condition_ids,
    diagnostic_trial_plans,
    fixed_trial_plans,
    trial_plan_sequence,
    validation_bisection_conditions,
)

DEFAULT_POLL_SECONDS = 60.0
# Status checks cost nothing, so a brief outage should not pause a long run.
MAXIMUM_CHECK_FAILURES = 10
# Each batch can take hours, so a nearly spent budget stops the run instead of
# sending a long series of tiny batches.
MINIMUM_PARTIAL_BATCH = 25


class FixtureBatchSender(BatchSender):
    """Answer batches offline, in an order unlike the submitted one."""

    def __init__(self, interface: Any | None = None):
        self.interface = interface or FixtureModel()
        self.batches: dict[str, list[BatchRequest]] = {}

    def submit(self, label: str, requests: list[BatchRequest]) -> str:
        batch_id = f"fixture-{label}"
        self.batches[batch_id] = list(requests)
        return batch_id

    def find(self, label: str) -> str | None:
        batch_id = f"fixture-{label}"
        return batch_id if batch_id in self.batches else None

    def ended(self, batch_id: str) -> bool:
        return True

    def collect(self, batch_id: str) -> tuple[list[BatchAnswer], dict[str, Any]]:
        return [
            BatchAnswer(
                request.custom_id,
                response=self.interface.generate_response(prompt=request.prompt)[0],
                served_model=self.interface.model_id,
            )
            for request in reversed(self.batches[batch_id])
        ], {
            "type": "batch_result_missing", "message": "No fixture answer",
            "retryable": True,
        }


class BatchJournal:
    """Append-only history of one batch run."""

    def __init__(self, path: Path):
        self.path = path
        self.events: list[dict[str, Any]] = []
        if path.exists():
            self._load()

    def _load(self) -> None:
        text = self.path.read_text(encoding="utf-8")
        if text and not text.endswith("\n"):
            # The process stopped while writing its last line.
            text = text[: text.rfind("\n") + 1]
            self.path.write_text(text, encoding="utf-8")
        self.events = read_jsonl(self.path)

    def append(self, event: str, **fields: Any) -> dict[str, Any]:
        entry = {"event": event, "at": utc_now(), **fields}
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(entry) + "\n")
            handle.flush()
            os.fsync(handle.fileno())
        self.events.append(entry)
        return entry

    def of_kind(self, event: str) -> list[dict[str, Any]]:
        return [entry for entry in self.events if entry["event"] == event]

    def open_submission(self) -> dict[str, Any] | None:
        """Return the submission still waiting for answers, if there is one."""
        closed = {
            entry["label"] for entry in self.events
            if entry["event"] in {"collected", "rejected", "abandoned"}
        }
        for entry in self.of_kind("submitting"):
            if entry["label"] not in closed:
                return entry
        return None

    def batch_id(self, label: str) -> str | None:
        for entry in self.of_kind("submitted"):
            if entry["label"] == label:
                return entry["batch_id"]
        return None


def _outcome_unknown(error: Exception) -> bool:
    """Return whether a failed submission may still have created a batch."""
    status = getattr(error, "status_code", None) or getattr(error, "code", None)
    return status in {408, 500, 502, 504} or not isinstance(status, int)


@dataclass
class _Sequence:
    base: dict[str, Any]
    trials: list[dict[str, Any]]


class BatchExperiment:
    """Plan the open questions of one experiment and rebuild its records."""

    def __init__(
        self, config: dict[str, Any], metadata: dict[str, Any], paths: RunPaths
    ):
        self.config = config
        self.metadata = metadata
        self.paths = paths
        self.order_seed = metadata["protocol"]["order_seed"]
        self.adaptive = config["id"] in BISECTION_EXPERIMENTS
        self.fixed = [] if self.adaptive else fixed_trial_plans(config, self.order_seed)
        self.answers: dict[str, CompletionResult] = {}
        self._trials: dict[str, dict[str, Any]] = {}
        self._validation: list[_Sequence] | None = None
        self._primary = self._bidirectional = []
        if self.adaptive:
            self._primary = self._sequences(
                bisection_conditions(config, self.order_seed)
            )
            self._bidirectional = self._sequences(
                bidirectional_bisection_conditions(config, self.order_seed)
            )

    @staticmethod
    def _sequences(bases: list[dict[str, Any]]) -> list[_Sequence]:
        return [_Sequence(base, []) for base in bases]

    def _trial(self, plan: TrialPlan) -> dict[str, Any]:
        if plan.trial_id not in self._trials:
            self._trials[plan.trial_id] = _trial_from_completion(
                plan, 0, self.answers[plan.trial_id]
            )
        return self._trials[plan.trial_id]

    def _open_step(self, sequence: _Sequence) -> list[TrialPlan]:
        """Advance over answered steps and return the open questions of the next."""
        while (
            plan := bisection_plan(self.config, sequence.base, sequence.trials)
        ) is not None:
            step = list(sequence.trials)
            missing = []
            # Ask only for the answers that could settle the step. A tiebreaker is
            # requested in a later round if they disagree.
            maximum = plan.condition["bisection_repetitions_per_step"]
            for _ in range(max(1, maximum // 2 + 2 - plan.repetition)):
                repeat = bisection_plan(self.config, sequence.base, step)
                if repeat.trial_id in self.answers:
                    step.append(self._trial(repeat))
                    if step[-1]["validity"]["status"] != "valid":
                        # A live run stops here, so later repeats are not needed.
                        break
                else:
                    missing.append(repeat)
                    # Stands in for the open repeat so the next can be planned.
                    step.append({
                        "condition": repeat.condition,
                        "trial_metrics": {"semantic_choice": None},
                        "validity": {"status": "valid"},
                    })
            if missing:
                return missing
            sequence.trials = step
        return []

    def _open_steps(self, sequences: list[_Sequence]) -> list[TrialPlan]:
        return [plan for item in sequences for plan in self._open_step(item)]

    def open_plans(self) -> list[TrialPlan]:
        """Return every question that the answers so far allow to be asked."""
        if not self.adaptive:
            return [plan for plan in self.fixed if plan.trial_id not in self.answers]
        primary = self._open_steps(self._primary)
        plans = primary + self._open_steps(self._bidirectional)
        if primary:
            return plans
        if self._validation is None:
            # Validation repeats a sample of the primary sequences that finished.
            finished = completed_bisection_condition_ids(self.config, [
                {"trial": trial} for item in self._primary for trial in item.trials
            ])
            self._validation = self._sequences(validation_bisection_conditions(
                self.config, self.order_seed, finished
            ))
        plans += self._open_steps(self._validation)
        if plans:
            return plans
        return [
            plan for plan in diagnostic_trial_plans(self.config, self.ordered_trials())
            if plan.trial_id not in self.answers
        ]

    def ordered_trials(self) -> list[dict[str, Any]]:
        """Return the answered trials a live run would have reached, in order."""
        records: list[dict[str, Any]] = []
        for plan in trial_plan_sequence(
            self.config, records, self.fixed, self.order_seed
        ):
            if plan.trial_id not in self.answers:
                break
            records.append({"trial": self._trial(plan)})
        return records

    def _records(self) -> list[dict[str, Any]]:
        records = []
        for index, item in enumerate(self.ordered_trials()):
            record = build_trial_result(self.metadata, item["trial"])
            record["trial"]["sequence_index"] = index
            records.append(record)
        return records

    def complete(self) -> dict[str, Any]:
        return complete_run(self.metadata, self._records(), self.paths)

    def save_paused(self) -> None:
        self.metadata["run"]["status"] = "interrupted"
        self.metadata["run"]["completed_at"] = utc_now()
        if records := self._records():
            write_jsonl(self.paths.raw, records)


class BatchRun:
    """Drive all selected experiments for one model through shared rounds."""

    def __init__(
        self, *, model_id: str, run_id: str, journal: BatchJournal,
        experiments: dict[str, BatchExperiment], sender: BatchSender,
        maximum_attempts: int, poll_seconds: float,
        sleeper: Callable[[float], None], resubmit_unconfirmed: bool,
        budget: Budget | None = None,
    ):
        self.model_id = model_id
        self.budget = budget
        self.price = model_price(model_id, batch=True) if budget else None
        self.journal = journal
        self.experiments = experiments
        self.sender = sender
        self.maximum_attempts = maximum_attempts
        self.poll_seconds = poll_seconds
        self.sleeper = sleeper
        self.rejections = 0
        # The person can vouch only for the submission left open by the last
        # attempt, not for one that fails later in this attempt.
        left_open = journal.open_submission()
        self.vouched_label = (
            left_open["label"] if resubmit_unconfirmed and left_open else None
        )
        digest = hashlib.sha256(f"{model_id}\n{run_id}".encode()).hexdigest()[:12]
        self.label_prefix = f"econbench-{digest}"
        # Failed attempts since each question was last answered or given up on.
        self.attempts: dict[tuple[str, str], int] = {}
        for entry in journal.of_kind("collected"):
            self._apply(entry)
            self._settle(entry)

    def _release(self, label: str) -> None:
        """Return the money set aside for a batch that was never created."""
        if self.budget is not None:
            self.budget.settle(label, 0.0, model_id=self.model_id, questions=0)

    def _settle(self, collected: dict[str, Any]) -> None:
        """Replace the money set aside for a batch with what its answers cost."""
        if self.budget is None:
            return
        reserved = self.budget.state().open.get(collected["label"])
        if reserved is None:
            return
        answers = collected["answers"]
        usd = 0.0
        measured = []
        for item in answers:
            usage = (item["prompt_tokens"], item["completion_tokens"])
            if None not in usage:
                usd += self.price.cost(*usage)
                measured.append(usage)
            elif item["error"] is None:
                # An answer without a token count is charged its full share.
                usd += reserved / len(answers)
        self.budget.settle(
            collected["label"], usd, model_id=self.model_id, questions=len(measured),
            prompt_tokens=sum(usage[0] for usage in measured),
            completion_tokens=sum(usage[1] for usage in measured),
        )

    def _affordable(self, requests: list[BatchRequest]) -> tuple[int, float]:
        """Return how many leading questions fit the budget, and their highest cost."""
        remaining = self.budget.remaining_usd()
        total = 0.0
        for count, request in enumerate(requests):
            highest = self.price.highest_cost(request.prompt, request.max_new_tokens)
            if total + highest > remaining:
                if count < MINIMUM_PARTIAL_BATCH:
                    raise SpendingLimitReached(
                        f"{len(requests)} question(s) are still open, and the "
                        f"${remaining:.2f} left of the ${self.budget.limit_usd:.2f} "
                        f"limit safely covers only {count}"
                    )
                return count, total
            total += highest
        return len(requests), total

    def _apply(self, collected: dict[str, Any]) -> list[dict[str, Any]]:
        """Store collected answers and return failures that should pause the run."""
        stopped = []
        for item in collected["answers"]:
            key = (item["experiment"], item["trial_id"])
            error = item["error"]
            if error is not None:
                if error["retryable"] and item["attempt"] < self.maximum_attempts:
                    self.attempts[key] = item["attempt"]
                else:
                    self.attempts.pop(key, None)
                    stopped.append(item)
                continue
            experiment = self.experiments.get(item["experiment"])
            if experiment is None:
                continue
            experiment.answers[item["trial_id"]] = CompletionResult(
                status="received", response=item["response"], logprobs=None,
                attempts=item["attempt"], started_at=collected["submitted_at"],
                completed_at=collected["at"],
                # Time spent queued in a batch says nothing about model speed.
                latency_ms=None, error=None,
                prompt_tokens=item["prompt_tokens"],
                completion_tokens=item["completion_tokens"],
                provider_request_id=f"{collected['batch_id']}/{item['custom_id']}",
                served_model=item["served_model"],
            )
        return stopped

    def submit_round(self) -> dict[str, Any] | None:
        """Send every open question as one batch, or return None when done."""
        label = f"{self.label_prefix}-{len(self.journal.of_kind('submitting')) + 1:04d}"
        requests = []
        entries = {}
        for experiment_id, experiment in self.experiments.items():
            for plan in experiment.open_plans():
                custom_id = f"{label}-{len(requests) + 1:05d}"
                requests.append(BatchRequest(
                    custom_id, plan.prompt,
                    experiment.config["max_output_tokens"],
                    experiment.config["temperature"],
                ))
                entries[custom_id] = {
                    "experiment": experiment_id, "trial_id": plan.trial_id,
                    "attempt": self.attempts.get((experiment_id, plan.trial_id), 0) + 1,
                }
        if not requests:
            return None
        if self.budget is not None:
            count, highest_cost = self._affordable(requests)
            # The questions left out are asked in a later round.
            requests = requests[:count]
            entries = {item.custom_id: entries[item.custom_id] for item in requests}
            # Left over only if the last attempt stopped before sending this label.
            self._release(label)
            self.budget.reserve(label, highest_cost, model_id=self.model_id)
        submission = self.journal.append("submitting", label=label, requests=entries)
        try:
            batch_id = self.sender.submit(label, requests)
        except Exception as error:
            print(f"Sending batch {label} failed: {error}", file=sys.stderr)
            if _outcome_unknown(error):
                # The batch may exist, so the caller looks for it before resending.
                self.sleeper(self.poll_seconds)
                return submission
            self.journal.append("rejected", label=label, error=str(error))
            self._release(label)
            self.rejections += 1
            if (
                not is_retryable_transport_error(error)
                or self.rejections == MAXIMUM_CHECK_FAILURES
            ):
                raise ProviderOutageError(
                    f"the provider rejected batch {label}: {error}"
                ) from error
            self.sleeper(self.poll_seconds)
            return self.submit_round()
        self.rejections = 0
        self.journal.append("submitted", label=label, batch_id=batch_id)
        print(f"Submitted batch {batch_id} with {len(requests)} questions", file=sys.stderr)
        return submission

    def _confirm(self, label: str) -> str | None:
        """Find the batch behind a submission whose outcome was never recorded."""
        try:
            batch_id = self._check(lambda: self.sender.find(label))
        except BatchLookupUnsupported as error:
            if label != self.vouched_label:
                raise ProviderOutageError(
                    f"batch {label} may already exist, and {error}. Look for a batch "
                    "created at that time in the provider console and cancel it, then "
                    "resume with --resubmit-unconfirmed"
                ) from error
            batch_id = None
        if batch_id is None:
            self.journal.append("abandoned", label=label)
            self._release(label)
        else:
            self.journal.append("submitted", label=label, batch_id=batch_id)
        return batch_id

    def _check(self, call: Callable[[], Any]) -> Any:
        """Make a free status or download call, riding out brief outages."""
        for failures in range(1, MAXIMUM_CHECK_FAILURES + 1):
            try:
                return call()
            except BatchLookupUnsupported:
                raise
            except Exception as error:
                if (
                    not is_retryable_transport_error(error)
                    or failures == MAXIMUM_CHECK_FAILURES
                ):
                    raise ProviderOutageError(
                        f"could not check the batch: {error}"
                    ) from error
                self.sleeper(self.poll_seconds)

    def collect_round(self, submission: dict[str, Any], batch_id: str) -> None:
        while not self._check(lambda: self.sender.ended(batch_id)):
            self.sleeper(self.poll_seconds)
        answers, missing_error = self._check(
            lambda: self.sender.collect_confirmed(batch_id)
        )
        by_id = {answer.custom_id: answer for answer in answers}
        collected = self.journal.append(
            "collected", label=submission["label"], batch_id=batch_id,
            submitted_at=submission["at"],
            answers=[
                {
                    **asdict(by_id.get(custom_id)
                             or BatchAnswer(custom_id, error=missing_error)),
                    **entry,
                }
                for custom_id, entry in submission["requests"].items()
            ],
        )
        self._settle(collected)
        if stopped := self._apply(collected):
            first = stopped[0]
            raise ProviderOutageError(
                f"{len(stopped)} question(s) failed in batch {batch_id}. The first, "
                f"{first['experiment']} {first['trial_id']}, failed after "
                f"{first['attempt']} attempt(s): {first['error']['message']}"
            )

    def run(self) -> None:
        while True:
            submission = self.journal.open_submission()
            if submission is None:
                submission = self.submit_round()
                if submission is None:
                    return
            label = submission["label"]
            batch_id = self.journal.batch_id(label) or self._confirm(label)
            if batch_id is not None:
                self.collect_round(submission, batch_id)


def run_batch_mode(
    model_id: str,
    *,
    run_id: str,
    experiment_ids: list[str] | None = None,
    sender: BatchSender | None = None,
    resume: bool = False,
    release_root: str | Path | None = None,
    project_root: str | Path = PROJECT_ROOT,
    poll_seconds: float = DEFAULT_POLL_SECONDS,
    resubmit_unconfirmed: bool = False,
    sleeper: Callable[[float], None] = time.sleep,
    budget: Budget | None = None,
) -> list[dict[str, Any]]:
    """Run canonical experiments for one model through its provider's batches."""
    root = Path(project_root)
    offline = sender is not None
    if not offline:
        require_clean_repository(root)
    selected = experiment_ids or [item["id"] for item in active_experiments()]
    paths = {
        experiment_id: canonical_run_paths(
            model_id, experiment_id, run_id, project_root=root,
            release_root=release_root,
        )
        for experiment_id in selected
    }
    journal = BatchJournal(paths[selected[0]].batch_journal)
    if journal.events and not resume:
        raise FileExistsError(f"batch run already exists at {journal.path}")

    def metadata_for(experiment_id: str, started_at: str) -> dict[str, Any]:
        return _metadata(
            model_id, experiment_config(experiment_id), run_id, started_at,
            runner="fixture" if offline else "scripts/run_benchmark.py",
            project_root=root, capture_method="fixture" if offline else "native",
            request_mode="batch",
        )

    results: dict[str, dict[str, Any]] = {}
    experiments: dict[str, BatchExperiment] = {}
    if journal.events:
        saved = journal.events[0]["metadata"]
        if set(saved) != set(selected):
            raise ValueError(
                f"batch run {run_id} must resume with the same experiments: "
                + " ".join(saved)
            )
        for experiment_id in selected:
            metadata = copy.deepcopy(saved[experiment_id])
            check_resume_metadata(
                metadata, metadata_for(experiment_id, metadata["run"]["started_at"])
            )
            raw = paths[experiment_id].raw
            if raw.exists():
                records = read_jsonl(raw)
                check_resume_metadata(records[0]["metadata"], metadata)
                if done := load_completed_run(records, paths[experiment_id]):
                    results[experiment_id] = done
                    continue
            metadata["run"]["attempt"] = len(journal.of_kind("resumed")) + 2
            experiments[experiment_id] = BatchExperiment(
                experiment_config(experiment_id), metadata, paths[experiment_id]
            )
        if not experiments:
            return [results[item] for item in selected]
        journal.append("resumed")
    else:
        for item in paths.values():
            if item.raw.exists():
                raise FileExistsError(f"raw run already exists at {item.raw}")
        started_at = utc_now()
        metadata = {item: metadata_for(item, started_at) for item in selected}
        experiments = {
            item: BatchExperiment(experiment_config(item), metadata[item], paths[item])
            for item in selected
        }

    if sender is None:
        sender = create_batch_sender(
            model_config(model_id)["provider"], load_model_interface(model_id)
        )
    if not journal.events:
        journal.append("started", metadata=copy.deepcopy(metadata))

    policy = next(iter(experiments.values())).metadata["protocol"]
    run = BatchRun(
        model_id=model_id, run_id=run_id, journal=journal, experiments=experiments,
        sender=sender,
        maximum_attempts=policy["transport_retry_policy"]["maximum_retries"] + 1,
        poll_seconds=poll_seconds, sleeper=sleeper,
        resubmit_unconfirmed=resubmit_unconfirmed, budget=budget,
    )
    try:
        run.run()
    except (ProviderOutageError, SpendingLimitReached, KeyboardInterrupt):
        for experiment in experiments.values():
            experiment.save_paused()
        raise
    for experiment_id, experiment in experiments.items():
        results[experiment_id] = experiment.complete()
    return [results[item] for item in selected]
