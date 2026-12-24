"""Batch runs must match live runs and never pay twice for a question."""

import copy
import hashlib
from dataclasses import replace

import pytest

from scripts import run_benchmark
from src.models.batching import BatchLookupUnsupported, failure
from src.results.io import read_jsonl
from src.results.validation import validate_result_pair
from src.tasks import batch_engine, engine
from src.tasks.config import canonical_run_paths, experiment_config

MODEL = "gpt-5.2"


def small_config(experiment_id):
    config = copy.deepcopy(experiment_config(experiment_id))
    if "repetitions_per_condition" in config["settings"]:
        config["settings"]["repetitions_per_condition"] = 2
    if experiment_id == "ultimatum":
        config["settings"].update(
            pool_amounts=[10, 100], proposer_repetitions_per_condition=2,
            responder_repetitions_per_condition=2,
        )
    if experiment_id == "time":
        config["settings"].update(
            amounts=[100], delay_months=[1, 12], front_end_delay_months=[0, 1],
            validation_fraction=0.5,
        )
    if experiment_id == "independence":
        config["settings"].update(grid_divisions=4, validation_fraction=0.5)
    return config


@pytest.fixture(autouse=True)
def small_experiments(monkeypatch):
    monkeypatch.setattr(engine, "experiment_config", small_config)
    monkeypatch.setattr(batch_engine, "experiment_config", small_config)


class UnevenModel(engine.FixtureModel):
    """Give an unusable answer to about one prompt in ``one_in``."""

    def __init__(self, one_in=40):
        self.one_in = one_in

    def generate_response(self, *, prompt, **kwargs):
        if hashlib.sha256(prompt.encode()).digest()[0] % self.one_in == 0:
            return "no answer", None
        return super().generate_response(prompt=prompt, **kwargs)


class Provider(batch_engine.FixtureBatchSender):
    """A simulated provider that records what it was asked."""

    def __init__(self, interface=None):
        super().__init__(interface)
        self.asked = []

    def submit(self, label, requests):
        self.asked.append([request.prompt for request in requests])
        return super().submit(label, requests)


def run(sender, root, run_id="batch", experiments=("dictator",), **options):
    return batch_engine.run_batch_mode(
        MODEL, run_id=run_id, experiment_ids=list(experiments), sender=sender,
        release_root=root, sleeper=lambda _seconds: None, **options,
    )


def journal(root, run_id="batch"):
    return read_jsonl(root / "batches" / MODEL / f"{run_id}.jsonl")


def observed(records):
    return [
        {
            key: record["trial"][key]
            for key in (
                "trial_id", "sequence_index", "condition", "prompt", "parser",
                "validity", "trial_metrics",
            )
        } | {"response": record["trial"]["response"]["raw_text"]}
        for record in records
    ]


@pytest.mark.parametrize("experiment_id", ["ultimatum", "time", "independence"])
@pytest.mark.parametrize("model", [engine.FixtureModel, UnevenModel])
def test_batch_run_matches_a_live_run(monkeypatch, tmp_path, experiment_id, model):
    # Live runs rewrite their file after every answer, which is slow here.
    monkeypatch.setattr(engine, "write_jsonl", lambda _path, _records: None)
    live = engine.run_experiment(
        MODEL, experiment_id, run_id="live", interface=model(), release_root=tmp_path,
    )
    [batched] = run(Provider(model()), tmp_path, experiments=[experiment_id])
    assert observed(batched["raw"]) == observed(live["raw"])
    assert (
        batched["derived"]["aggregate_metrics"] == live["derived"]["aggregate_metrics"]
    )
    assert validate_result_pair(batched["raw"], batched["derived"]) == []
    options = batched["derived"]["metadata"]["model"]["parameters"]["provider_options"]
    assert options["request_mode"] == "batch"


def test_experiments_share_rounds_and_fixed_ones_need_only_the_first(tmp_path):
    provider = Provider()
    run(provider, tmp_path, experiments=["time", "independence", "dictator"])
    # Two range checks and seven steps, the same again for validation sequences,
    # then the diagnostics that depend on both.
    assert len(provider.asked) == 19
    dictator = small_config("dictator")
    prompts = {plan.prompt for plan in engine.fixed_trial_plans(dictator, "any")}
    assert prompts <= set(provider.asked[0])
    assert not any(prompts & set(asked) for asked in provider.asked[1:])


def test_repeats_after_an_unusable_answer_are_left_out_of_the_records(tmp_path):
    class FirstRepeatFails(Provider):
        def collect(self, batch_id):
            answers, missing = super().collect(batch_id)
            first = self.batches[batch_id][0].custom_id
            if len(self.asked) == 1:
                answers = [
                    replace(item, response="unclear")
                    if item.custom_id == first else item
                    for item in answers
                ]
            return answers, missing

    [result] = run(FirstRepeatFails(), tmp_path, experiments=["time"])
    first_sequence = result["raw"][0]["trial"]["condition_id"]
    trials = [
        record["trial"] for record in result["raw"]
        if record["trial"]["condition_id"] == first_sequence
    ]
    assert [item["validity"]["status"] for item in trials] == ["invalid_response"]
    # The second answer was paid for, so the journal still holds it.
    kept = [
        item["trial_id"] for item in journal(tmp_path)[3]["answers"]
        if item["trial_id"].startswith(first_sequence + "-b")
    ]
    assert len(kept) == 2


def test_a_disagreement_is_settled_by_a_third_answer_in_a_later_round(tmp_path):
    class FirstPairDisagrees(Provider):
        def collect(self, batch_id):
            answers, missing = super().collect(batch_id)
            if len(self.asked) == 1:
                second = self.batches[batch_id][1].custom_id
                other = {"CHOICE=A": "CHOICE=B", "CHOICE=B": "CHOICE=A"}
                answers = [
                    replace(item, response=other[item.response])
                    if item.custom_id == second else item
                    for item in answers
                ]
            return answers, missing

    provider = FirstPairDisagrees()
    [result] = run(provider, tmp_path, experiments=["time"])
    assert validate_result_pair(result["raw"], result["derived"]) == []
    repeats = [record["trial"]["repetition"] for record in result["raw"]]
    assert repeats[:4] == [1, 2, 3, 1]
    assert repeats.count(3) == 1


class Flaky(Provider):
    """Fail one question ``failures`` times before answering it."""

    def __init__(self, failures, retryable=True):
        super().__init__()
        self.failures = failures
        self.retryable = retryable
        self.target = None

    def collect(self, batch_id):
        answers, missing = super().collect(batch_id)
        self.target = self.target or self.batches[batch_id][0].prompt
        target = next(
            item.custom_id for item in self.batches[batch_id]
            if item.prompt == self.target
        )
        if self.failures:
            self.failures -= 1
            answers = [
                failure(target, "expired", "ran out of time", retryable=self.retryable)
                if item.custom_id == target else item
                for item in answers
            ]
        return answers, missing


def test_failed_questions_are_sent_again_on_their_own(tmp_path):
    provider = Flaky(failures=2)
    [result] = run(provider, tmp_path)
    assert [len(asked) for asked in provider.asked] == [len(result["raw"]), 1, 1]
    attempts = sorted(
        record["trial"]["transport"]["attempts"] for record in result["raw"]
    )
    assert attempts == [1] * (len(attempts) - 1) + [3]


@pytest.mark.parametrize("failures, retryable, rounds", [(3, True, 3), (1, False, 1)])
def test_a_question_that_keeps_failing_pauses_and_resumes(
    tmp_path, failures, retryable, rounds
):
    provider = Flaky(failures, retryable)
    with pytest.raises(engine.ProviderOutageError, match="ran out of time"):
        run(provider, tmp_path)
    assert len(provider.asked) == rounds

    [result] = run(provider, tmp_path, resume=True)
    assert len(provider.asked[-1]) == 1
    assert result["derived"]["metadata"]["run"]["attempt"] == 2
    assert validate_result_pair(result["raw"], result["derived"]) == []


def test_an_answer_from_another_model_pauses_without_being_saved(tmp_path):
    class Rerouted(Provider):
        def collect(self, batch_id):
            answers, missing = super().collect(batch_id)
            if len(self.asked) == 1:
                answers[0] = replace(answers[0], served_model="another-model")
            return answers, missing

    provider = Rerouted()
    with pytest.raises(engine.ProviderOutageError, match="another-model answered"):
        run(provider, tmp_path)
    assert len(provider.asked) == 1
    rejected = [
        item for entry in journal(tmp_path) if entry["event"] == "collected"
        for item in entry["answers"] if item["error"]
    ]
    assert [item["response"] for item in rejected] == [None]

    [result] = run(provider, tmp_path, resume=True)
    assert [len(asked) for asked in provider.asked] == [len(result["raw"]), 1]
    assert {
        record["trial"]["response"]["served_model"] for record in result["raw"]
    } == {"offline-fixture"}


def test_missing_answers_are_treated_as_failures(tmp_path):
    class Forgetful(Provider):
        def collect(self, batch_id):
            answers, missing = super().collect(batch_id)
            return (answers[1:] if len(self.asked) == 1 else answers), missing

    provider = Forgetful()
    run(provider, tmp_path)
    assert [len(asked) for asked in provider.asked][1:] == [1]


def test_stopping_while_waiting_does_not_resend_the_batch(tmp_path):
    provider = Provider()
    provider.ended = lambda _batch_id: (_ for _ in ()).throw(KeyboardInterrupt)
    with pytest.raises(KeyboardInterrupt):
        run(provider, tmp_path)
    del provider.ended
    run(provider, tmp_path, resume=True)
    assert len(provider.asked) == 1


def test_a_batch_created_before_a_lost_connection_is_found_not_resent(tmp_path):
    class LostReply(Provider):
        def submit(self, label, requests):
            super().submit(label, requests)
            raise ConnectionError("reply lost")

    provider = LostReply()
    run(provider, tmp_path)
    assert len(provider.asked) == 1


class Unsearchable(Provider):
    lose_replies = True

    def submit(self, label, requests):
        batch_id = super().submit(label, requests)
        if self.lose_replies:
            raise ConnectionError("reply lost")
        return batch_id

    def find(self, label):
        raise BatchLookupUnsupported("batches carry no name")


def test_an_unconfirmed_batch_waits_for_the_person(tmp_path):
    provider = Unsearchable()
    for resume in (False, True):
        with pytest.raises(engine.ProviderOutageError, match="--resubmit-unconfirmed"):
            run(provider, tmp_path, resume=resume)
    assert len(provider.asked) == 1

    # Vouching for the first batch must not cover the one that replaces it.
    with pytest.raises(engine.ProviderOutageError, match="--resubmit-unconfirmed"):
        run(provider, tmp_path, resume=True, resubmit_unconfirmed=True)
    assert len(provider.asked) == 2

    provider.lose_replies = False
    run(provider, tmp_path, resume=True, resubmit_unconfirmed=True)
    assert len(provider.asked) == 3


@pytest.mark.parametrize("status, sends", [(429, 2), (400, 1)])
def test_only_temporary_rejections_are_sent_again(tmp_path, status, sends):
    class Rejected(Exception):
        status_code = status

    class Busy(Provider):
        def submit(self, label, requests):
            batch_id = super().submit(label, requests)
            if len(self.asked) == 1:
                raise Rejected("not now")
            return batch_id

    provider = Busy()
    if status == 400:
        with pytest.raises(engine.ProviderOutageError, match="rejected"):
            run(provider, tmp_path)
    else:
        run(provider, tmp_path)
    assert len(provider.asked) == sends


def test_a_torn_journal_line_is_dropped(tmp_path):
    path = tmp_path / "journal.jsonl"
    first = batch_engine.BatchJournal(path)
    first.append("started")
    with path.open("a") as handle:
        handle.write('{"event": "submi')
    second = batch_engine.BatchJournal(path)
    second.append("resumed")
    assert [item["event"] for item in read_jsonl(path)] == ["started", "resumed"]


def test_runs_keep_the_mode_and_experiments_they_started_with(tmp_path):
    with pytest.raises(engine.ProviderOutageError):
        run(Flaky(1, retryable=False), tmp_path)
    with pytest.raises(FileExistsError):
        run(Provider(), tmp_path)
    with pytest.raises(ValueError, match="same experiments"):
        run(Provider(), tmp_path, experiments=["ultimatum"], resume=True)
    with pytest.raises(ValueError, match="started in batch mode"):
        engine.run_experiment(
            MODEL, "dictator", run_id="batch", interface=engine.FixtureModel(),
            resume=True, release_root=tmp_path,
        )


def test_resuming_a_finished_run_asks_nothing(tmp_path):
    run(Provider(), tmp_path)
    provider = Provider()
    [result] = run(provider, tmp_path, resume=True)
    assert provider.asked == []
    assert result["derived"]["metadata"]["run"]["status"] == "completed"


def test_command_runs_and_explains_a_pause(monkeypatch, tmp_path, capsys):
    command = [
        "--model", MODEL, "--run-id", "cli", "--fixture", "--batch",
        "--poll-seconds", "0", "--experiments", "dictator",
        "--release-root", str(tmp_path),
    ]
    monkeypatch.setattr(
        run_benchmark, "FixtureBatchSender", lambda: Flaky(1, retryable=False)
    )
    assert run_benchmark.main(command) == 1
    assert "--run-id cli --resume" in capsys.readouterr().err
    monkeypatch.setattr(run_benchmark, "FixtureBatchSender", Provider)
    assert run_benchmark.main([*command, "--resume"]) == 0
    paths = canonical_run_paths(MODEL, "dictator", "cli", release_root=tmp_path)
    assert paths.derived.exists()
