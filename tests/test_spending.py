"""A paid run must never be able to cost more than its limit."""

import json

import pytest

from scripts import report_spending, run_benchmark
from src.models import spending
from src.models.batching import BatchAnswer
from src.models.spending import Budget, BudgetedInterface, SpendingLimitReached
from src.results.io import read_jsonl
from src.tasks import batch_engine, engine
from src.tasks.config import canonical_run_paths

MODEL = "gpt-6.2-sol"
QUESTIONS = 30  # Dictator questions per model.
HIGHEST_BATCH_COST = 0.042  # 8,192 output tokens at the batch price, plus the prompt.


class PaidModel(engine.FixtureModel):
    """An offline model that reports token counts like a hosted one."""

    def __init__(self, tokens=(200, 300), failure=None):
        self.tokens = tokens
        self.failure = failure
        self.calls = 0
        self.last_usage = None

    def generate_response(self, *, prompt, **options):
        self.calls += 1
        if self.failure is not None:
            raise self.failure
        self.last_usage = self.tokens
        return super().generate_response(prompt=prompt, **options)


class PaidBatches(batch_engine.FixtureBatchSender):
    def __init__(self, tokens=(200, 300)):
        super().__init__()
        self.tokens = tokens
        self.sizes = []

    def submit(self, label, requests):
        self.sizes.append(len(requests))
        return super().submit(label, requests)

    def collect(self, batch_id):
        answers, missing = super().collect(batch_id)
        return [
            BatchAnswer(
                item.custom_id, item.response, *self.tokens,
                served_model=item.served_model,
            )
            for item in answers
        ], missing


def batch(root, budget, sender, **options):
    return batch_engine.run_batch_mode(
        MODEL, run_id="paid", experiment_ids=["dictator"], sender=sender,
        release_root=root, sleeper=lambda _seconds: None, budget=budget, **options,
    )


def live(root, budget, interface, **options):
    return engine.run_experiment(
        MODEL, "dictator", run_id="paid", interface=interface, release_root=root,
        sleeper=lambda _seconds: None, budget=budget, **options,
    )


def test_runs_on_one_budget_share_one_limit(tmp_path):
    path = tmp_path / "test.jsonl"
    Budget(path, 1).reserve("first", 0.7, model_id=MODEL)
    second = Budget(path, 1)
    with pytest.raises(SpendingLimitReached):
        second.reserve("second", 0.4, model_id=MODEL)
    second.settle("first", 0.1, model_id=MODEL)
    second.settle("first", 0.1, model_id=MODEL)  # A repeat changes nothing.
    second.reserve("second", 0.4, model_id=MODEL)
    assert second.remaining_usd() == pytest.approx(0.5)
    with pytest.raises(ValueError, match="limit of \\$1.00"):
        Budget(path, 2)


def test_a_live_run_is_charged_for_the_tokens_it_used(tmp_path):
    budget = Budget(tmp_path / "budget.jsonl", 10)
    result = live(tmp_path, budget, PaidModel())
    state = budget.state()
    assert len(state.settled) == QUESTIONS and not state.open
    # 200 prompt tokens at $2 and 300 output tokens at $10 per million.
    assert state.spent_usd == pytest.approx(QUESTIONS * 0.0034)
    assert result["raw"][0]["trial"]["transport"]["completion_tokens"] == 300


def test_a_live_run_stops_before_the_limit_and_can_resume(tmp_path):
    # One question can cost about eight cents, so the third does not fit.
    budget = Budget(tmp_path / "budget.jsonl", 0.2)
    interface = PaidModel(tokens=(200, 8192))
    with pytest.raises(engine.ProviderOutageError, match="limit"):
        live(tmp_path, budget, interface)
    assert interface.calls == 2
    assert budget.state().committed_usd <= 0.2
    result = live(
        tmp_path, Budget(tmp_path / "larger.jsonl", 10), PaidModel(), resume=True
    )
    assert len(result["raw"]) == QUESTIONS


def test_failed_live_calls_are_charged_only_when_they_may_have_run(tmp_path):
    class Refused(Exception):
        status_code = 429

    for error, charged in ((Refused(), False), (TimeoutError(), True)):
        budget = Budget(tmp_path / f"{type(error).__name__}.jsonl", 10)
        interface = BudgetedInterface(PaidModel(failure=error), budget, MODEL)
        with pytest.raises(type(error)):
            interface.generate_response(prompt="Question", max_new_tokens=8192)
        assert (budget.state().spent_usd > 0) is charged
        assert not budget.state().open


def test_a_batch_is_split_so_its_highest_cost_fits(tmp_path):
    limit = 26.5 * HIGHEST_BATCH_COST
    budget = Budget(tmp_path / "budget.jsonl", limit)
    sender = PaidBatches()
    result = batch(tmp_path, budget, sender)[0]
    assert len(sender.sizes) == 2 and sum(sender.sizes) == QUESTIONS
    assert sender.sizes[0] * HIGHEST_BATCH_COST <= limit
    assert len(result["raw"]) == QUESTIONS
    assert budget.state().spent_usd == pytest.approx(QUESTIONS * 0.0017)
    assert not budget.state().open


def test_a_batch_run_stops_when_too_little_is_left(tmp_path):
    budget = Budget(tmp_path / "budget.jsonl", 5 * HIGHEST_BATCH_COST)
    sender = PaidBatches()
    with pytest.raises(SpendingLimitReached):
        batch(tmp_path, budget, sender)
    assert sender.sizes == []
    result = batch(
        tmp_path, Budget(tmp_path / "larger.jsonl", 10), sender, resume=True
    )[0]
    assert len(result["raw"]) == QUESTIONS


def test_a_batch_interrupted_before_settling_is_settled_on_resume(tmp_path, monkeypatch):
    budget = Budget(tmp_path / "budget.jsonl", 10)
    sender = PaidBatches()
    with monkeypatch.context() as patch:
        patch.setattr(
            batch_engine.BatchRun, "_settle",
            lambda *_: (_ for _ in ()).throw(KeyboardInterrupt),
        )
        with pytest.raises(KeyboardInterrupt):
            batch(tmp_path, budget, sender)
    assert budget.state().open
    batch(tmp_path, budget, sender, resume=True)
    assert sender.sizes == [QUESTIONS]
    assert budget.state().spent_usd == pytest.approx(QUESTIONS * 0.0017)
    assert not budget.state().open


def test_answers_without_token_counts_are_charged_in_full(tmp_path):
    budget = Budget(tmp_path / "budget.jsonl", 10)
    batch(tmp_path, budget, PaidBatches(tokens=(None, None)))
    reserved = next(
        entry["usd"] for entry in read_jsonl(budget.path)
        if entry["event"] == "reserved"
    )
    assert budget.state().spent_usd == pytest.approx(reserved)


@pytest.mark.parametrize("extra", [
    [], ["--budget", "test"], ["--max-spend-usd", "10"],
    ["--budget", "../test", "--max-spend-usd", "10"],
])
def test_paid_commands_need_a_named_limit(extra, monkeypatch, tmp_path):
    monkeypatch.setattr(spending, "LEDGER_ROOT", tmp_path)
    with pytest.raises(SystemExit):
        run_benchmark.main(["--model", MODEL, *extra])
    assert list(tmp_path.iterdir()) == []


def test_the_report_projects_a_full_run_from_measured_answers(tmp_path):
    budget = Budget(tmp_path / "budget.jsonl", 10)
    batch(tmp_path, budget, PaidBatches())
    report = report_spending.build_report(budget.path)
    (row,) = report["models"]
    assert row["questions"] == QUESTIONS
    assert row["mean_output_tokens"] == 300
    # 12,884 questions with 300 output tokens at $5 per million, plus prompts.
    assert 19.3 < row["full_batch_run_usd"] < 23
    assert json.dumps(report)
    assert not canonical_run_paths(
        MODEL, "dictator", "other", release_root=tmp_path
    ).raw.exists()
