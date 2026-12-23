"""A provider outage pauses a run, and resume completes it unchanged."""

import copy

import pytest

from scripts import run_benchmark
from src.results.io import read_jsonl
from src.results.validation import validate_result_pair
from src.tasks import engine
from src.tasks.config import canonical_run_paths, experiment_config


def small_config(experiment_id):
    config = copy.deepcopy(experiment_config(experiment_id))
    if "repetitions_per_condition" in config["settings"]:
        config["settings"]["repetitions_per_condition"] = 1
    if experiment_id == "time":
        config["settings"].update(
            amounts=[100], delay_months=[1, 12], front_end_delay_months=[0]
        )
    return config


class OutageModel(engine.FixtureModel):
    """Answer like the fixture until ``healthy_calls`` have been served."""

    def __init__(self, healthy_calls, error=TimeoutError):
        super().__init__()
        self.remaining = healthy_calls
        self.failures = 0
        self.error = error

    def generate_response(self, *args, **kwargs):
        if self.remaining == 0:
            self.failures += 1
            raise self.error("provider unavailable")
        self.remaining -= 1
        return super().generate_response(*args, **kwargs)


def run(experiment_id, run_id, root, interface, resume=False):
    return engine.run_experiment(
        "gpt-5.2", experiment_id, run_id=run_id, interface=interface,
        resume=resume, release_root=root, sleeper=lambda _seconds: None,
    )


# Five answered calls leave the bisection task partway through its first sequence.
@pytest.mark.parametrize("experiment_id, answered", [("dictator", 2), ("time", 5)])
def test_resume_after_outages_matches_an_unbroken_run(
    monkeypatch, tmp_path, experiment_id, answered
):
    monkeypatch.setattr(engine, "experiment_config", small_config)
    unbroken = run(experiment_id, "unbroken", tmp_path, engine.FixtureModel())

    outage = OutageModel(answered)
    with pytest.raises(engine.ProviderOutageError):
        run(experiment_id, "outage", tmp_path, outage)
    assert outage.failures == 3
    paths = canonical_run_paths("gpt-5.2", experiment_id, "outage", release_root=tmp_path)
    paused = read_jsonl(paths.raw)
    assert [record["trial"]["validity"]["status"] for record in paused] == (
        ["valid"] * answered + ["provider_error"]
    )

    with pytest.raises(engine.ProviderOutageError):
        run(experiment_id, "outage", tmp_path, OutageModel(0), resume=True)
    assert len(read_jsonl(paths.raw)) == answered + 1

    resumed = run(experiment_id, "outage", tmp_path, engine.FixtureModel(), resume=True)
    assert resumed["derived"]["metadata"]["run"]["attempt"] == 3
    assert resumed["derived"]["metadata"]["run"]["status"] == "completed"
    assert [r["trial"] for r in resumed["raw"][:answered]] == [r["trial"] for r in paused[:answered]]

    def observed(result):
        return [
            (r["trial"]["trial_id"], r["trial"]["sequence_index"],
             r["trial"]["response"]["raw_text"])
            for r in result["raw"]
        ]

    assert observed(resumed) == observed(unbroken)
    assert (
        resumed["derived"]["aggregate_metrics"]
        == unbroken["derived"]["aggregate_metrics"]
    )
    assert validate_result_pair(resumed["raw"], resumed["derived"]) == []


def test_nonretryable_failure_pauses_after_one_attempt(monkeypatch, tmp_path):
    monkeypatch.setattr(engine, "experiment_config", small_config)
    model = OutageModel(healthy_calls=1, error=ValueError)
    with pytest.raises(engine.ProviderOutageError):
        run("dictator", "rejected", tmp_path, model)
    assert model.failures == 1


def test_command_stops_the_batch_and_explains_resume(monkeypatch, tmp_path, capsys):
    monkeypatch.setattr(engine, "experiment_config", small_config)
    monkeypatch.setattr(engine, "FixtureModel", lambda: OutageModel(0, ValueError))
    status = run_benchmark.main([
        "--model", "gpt-5.2", "--run-id", "batch", "--fixture",
        "--experiments", "dictator", "ultimatum", "--release-root", str(tmp_path),
    ])
    assert status == 1
    assert "--run-id batch --resume" in capsys.readouterr().err
    later = canonical_run_paths("gpt-5.2", "ultimatum", "batch", release_root=tmp_path)
    assert not later.raw.exists()
