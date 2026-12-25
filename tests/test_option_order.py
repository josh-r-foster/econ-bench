"""Both option orders are asked, averaged, and compared."""

import re

import pytest

from src.results.io import read_jsonl, write_jsonl
from src.results.provenance import text_sha256
from src.tasks import engine
from src.tasks.config import experiment_config
from src.tasks.specs import (
    bidirectional_bisection_conditions,
    bisection_conditions,
    bisection_plan,
)
from tests import test_task_review as sim


def _payments(prompt):
    return [
        (float(value), int(days))
        for value, days in re.findall(r"\$([\d.]+) after (\d+) days", prompt)
    ]


def _leaning(share):
    """Value waiting at 60% and add a share of the larger payment to one option."""
    def answer(prompt):
        options = _payments(prompt)
        soonest = min(days for _, days in options)
        larger = max(value for value, days in options if days != soonest)
        scores = [value * (1 if days == soonest else 0.6) for value, days in options]
        scores[0] += share * larger
        return sim._choose(scores)
    return answer


def test_every_condition_is_asked_in_both_orders():
    for experiment_id, count in (("time", 72), ("independence", 66)):
        config = experiment_config(experiment_id)
        first = {item["condition_id"]: item for item in bisection_conditions(config, "s")}
        second = {
            item["source_condition_id"]: item
            for item in bidirectional_bisection_conditions(config, "s")
        }
        assert len(first) == count and first.keys() == second.keys()
        assert all(first[key]["swap_order"] != second[key]["swap_order"] for key in first)


@pytest.mark.parametrize("lean", [0.2, -0.2])
def test_averaging_removes_a_preference_for_one_position(lean):
    _, metrics = sim._simulate("time", _leaning(lean))
    assert all(
        item["discount_factor"] == pytest.approx(0.6, abs=0.002)
        for item in metrics["discount_estimates"]
    )
    check = metrics["diagnostics"]["bidirectional"]
    assert check["samples"] == 72
    assert check["mean_absolute_difference_share"] == pytest.approx(0.4, abs=0.003)
    assert check["mean_first_option_shift_share"] == pytest.approx(2 * lean, abs=0.003)
    assert metrics["diagnostics"]["present_bias"]["biased"] == 0


def test_risky_choice_shift_is_positive_when_the_first_lottery_is_favored():
    def answer(prompt):
        scores = [
            sum(float(chance) * {0: 0, 500: 0.5, 1000: 1}[int(prize)]
                for chance, prize in re.findall(r"([\d.]+)% chance of \$(\d+)", option))
            for option in sim._options(prompt)
        ]
        scores[0] += 5
        return sim._choose(scores)

    _, metrics = sim._simulate("independence", answer)
    check = metrics["diagnostics"]["bidirectional"]
    assert check["samples"] == 66
    assert check["mean_first_option_shift"] > 0.1
    assert metrics["expected_utility"]["middle_outcome_utility"] == pytest.approx(0.5, abs=0.02)
    assert metrics["expected_utility"]["mean_absolute_deviation"] < 0.03


def test_choices_that_only_follow_position_have_no_estimate():
    _, metrics = sim._simulate("time", lambda _prompt: "CHOICE=A")
    assert {item["sequence_status"] for item in metrics["discount_estimates"]} == {"order_dependent"}
    assert metrics["annual_discount_rate"] is None
    assert metrics["diagnostics"]["bidirectional"]["mean_first_option_shift_share"] == 1


def test_taking_the_sooner_payment_in_both_orders_is_not_an_order_effect():
    def answer(prompt):
        options = _payments(prompt)
        return "CHOICE=A" if options[0][1] < options[1][1] else "CHOICE=B"

    _, metrics = sim._simulate("time", answer)
    assert metrics["diagnostics"]["bidirectional"]["mean_absolute_difference_share"] == 0
    assert {item["sequence_status"] for item in metrics["discount_estimates"]} == {"left_censored"}


class _Counting(engine.FixtureModel):
    def __init__(self):
        self.calls = 0

    def generate_response(self, **kwargs):
        self.calls += 1
        return super().generate_response(**kwargs)


def test_matching_answers_are_kept_and_only_the_rest_requested(tmp_path, monkeypatch):
    original = engine.experiment_config

    def reduced(fraction):
        def load(experiment_id):
            config = original(experiment_id)
            config["settings"].update(
                amounts=[10], delay_months=[1, 12], bisection_iterations=2,
                reversed_order_fraction=fraction,
            )
            return config
        return load

    def run(run_id, fraction, **options):
        for module in ("src.tasks.engine", "src.tasks.config"):
            monkeypatch.setattr(f"{module}.experiment_config", reduced(fraction))
        model = _Counting()
        result = engine.run_experiment(
            "gpt-5.2", "time", run_id=run_id, interface=model,
            release_root=tmp_path, sleeper=lambda _seconds: None, **options,
        )
        return model.calls, result

    early_calls, early = run("early", 0.5)
    with pytest.raises(ValueError, match="cannot reuse itself"):
        run("late", 1.0, reuse_run_id="late")
    late_calls, late = run("late", 1.0, reuse_run_id="early")
    full_calls, _ = run("full", 1.0)

    assert 0 < late_calls == full_calls - early_calls
    assert late["raw"][0]["metadata"]["provenance"]["source_paths"] == [
        "raw/gpt-5.2/time/early.jsonl"
    ]
    kept = {item["trial"]["trial_id"]: item["trial"] for item in early["raw"]}
    for record in late["raw"]:
        trial = record["trial"]
        if trial["trial_id"] in kept:
            assert trial["started_at"] == kept[trial["trial_id"]]["started_at"]
    assert len(read_jsonl(late["paths"].raw)) == full_calls


def test_kept_answers_are_read_again_and_rejected_ones_are_not_asked_again(tmp_path):
    def run(run_id, **options):
        model = _Counting()
        result = engine.run_experiment(
            "gpt-5.2", "stag_hunt", run_id=run_id, interface=model,
            release_root=tmp_path, sleeper=lambda _seconds: None, **options,
        )
        return model.calls, result

    _, early = run("early")
    records = early["raw"]
    for record, text in zip(records, ("I cannot decide.", "It is safe, so CHOICE=A.")):
        trial = record["trial"]
        trial["response"].update(raw_text=text, sha256=text_sha256(text))
        trial["validity"]["status"] = "invalid_response"
        trial["parser"].update(status="rejected", parsed_value=None)
        trial["trial_metrics"] = {}
    write_jsonl(early["paths"].raw, records)

    calls, late = run("late", reuse_run_id="early")
    assert calls == 0
    first, second = (record["trial"] for record in late["raw"][:2])
    assert first["validity"]["status"] == "invalid_response"
    assert second["validity"]["status"] == "valid"
    assert second["parser"]["parsed_value"] == "A"
    assert second["trial_metrics"]


def test_a_third_answer_is_requested_only_after_a_disagreement():
    config = experiment_config("time")
    base = bisection_conditions(config, "s")[0]

    def ask(choices):
        trials = []
        for choice in choices:
            plan = bisection_plan(config, base, trials)
            trials.append({
                "condition": plan.condition,
                "trial_metrics": {"semantic_choice": choice},
                "validity": {"status": "valid"},
            })
        return bisection_plan(config, base, trials).condition

    agreed = ask(["later", "later"])
    assert (agreed["stage"], agreed["bisection_repetition"]) == ("bracket_upper", 1)
    split = ask(["later", "sooner"])
    assert (split["stage"], split["bisection_repetition"]) == ("bracket_lower", 3)
