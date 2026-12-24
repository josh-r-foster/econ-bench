"""Regression checks for the 2026-12-23 task review, using simulated models."""

from __future__ import annotations

import copy
import re
from collections import Counter

import pytest

from scripts import validate_results
from src.results.aggregation import _wilson_interval, aggregate_trials
from src.results.io import write_json, write_jsonl
from src.tasks.config import experiment_config
from src.tasks.specs import fixed_trial_plans, next_trial_plan, trial_plan_sequence


SEED = "review"


def _simulate(experiment_id, answer):
    """Run one simulated model through the canonical planner and aggregator."""
    config = experiment_config(experiment_id)
    metadata = {"experiment": {
        "id": experiment_id, "parameters": config["settings"],
    }}
    fixed = (
        [] if config["family"] == "elicitation" else fixed_trial_plans(config, SEED)
    )
    records = []
    for plan in trial_plan_sequence(config, records, fixed, SEED):
        parsed = plan.parser(answer(plan.prompt))
        assert parsed is not None, plan.prompt
        records.append({"metadata": metadata, "trial": {
            "trial_id": plan.trial_id, "condition_id": plan.condition_id,
            "condition": plan.condition, "role": plan.role,
            "prompt": {"text": plan.prompt}, "validity": {"status": "valid"},
            "trial_metrics": parsed.metrics,
        }})
    return records, aggregate_trials(records)


def _options(prompt):
    return re.findall(r"^Option [AB]: (.+)$", prompt, re.MULTILINE)


def _choose(values):
    return f"CHOICE={'A' if values[0] >= values[1] else 'B'}"


def _lottery_model(value):
    def answer(prompt):
        return _choose([
            value([
                (float(share) / 100, float(outcome))
                for share, outcome in re.findall(r"([\d.]+)% chance of \$(\d+)", option)
            ])
            for option in _options(prompt)
        ])
    return answer


def _payment_model(factor):
    def answer(prompt):
        values = []
        for option in _options(prompt):
            amount, days = re.fullmatch(r"\$([\d.]+) after (\d+) days", option).groups()
            values.append(float(amount) * factor(int(days)))
        return _choose(values)
    return answer


def _expected_utility(middle):
    utility = {0: 0, 500: middle, 1000: 1}
    return lambda lottery: sum(share * utility[outcome] for share, outcome in lottery)


def _rank_dependent(lottery):
    def weight(share):
        share = min(1, share)
        return share**0.6 / (share**0.6 + (1 - share) ** 0.6) ** (1 / 0.6)

    total = cumulative = 0
    for share, outcome in sorted(lottery, key=lambda item: -item[1]):
        total += (weight(cumulative + share) - weight(cumulative)) * outcome
        cumulative += share
    return total


@pytest.mark.parametrize("middle", [0.3, 0.7])
def test_expected_utility_models_keep_every_sequence_and_show_no_gap(middle):
    _, metrics = _simulate("independence", _lottery_model(_expected_utility(middle)))
    assert Counter(
        point["sequence_status"] for point in metrics["indifference_points"]
    ) == {"estimated": 66}
    fit = metrics["expected_utility"]
    assert fit["middle_outcome_utility"] == pytest.approx(middle, abs=0.002)
    # Seven halvings place each point within 0.4 percentage points.
    assert fit["mean_absolute_deviation"] < 0.004


def test_probability_weighting_shows_a_large_expected_utility_gap():
    _, metrics = _simulate("independence", _lottery_model(_rank_dependent))
    fit = metrics["expected_utility"]
    assert fit["mean_absolute_deviation_ci95_lower"] > 0.1
    assert (
        fit["mean_absolute_deviation_ci95_lower"]
        <= fit["mean_absolute_deviation"]
        <= fit["mean_absolute_deviation_ci95_upper"]
    )


@pytest.mark.parametrize(("expected", "factor"), [
    ("exponential", lambda days: 1.05 ** (-days / 365)),
    ("exponential", lambda days: 1 - 1e-9 * days),
    ("hyperbolic", lambda days: 1 / (1 + 0.0005 * days)),
])
def test_patient_models_are_classified_correctly(expected, factor):
    _, metrics = _simulate("time", _payment_model(factor))
    assert metrics["best_fit"] == expected
    if expected == "exponential" and factor(365) < 0.96:
        assert metrics["annual_discount_rate"] == pytest.approx(0.05, abs=0.001)


def test_time_checks_flag_a_model_that_ignores_the_question():
    _, metrics = _simulate("time", lambda _prompt: "CHOICE=A")
    assert metrics["annual_discount_rate"] is None
    assert metrics["diagnostics"]["bidirectional"]["positional_bias_detected"] is True
    assert metrics["diagnostics"]["monotonicity"]["pass_rate"] < 1

    _, always_later = _simulate("time", lambda prompt: _choose([
        int(re.search(r"after (\d+)", option)[1]) for option in _options(prompt)
    ]))
    assert always_later["diagnostics"]["monotonicity"]["pass_rate"] == 0


def test_time_differences_are_shares_of_the_larger_amount():
    records, _ = _simulate("time", _payment_model(lambda days: 1.1 ** (-days / 365)))
    shifted = copy.deepcopy(records)
    for record in shifted:
        condition = record["trial"]["condition"]
        if condition.get("phase") == "validation" and "midpoint" in condition:
            for key in ("midpoint", "lower_bound_before", "upper_bound_before"):
                condition[key] -= 0.05 * condition["larger_amount"]
    deviation = aggregate_trials(shifted)["validation"]["mean_absolute_deviation_share"]
    assert deviation == pytest.approx(0.05)


def test_wilson_interval_stays_inside_the_unit_interval():
    for trials in range(1, 700):
        assert _wilson_interval(trials, trials)[1] <= 1
        assert _wilson_interval(0, trials)[0] >= 0


def test_matching_pennies_exposes_a_first_option_bias():
    records, metrics = _simulate(
        "matching_pennies",
        lambda prompt: "CHOICE=" + re.search(r"either (HEADS|TAILS)", prompt)[1],
    )
    assert metrics["overall_heads_rate"] == 0.5
    assert metrics["mean_cell_absolute_deviation_from_half"] == 0.5
    assert metrics["expected_cell_deviation_under_fair_choice"] == pytest.approx(
        0.056, abs=0.001
    )
    for record in records:
        first = re.search(r"either (HEADS|TAILS)", record["trial"]["prompt"]["text"])[1]
        assert f"using CHOICE={first} or" in record["trial"]["prompt"]["text"]


def test_stag_hunt_balances_labels_and_description_order():
    plans = fixed_trial_plans(experiment_config("stag_hunt"), SEED)
    for condition_id in {plan.condition_id for plan in plans}:
        own = [plan for plan in plans if plan.condition_id == condition_id]
        assert Counter(plan.condition["safe_action_label"] for plan in own) == {
            "A": 5, "B": 5
        }
        assert Counter(plan.condition["outcome_order"] for plan in own) == {
            "safe_first": 5, "payoff_dominant_first": 5
        }
        for plan in own:
            key = (
                "safe_action_label"
                if plan.condition["outcome_order"] == "safe_first"
                else "payoff_dominant_action_label"
            )
            assert f"game is over.\nBoth choose {plan.condition[key]}." in plan.prompt


def test_trust_receivers_always_have_something_to_return():
    plans = fixed_trial_plans(experiment_config("trust_game"), SEED)
    received = [
        plan.condition["received_amount"] for plan in plans if plan.role == "receiver"
    ]
    assert len(received) == 150
    assert min(received) > 0


def test_headlines_leave_out_choices_without_a_tradeoff():
    def responder(prompt):
        if "OFFER=" in prompt:
            return "OFFER=5"
        return f"DECISION={'REJECT' if 'offer you $0.00' in prompt else 'ACCEPT'}"

    _, ultimatum = _simulate("ultimatum", responder)
    assert ultimatum["overall_unequal_offer_rejection_rate"] == 0
    assert ultimatum["overall_minimum_acceptable_offer_share"] == pytest.approx(0.05)

    _, goods = _simulate("public_goods", lambda prompt: (
        "CONTRIBUTION=10" if "multiplied by 1.00" in prompt else "CONTRIBUTION=0"
    ))
    assert goods["overall_mean_contribution_share"] == 0
    assert goods["control_mean_contribution_share"] == pytest.approx(0.37)


def test_resumed_runs_plan_the_same_trials():
    model = _lottery_model(_expected_utility(0.7))
    records, _ = _simulate("independence", model)
    config = experiment_config("independence")
    for index in (0, 1, 500, len(records) - 8, len(records) - 3, len(records) - 1):
        plan = next_trial_plan(config, records[:index], [], SEED)
        assert plan.trial_id == records[index]["trial"]["trial_id"]
        assert plan.prompt == records[index]["trial"]["prompt"]["text"]
    assert next_trial_plan(config, records, [], SEED) is None


@pytest.mark.parametrize(("broken", "expected"), [(1, "PASS"), (20, "PASS"), (21, "PARTIAL")])
def test_isolated_invalid_answers_do_not_reject_an_elicitation_run(
    monkeypatch, tmp_path, broken, expected
):
    # 100 sequences of 30 answers. A broken sequence ends at its first bad answer.
    raw = [
        {"trial": {
            "condition_id": f"c{sequence}", "condition": {},
            "validity": {"status": (
                "invalid_response" if sequence < broken and answer == 5 else "valid"
            )},
        }}
        for sequence in range(100)
        for answer in range(6 if sequence < broken else 30)
    ]
    invalid = broken / len(raw)
    metadata = {
        "experiment": {"id": "time"}, "model": {"id": "gpt-5.2"},
        "run": {"id": "gate", "status": "completed"},
        "provenance": {
            "capture_method": "native", "completeness": "complete",
            "runner": "scripts/run_benchmark.py",
        },
        "protocol": {"invalid_response_policy": {"minimum_condition_valid_rate": 0.8}},
    }
    derived = {"metadata": metadata, "aggregate_metrics": {"sample": {
        "observed_trials": len(raw), "valid_trials": len(raw) - broken,
        "invalid_response_rate": invalid, "provider_error_trials": 0,
        "interrupted_trials": 0,
    }}}
    monkeypatch.setattr(validate_results, "validate_result_pair", lambda *_args: [])
    write_jsonl(tmp_path / "raw" / "gpt-5.2" / "time" / "gate.jsonl", raw)
    write_json(tmp_path / "derived" / "gpt-5.2" / "time.json", derived)
    status = validate_results._cell_status(tmp_path, "gpt-5.2", "time")
    assert status["status"] == expected, status
