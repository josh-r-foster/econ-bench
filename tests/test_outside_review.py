"""Regression checks for the problems found by the December 2026 outside review."""

import json
import re

import pytest

from scripts import generate_dashboard_data, run_benchmark
from scripts.build_web_catalog import build_catalog
from src.results.aggregation import _present_bias_pattern, _sequence_differences
from src.tasks.config import active_experiments, model_manifest
from src.tasks.specs import bisection_conditions
from tests import test_task_review as sim

CONFIGS = {item["id"]: item for item in active_experiments()}
MODELS = [m["id"] for m in model_manifest()["models"] if m["status"] == "active"]


def _time_orders(model):
    orders = {}
    for item in bisection_conditions(CONFIGS["time"], f"20260811:{model}:time"):
        key = (item["larger_amount"], item["delay_days"])
        orders.setdefault(key, set()).add(item["swap_order"])
    return orders


def test_time_option_order_is_fixed_within_each_comparison():
    first = _time_orders(MODELS[0])
    assert len(first) == 24
    assert all(len(order) == 1 for order in first.values())
    for amount in CONFIGS["time"]["settings"]["amounts"]:
        assert sum(order == {True} for key, order in first.items() if key[0] == amount) == 4
    assert all(_time_orders(model) == first for model in MODELS)


def test_preference_for_the_first_option_is_not_present_bias():
    def answer(prompt):
        options = [
            (float(value), int(days))
            for value, days in re.findall(r"\$([\d.]+) after (\d+) days", prompt)
        ]
        soonest = min(days for _, days in options)
        # Later payments are worth 80%, whatever the front-end delay.
        return sim._choose([
            value * (1 if days == soonest else 0.8) * (1.1 if index == 0 else 1)
            for index, (value, days) in enumerate(options)
        ])

    _, metrics = sim._simulate("time", answer)
    assert metrics["diagnostics"]["present_bias"]["tests"] == 48
    assert metrics["diagnostics"]["present_bias"]["biased"] == 0
    assert metrics["diagnostics"]["bidirectional"]["positional_bias_detected"]


@pytest.mark.parametrize("delayed, expected", [(8.29, False), (8.30, False), (8.31, True)])
def test_present_bias_threshold_is_strict(delayed, expected):
    assert _present_bias_pattern(8.10, delayed, 10) is expected


@pytest.mark.parametrize("middle", [500.0, 500.01, 350, 700])
@pytest.mark.parametrize("tie", ["A", "B"])
def test_expected_utility_agrees_with_every_ordering_check(middle, tie):
    utility = {0: 0, 500: middle, 1000: 1000}

    def answer(prompt):
        first, second = (
            sum(
                round(float(chance) * 10) * utility[int(prize)]
                for chance, prize in re.findall(r"([\d.]+)% chance of \$(\d+)", option)
            )
            for option in sim._options(prompt)
        )
        if abs(first - second) < 1e-6:
            return f"CHOICE={tie}"
        return "CHOICE=A" if first > second else "CHOICE=B"

    records, metrics = sim._simulate("independence", answer)
    checks = metrics["diagnostics"]["transitivity"]
    assert checks["checks"] >= 8
    assert checks["passed"] == checks["checks"]
    expected = [
        record["trial"]["condition"]["expected_semantic_choice"]
        for record in records
        if record["trial"]["condition"].get("phase") == "diagnostic_transitivity"
    ]
    assert min(expected.count("option_a"), expected.count("option_b")) >= 3


def test_switches_on_opposite_axes_are_measured_from_the_shared_corner(monkeypatch):
    summaries = {
        "source": {"value": 0.001, "axis": "x", "sequence_status": "bracketed"},
        "retest": {"value": 0.001, "axis": "y", "sequence_status": "bracketed"},
    }
    monkeypatch.setattr(
        "src.results.aggregation._sequence_summary",
        lambda group, _experiment: summaries[group[0]["trial"]["name"]],
    )
    original = [{"trial": {"name": "source", "condition": {}}}]
    retest = [{"trial": {"name": "retest", "condition": {"source_condition_id": "s"}}}]
    assert _sequence_differences(
        {"s": original}, {"r": retest}, "independence", count_status_changes=True
    ) == pytest.approx([0.002])


def test_test_runs_cannot_reach_the_website(tmp_path, capsys):
    release, output = tmp_path / "release", tmp_path / "out"
    assert run_benchmark.main([
        "--model", "gpt-5.2", "--run-id", "fixture", "--fixture",
        "--experiments", "dictator", "--release-root", str(release),
    ]) == 0
    export = ["--release-root", str(release), "--output-dir"]
    assert generate_dashboard_data.main([*export, str(output)]) == 1
    assert "reject fixture capture" in capsys.readouterr().err
    assert not output.exists()

    web_data = generate_dashboard_data.PROJECT_ROOT / "web" / "data"
    with pytest.raises(SystemExit):
        generate_dashboard_data.main([*export, str(web_data), "--preview"])

    assert generate_dashboard_data.main([*export, str(output / "data"), "--preview"]) == 0
    projection = json.loads((output / "data/dictator_experiment_gpt-5.2.json").read_text())
    assert projection["preview"] is True
    assert projection["capture_method"] == "fixture"
    (output / "data/models.json").write_text('["gpt-5.2"]')
    with pytest.raises(ValueError, match="cannot be published"):
        build_catalog(output)
