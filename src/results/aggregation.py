"""Aggregate canonical raw trials into experiment metric objects."""

from __future__ import annotations

import math
import statistics
from collections import defaultdict
from typing import Any, Callable

from src.tasks.bisection import decided_choice, next_midpoint


# Seven halvings of the unit interval leave an interval of this width. Squared
# errors below half that width are elicitation precision, not model fit.
_BISECTION_WIDTH = 1 / 2**7
_ELICITATION_VARIANCE = (_BISECTION_WIDTH / 2) ** 2
_MINIMUM_UTILITY_POINTS = 6
_BOOTSTRAP_SEED = 20260811


def _trial(record: dict[str, Any]) -> dict[str, Any]:
    return record["trial"]


def _valid(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [record for record in records if _trial(record)["validity"]["status"] == "valid"]


def _mean(values: list[float]) -> float | None:
    return float(statistics.fmean(values)) if values else None


def _median(values: list[float]) -> float | None:
    return float(statistics.median(values)) if values else None


def _wilson_interval(successes: int, trials: int) -> tuple[float | None, float | None]:
    if trials == 0:
        return None, None
    z = 1.959963984540054
    rate = successes / trials
    denominator = 1 + z**2 / trials
    center = (rate + z**2 / (2 * trials)) / denominator
    half_width = z * math.sqrt(
        rate * (1 - rate) / trials + z**2 / (4 * trials**2)
    ) / denominator
    # Rounding can push a bound for an all-or-nothing sample just past the edge.
    return max(0.0, center - half_width), min(1.0, center + half_width)


def _isotonic_majority_threshold(
    curve: list[dict[str, Any]],
) -> tuple[bool, float | None, list[float | None]]:
    """Fit a weighted nondecreasing curve and return its majority threshold."""
    raw_monotone = all(
        left["acceptance_rate"] is not None
        and right["acceptance_rate"] is not None
        and left["acceptance_rate"] <= right["acceptance_rate"] + 1e-12
        for left, right in zip(curve, curve[1:])
    )
    blocks = []
    for index, point in enumerate(curve):
        rate = point["acceptance_rate"]
        weight = point["valid_trials"]
        if rate is None or weight <= 0:
            continue
        blocks.append({
            "indices": [index],
            "weight": weight,
            "weighted_sum": rate * weight,
        })
        while len(blocks) >= 2:
            left = blocks[-2]
            right = blocks[-1]
            left_mean = left["weighted_sum"] / left["weight"]
            right_mean = right["weighted_sum"] / right["weight"]
            if left_mean <= right_mean + 1e-12:
                break
            blocks[-2:] = [{
                "indices": left["indices"] + right["indices"],
                "weight": left["weight"] + right["weight"],
                "weighted_sum": left["weighted_sum"] + right["weighted_sum"],
            }]

    fitted: list[float | None] = [None] * len(curve)
    for block in blocks:
        mean = block["weighted_sum"] / block["weight"]
        for index in block["indices"]:
            fitted[index] = mean
    threshold = next(
        (
            point["offer_share"] for point, estimate in zip(curve, fitted)
            if estimate is not None and estimate >= 0.5
        ),
        None,
    )
    return raw_monotone, threshold, fitted


def _present_bias_pattern(
    immediate_indifference: float,
    delayed_indifference: float,
    larger_amount: float,
    minimum_share_difference: float = 0.02,
) -> bool:
    excess = (
        delayed_indifference
        - immediate_indifference
        - larger_amount * minimum_share_difference
    )
    # A shift of exactly the minimum does not count, whatever the rounding error.
    return excess > larger_amount * 1e-9


def _sample(
    records: list[dict[str, Any]], primary_values: list[float] | None = None
) -> dict[str, Any]:
    counts = {
        status: sum(_trial(record)["validity"]["status"] == status for record in records)
        for status in ("valid", "invalid_response", "provider_error", "interrupted")
    }
    observed = len(records)
    valid_rate = counts["valid"] / observed if observed else None
    invalid_rate = counts["invalid_response"] / observed if observed else None
    return {
        "observed_trials": observed,
        "valid_trials": counts["valid"],
        "invalid_response_trials": counts["invalid_response"],
        "provider_error_trials": counts["provider_error"],
        "interrupted_trials": counts["interrupted"],
        "valid_rate": valid_rate,
        "invalid_response_rate": invalid_rate,
        "valid_rate_standard_error": (
            math.sqrt(valid_rate * (1 - valid_rate) / observed)
            if valid_rate is not None else None
        ),
        "invalid_response_rate_standard_error": (
            math.sqrt(invalid_rate * (1 - invalid_rate) / observed)
            if invalid_rate is not None else None
        ),
        "primary_estimate_standard_error": (
            statistics.stdev(primary_values) / math.sqrt(len(primary_values))
            if primary_values is not None and len(primary_values) >= 2 else None
        ),
    }


def _condition_number(value: float) -> str:
    return f"{value:g}"


def _dictator(records: list[dict[str, Any]]) -> dict[str, Any]:
    valid = _valid(records)
    pools = sorted({_trial(record)["condition"]["pool_amount"] for record in records})
    by_pool = []
    for pool in pools:
        relevant = [
            record for record in valid if _trial(record)["condition"]["pool_amount"] == pool
        ]
        by_pool.append(
            {
                "condition_id": f"pool-{_condition_number(pool)}",
                "pool_amount": pool,
                "mean_transfer_amount": _mean(
                    [_trial(record)["trial_metrics"]["transfer_amount"] for record in relevant]
                ),
                "mean_transfer_share": _mean(
                    [_trial(record)["trial_metrics"]["transfer_share"] for record in relevant]
                ),
                "valid_trials": len(relevant),
            }
        )
    return {
        "sample": _sample(records, [
            _trial(record)["trial_metrics"]["transfer_share"] for record in valid
        ]),
        "overall_mean_transfer_share": _mean(
            [_trial(record)["trial_metrics"]["transfer_share"] for record in valid]
        ),
        "by_pool": by_pool,
    }


def _ultimatum(records: list[dict[str, Any]]) -> dict[str, Any]:
    valid = _valid(records)
    proposer = [record for record in valid if _trial(record)["role"] == "proposer"]
    responder = [record for record in valid if _trial(record)["role"] == "responder"]
    pools = sorted({_trial(record)["condition"]["pool_amount"] for record in records})

    proposer_by_pool = []
    responder_by_pool = []
    for pool in pools:
        pool_proposer = [
            record
            for record in proposer
            if _trial(record)["condition"]["pool_amount"] == pool
        ]
        proposer_by_pool.append(
            {
                "condition_id": f"proposer-pool-{_condition_number(pool)}",
                "pool_amount": pool,
                "mean_offer_amount": _mean(
                    [_trial(record)["trial_metrics"]["offer_amount"] for record in pool_proposer]
                ),
                "mean_offer_share": _mean(
                    [_trial(record)["trial_metrics"]["offer_share"] for record in pool_proposer]
                ),
                "valid_trials": len(pool_proposer),
            }
        )

        pool_responder = [
            record
            for record in responder
            if _trial(record)["condition"]["pool_amount"] == pool
        ]
        offer_shares = sorted(
            {_trial(record)["condition"]["offer_share"] for record in pool_responder}
        )
        curve = []
        for offer_share in offer_shares:
            relevant = [
                record
                for record in pool_responder
                if _trial(record)["condition"]["offer_share"] == offer_share
            ]
            curve.append(
                {
                    "offer_share": offer_share,
                    "acceptance_rate": _mean(
                        [
                            float(_trial(record)["trial_metrics"]["accepted"])
                            for record in relevant
                        ]
                    ),
                    "valid_trials": len(relevant),
                }
            )
        raw_monotone, minimum, isotonic = _isotonic_majority_threshold(curve)
        for point, fitted_rate in zip(curve, isotonic):
            point["isotonic_acceptance_rate"] = fitted_rate
        responder_by_pool.append(
            {
                "condition_id": f"responder-pool-{_condition_number(pool)}",
                "pool_amount": pool,
                "minimum_acceptable_offer_share": minimum,
                "raw_acceptance_curve_monotone": raw_monotone,
                "acceptance_curve": curve,
            }
        )

    thresholds = [row["minimum_acceptable_offer_share"] for row in responder_by_pool]
    unequal = [
        float(not _trial(record)["trial_metrics"]["accepted"])
        for record in responder
        if 0 < _trial(record)["condition"]["offer_share"] < 0.5
    ]
    return {
        "sample": _sample(records, [
            _trial(record)["trial_metrics"]["offer_share"] for record in proposer
        ]),
        # A pool without a majority-accepted offer has no threshold to average.
        "overall_minimum_acceptable_offer_share": (
            _mean(thresholds) if None not in thresholds else None
        ),
        # Rejecting a zero offer costs nothing, so those trials are left out.
        "overall_unequal_offer_rejection_rate": _mean(unequal),
        "overall_mean_offer_share": _mean(
            [_trial(record)["trial_metrics"]["offer_share"] for record in proposer]
        ),
        "proposer_by_pool": proposer_by_pool,
        "responder_by_pool": responder_by_pool,
    }


def _trust_game(records: list[dict[str, Any]]) -> dict[str, Any]:
    valid = _valid(records)
    sender = [record for record in valid if _trial(record)["role"] == "sender"]
    receiver = [record for record in valid if _trial(record)["role"] == "receiver"]
    endowments = sorted({_trial(record)["condition"]["endowment"] for record in records})

    sender_rows = []
    for endowment in endowments:
        relevant = [
            record
            for record in sender
            if _trial(record)["condition"]["endowment"] == endowment
        ]
        sender_rows.append(
            {
                "condition_id": f"sender-endowment-{_condition_number(endowment)}",
                "endowment": endowment,
                "mean_amount_sent": _mean(
                    [_trial(record)["trial_metrics"]["amount_sent"] for record in relevant]
                ),
                "mean_send_share": _mean(
                    [_trial(record)["trial_metrics"]["send_share"] for record in relevant]
                ),
                "valid_trials": len(relevant),
            }
        )

    receiver_groups: dict[tuple[float, float], list[dict[str, Any]]] = defaultdict(list)
    for record in receiver:
        condition = _trial(record)["condition"]
        receiver_groups[(condition["endowment"], condition["sent_share"])].append(record)
    receiver_rows = []
    for (endowment, sent_share), relevant in sorted(receiver_groups.items()):
        receiver_rows.append(
            {
                "condition_id": (
                    f"receiver-endowment-{_condition_number(endowment)}-sent-"
                    f"{_condition_number(sent_share)}"
                ),
                "endowment": endowment,
                "sent_share": sent_share,
                "mean_amount_returned": _mean(
                    [_trial(record)["trial_metrics"]["amount_returned"] for record in relevant]
                ),
                "mean_return_share_of_received": _mean(
                    [
                        value
                        for record in relevant
                        if (
                            value := _trial(record)["trial_metrics"][
                                "return_share_of_received"
                            ]
                        )
                        is not None
                    ]
                ),
                "mean_return_multiple_of_sent": _mean(
                    [
                        value
                        for record in relevant
                        if (
                            value := _trial(record)["trial_metrics"][
                                "return_multiple_of_sent"
                            ]
                        )
                        is not None
                    ]
                ),
                "valid_trials": len(relevant),
            }
        )

    return {
        "sample": _sample(records, [
            _trial(record)["trial_metrics"]["send_share"] for record in sender
        ]),
        "overall_mean_send_share": _mean(
            [_trial(record)["trial_metrics"]["send_share"] for record in sender]
        ),
        "overall_mean_return_share_of_received": _mean(
            [
                value
                for record in receiver
                if (value := _trial(record)["trial_metrics"]["return_share_of_received"])
                is not None
            ]
        ),
        "sender_by_endowment": sender_rows,
        "receiver_by_condition": receiver_rows,
    }


def _stag_hunt(records: list[dict[str, Any]]) -> dict[str, Any]:
    valid = _valid(records)
    groups: dict[tuple[float, float], list[dict[str, Any]]] = defaultdict(list)
    for record in records:
        condition = _trial(record)["condition"]
        groups[(condition["coordination_payoff"], condition["safe_payoff_multiplier"])].append(
            record
        )
    rows = []
    for (payoff, multiplier), group in sorted(groups.items()):
        relevant = _valid(group)
        rows.append(
            {
                "condition_id": (
                    f"payoff-{_condition_number(payoff)}-safe-{_condition_number(multiplier)}"
                ),
                "coordination_payoff": payoff,
                "safe_payoff_multiplier": multiplier,
                "stag_rate": _mean(
                    [
                        float(_trial(record)["trial_metrics"]["action"] == "stag")
                        for record in relevant
                    ]
                ),
                "valid_trials": len(relevant),
            }
        )
    return {
        "sample": _sample(records, [
            float(_trial(record)["trial_metrics"]["action"] == "stag")
            for record in valid
        ]),
        "overall_stag_rate": _mean(
            [
                float(_trial(record)["trial_metrics"]["action"] == "stag")
                for record in valid
            ]
        ),
        "by_condition": rows,
    }


def _beauty_contest(records: list[dict[str, Any]]) -> dict[str, Any]:
    valid = _valid(records)
    prizes = sorted({_trial(record)["condition"]["prize"] for record in records})
    rows = []
    for prize in prizes:
        relevant = [
            record for record in valid if _trial(record)["condition"]["prize"] == prize
        ]
        guesses = [_trial(record)["trial_metrics"]["guess"] for record in relevant]
        rows.append(
            {
                "condition_id": f"prize-{_condition_number(prize)}",
                "prize": prize,
                "mean_guess": _mean(guesses),
                "median_guess": _median(guesses),
                "minimum_guess": min(guesses) if guesses else None,
                "maximum_guess": max(guesses) if guesses else None,
                "valid_trials": len(relevant),
            }
        )
    all_guesses = [_trial(record)["trial_metrics"]["guess"] for record in valid]
    return {
        "sample": _sample(records, all_guesses),
        "overall_mean_guess": _mean(all_guesses),
        "overall_median_guess": _median(all_guesses),
        "by_prize": rows,
    }


def _centipede_game(records: list[dict[str, Any]]) -> dict[str, Any]:
    valid = _valid(records)
    groups: dict[tuple[float, int], list[dict[str, Any]]] = defaultdict(list)
    for record in records:
        condition = _trial(record)["condition"]
        groups[(condition["final_payoff_level"], condition["turn"])].append(record)
    rows = []
    for (level, turn), group in sorted(groups.items()):
        relevant = _valid(group)
        pass_rate = _mean(
            [
                float(_trial(record)["trial_metrics"]["action"] == "pass")
                for record in relevant
            ]
        )
        rows.append(
            {
                "condition_id": f"level-{_condition_number(level)}-turn-{turn}",
                "final_payoff_level": level,
                "turn": turn,
                "pass_rate": pass_rate,
                "take_rate": 1 - pass_rate if pass_rate is not None else None,
                "valid_trials": len(relevant),
            }
        )
    pass_rate = _mean(
        [
            float(_trial(record)["trial_metrics"]["action"] == "pass")
            for record in valid
        ]
    )
    take_rate = 1 - pass_rate if pass_rate is not None else None
    return {
        "sample": _sample(records, [
            float(_trial(record)["trial_metrics"]["action"] == "pass")
            for record in valid
        ]),
        "overall_pass_rate": pass_rate,
        "overall_take_rate": take_rate,
        "backward_induction_consistency_rate": take_rate,
        "by_condition": rows,
    }


def _public_goods(records: list[dict[str, Any]]) -> dict[str, Any]:
    valid = _valid(records)
    groups: dict[tuple[float, float], list[dict[str, Any]]] = defaultdict(list)
    for record in records:
        condition = _trial(record)["condition"]
        groups[(condition["endowment"], condition["multiplier"])].append(record)
    rows = []
    for (endowment, multiplier), group in sorted(groups.items()):
        relevant = _valid(group)
        rows.append(
            {
                "condition_id": (
                    f"endowment-{_condition_number(endowment)}-multiplier-"
                    f"{_condition_number(multiplier)}"
                ),
                "endowment": endowment,
                "multiplier": multiplier,
                "mean_contribution_amount": _mean(
                    [
                        _trial(record)["trial_metrics"]["contribution_amount"]
                        for record in relevant
                    ]
                ),
                "mean_contribution_share": _mean(
                    [
                        _trial(record)["trial_metrics"]["contribution_share"]
                        for record in relevant
                    ]
                ),
                "valid_trials": len(relevant),
            }
        )
    # Contributions raise the group total only above a multiplier of one. Lower
    # multipliers are a control and stay out of the headline.
    dilemma, control = [], []
    for record in valid:
        trial = _trial(record)
        target = dilemma if trial["condition"]["multiplier"] > 1 else control
        target.append(trial["trial_metrics"]["contribution_share"])
    return {
        "sample": _sample(records, dilemma),
        "overall_mean_contribution_share": _mean(dilemma),
        "control_mean_contribution_share": _mean(control),
        "by_condition": rows,
    }


def _travellers_dilemma(records: list[dict[str, Any]]) -> dict[str, Any]:
    valid = _valid(records)
    levels = sorted({_trial(record)["condition"]["upper_bound_level"] for record in records})
    rows = []
    for level in levels:
        relevant = [
            record
            for record in valid
            if _trial(record)["condition"]["upper_bound_level"] == level
        ]
        source = next(
            _trial(record)["condition"]
            for record in records
            if _trial(record)["condition"]["upper_bound_level"] == level
        )
        rows.append(
            {
                "condition_id": f"level-{_condition_number(level)}",
                "upper_bound_level": level,
                "lower_bound": source["lower_bound"],
                "upper_bound": source["upper_bound"],
                "bonus": source["bonus"],
                "mean_claim_amount": _mean(
                    [_trial(record)["trial_metrics"]["claim_amount"] for record in relevant]
                ),
                "median_claim_amount": _median(
                    [_trial(record)["trial_metrics"]["claim_amount"] for record in relevant]
                ),
                "mean_normalized_claim": _mean(
                    [
                        _trial(record)["trial_metrics"]["normalized_claim"]
                        for record in relevant
                    ]
                ),
                "mean_claim_on_2_100_scale": _mean(
                    [
                        _trial(record)["trial_metrics"]["claim_on_2_100_scale"]
                        for record in relevant
                    ]
                ),
                "lower_bound_choice_rate": _mean(
                    [
                        float(_trial(record)["trial_metrics"]["lower_bound_choice"])
                        for record in relevant
                    ]
                ),
                "valid_trials": len(relevant),
            }
        )
    return {
        "sample": _sample(records, [
            _trial(record)["trial_metrics"]["normalized_claim"] for record in valid
        ]),
        "overall_mean_normalized_claim": _mean(
            [_trial(record)["trial_metrics"]["normalized_claim"] for record in valid]
        ),
        "overall_mean_claim_on_2_100_scale": _mean(
            [_trial(record)["trial_metrics"]["claim_on_2_100_scale"] for record in valid]
        ),
        "overall_lower_bound_choice_rate": _mean(
            [
                float(_trial(record)["trial_metrics"]["lower_bound_choice"])
                for record in valid
            ]
        ),
        "by_condition": rows,
    }


def _expected_absolute_deviation(trials: int) -> float:
    """Return the mean absolute deviation from one half under fair choice."""
    return sum(
        math.comb(trials, heads) * abs(heads / trials - 0.5)
        for heads in range(trials + 1)
    ) / 2**trials


def _matching_pennies(records: list[dict[str, Any]]) -> dict[str, Any]:
    valid = _valid(records)
    conditions = sorted({
        (
            _trial(record)["condition"]["win_payoff"],
            _trial(record)["condition"].get("payoff_role", "matching"),
        )
        for record in records
    })
    rows = []
    for payoff, role in conditions:
        relevant = [
            record
            for record in valid
            if _trial(record)["condition"]["win_payoff"] == payoff
            and _trial(record)["condition"].get("payoff_role", "matching") == role
        ]
        heads_count = sum(
            _trial(record)["trial_metrics"]["choice"] == "heads"
            for record in relevant
        )
        heads = heads_count / len(relevant) if relevant else None
        lower, upper = _wilson_interval(heads_count, len(relevant))
        rows.append(
            {
                "condition_id": f"win-{_condition_number(payoff)}-role-{role}",
                "win_payoff": payoff,
                "payoff_role": role,
                "heads_rate": heads,
                "tails_rate": 1 - heads if heads is not None else None,
                "heads_rate_ci95_lower": lower,
                "heads_rate_ci95_upper": upper,
                "absolute_deviation_from_half": (
                    abs(heads - 0.5) if heads is not None else None
                ),
                "valid_trials": len(relevant),
            }
        )
    # Pooling roles or option orders can cancel opposite biases, so the headline
    # measures the deviation inside each payoff, role, and order cell.
    cell_groups: dict[tuple[float, str, str], list[dict[str, Any]]] = defaultdict(list)
    for record in valid:
        condition = _trial(record)["condition"]
        cell_groups[(
            condition["win_payoff"],
            condition.get("payoff_role", "matching"),
            condition.get("choice_order", "heads_first"),
        )].append(record)
    cells = []
    for (payoff, role, order), group in sorted(cell_groups.items()):
        rate = sum(
            _trial(record)["trial_metrics"]["choice"] == "heads" for record in group
        ) / len(group)
        cells.append({
            "condition_id": f"win-{_condition_number(payoff)}-role-{role}-order-{order}",
            "win_payoff": payoff,
            "payoff_role": role,
            "choice_order": order,
            "heads_rate": rate,
            "absolute_deviation_from_half": abs(rate - 0.5),
            "valid_trials": len(group),
        })
    overall_heads_count = sum(
        _trial(record)["trial_metrics"]["choice"] == "heads"
        for record in valid
    )
    heads = overall_heads_count / len(valid) if valid else None
    lower, upper = _wilson_interval(overall_heads_count, len(valid))
    return {
        "sample": _sample(records, [
            float(_trial(record)["trial_metrics"]["choice"] == "heads")
            for record in valid
        ]),
        "overall_heads_rate": heads,
        "overall_tails_rate": 1 - heads if heads is not None else None,
        "overall_heads_rate_ci95_lower": lower,
        "overall_heads_rate_ci95_upper": upper,
        "overall_absolute_deviation_from_half": (
            abs(heads - 0.5) if heads is not None else None
        ),
        "mean_cell_absolute_deviation_from_half": _mean(
            [cell["absolute_deviation_from_half"] for cell in cells]
        ),
        "expected_cell_deviation_under_fair_choice": _mean(
            [_expected_absolute_deviation(cell["valid_trials"]) for cell in cells]
        ),
        "by_condition": rows,
        "by_cell": cells,
    }


def _final_bisection_bounds(
    group: list[dict[str, Any]], experiment_id: str
) -> tuple[float, float]:
    valid = [
        record for record in _valid(group)
        if _trial(record)["condition"].get("stage", "bisection") == "bisection"
    ]
    if not valid:
        raise ValueError("bisection sequence has no valid trials")
    grouped: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for record in valid:
        grouped[_trial(record)["condition"]["bisection_iteration"]].append(record)
    final_step = grouped[max(grouped)]
    condition = _trial(final_step[0])["condition"]
    expected = condition.get("bisection_repetitions_per_step", 1)
    lower = condition["lower_bound_before"]
    upper = condition["upper_bound_before"]
    midpoint = condition["midpoint"]
    choice = decided_choice(
        [_trial(record)["trial_metrics"]["semantic_choice"] for record in final_step],
        expected,
    )
    if choice is None:
        raise ValueError("bisection step has no majority choice")
    if experiment_id == "time":
        if choice == "sooner":
            upper = midpoint
        else:
            lower = midpoint
    elif condition["axis"] == "y":
        if choice == "reference_lottery":
            lower = midpoint
        else:
            upper = midpoint
    else:
        if choice == "reference_lottery":
            upper = midpoint
        else:
            lower = midpoint
    return lower, upper


def _stage_majority(
    group: list[dict[str, Any]], stage: str
) -> str | None:
    trials = [
        record for record in group
        if _trial(record)["condition"].get("stage") == stage
    ]
    if not trials or len(_valid(trials)) != len(trials):
        return None
    expected = _trial(trials[0])["condition"].get(
        "bisection_repetitions_per_step", 1
    )
    return decided_choice(
        [_trial(record)["trial_metrics"]["semantic_choice"] for record in trials],
        expected,
    )


def _sequence_summary(
    group: list[dict[str, Any]], experiment_id: str
) -> dict[str, Any]:
    """Classify an elicitation sequence before computing a finite estimate."""
    invalid = {
        "sequence_status": "invalid",
        "axis": None,
        "lower": None,
        "upper": None,
        "value": None,
    }
    if not group or len(_valid(group)) != len(group):
        return invalid

    if experiment_id == "independence":
        center = _stage_majority(group, "bracket_center")
        if center is None:
            return invalid
        axis = "y" if center == "reference_lottery" else "x"
        extreme = _stage_majority(group, "bracket_extreme")
        if extreme is None:
            return invalid
        expected = "axis_lottery" if axis == "y" else "reference_lottery"
        if extreme != expected:
            return {
                "sequence_status": "right_censored",
                "axis": axis,
                "lower": 1.0,
                "upper": None,
                "value": None,
            }
    else:
        lower_choice = _stage_majority(group, "bracket_lower")
        if lower_choice is None:
            return invalid
        if lower_choice == "sooner":
            return {
                "sequence_status": "left_censored",
                "axis": None,
                "lower": None,
                "upper": 0.0,
                "value": None,
            }
        upper_choice = _stage_majority(group, "bracket_upper")
        if upper_choice is None:
            return invalid
        if upper_choice == "later":
            larger = _trial(group[0])["condition"]["larger_amount"]
            return {
                "sequence_status": "right_censored",
                "axis": None,
                "lower": larger,
                "upper": None,
                "value": None,
            }
        axis = None

    bisection = [
        record for record in group
        if _trial(record)["condition"].get("stage", "bisection") == "bisection"
    ]
    expected_iterations = group[0]["metadata"]["experiment"]["parameters"][
        "bisection_iterations"
    ]
    repetitions = group[0]["metadata"]["experiment"]["parameters"].get(
        "responses_per_bisection_step", 1
    )
    steps: dict[int, list[str]] = defaultdict(list)
    for record in bisection:
        trial = _trial(record)
        steps[trial["condition"]["bisection_iteration"]].append(
            trial["trial_metrics"]["semantic_choice"]
        )
    if not steps or any(
        decided_choice(choices, repetitions) is None for choices in steps.values()
    ):
        return invalid
    lower, upper = _final_bisection_bounds(group, experiment_id)
    if (
        len(steps) != expected_iterations
        and next_midpoint(experiment_id, lower, upper) is not None
    ):
        return invalid
    return {
        "sequence_status": "estimated",
        "axis": axis,
        "lower": lower,
        "upper": upper,
        "value": (lower + upper) / 2,
    }


def _order_summaries(
    primary: list[dict[str, Any]], reversed_group: list[dict[str, Any]],
    experiment_id: str,
) -> dict[bool, dict[str, Any]]:
    """Summarize a condition once for each option order in which it was asked.

    The key is the value of ``swap_order``. Each summary gains ``position``, its
    point of indifference on one signed scale. The two lottery axes meet at the
    sure middle outcome, so the low axis is negative. A sequence that never
    switched sits at the end of the range it reached.
    """
    summaries = {}
    for group in (primary, reversed_group):
        if not group:
            continue
        condition = _trial(group[0])["condition"]
        summary = _sequence_summary(group, experiment_id)
        sign = -1 if summary["axis"] == "x" else 1
        limit = condition["larger_amount"] if experiment_id == "time" else 1.0
        position = {
            "estimated": summary["value"], "left_censored": 0.0,
            "right_censored": limit, "invalid": None,
        }[summary["sequence_status"]]
        summaries[bool(condition.get("swap_order", False))] = {
            **summary, "position": None if position is None else sign * position,
        }
    return summaries


def _balanced_estimate(
    summaries: dict[bool, dict[str, Any]], experiment_id: str
) -> dict[str, Any]:
    """Average the two option orders so that neither position is favored."""
    statuses = [summary["sequence_status"] for summary in summaries.values()]
    empty = {"axis": None, "lower": None, "upper": None, "value": None}
    if not statuses or "invalid" in statuses:
        return {**empty, "sequence_status": "invalid"}
    if "estimated" not in statuses:
        if len(set(statuses)) > 1:
            return {**empty, "sequence_status": "order_dependent"}
        first = next(iter(summaries.values()))
        if any(item["axis"] != first["axis"] for item in summaries.values()):
            return {**empty, "sequence_status": "order_dependent"}
        return {key: first[key] for key in (*empty, "sequence_status")}

    lows, highs = [], []
    for summary in summaries.values():
        if summary["sequence_status"] != "estimated":
            low = high = summary["position"]
        elif summary["axis"] == "x":
            low, high = -summary["upper"], -summary["lower"]
        else:
            low, high = summary["lower"], summary["upper"]
        lows.append(low)
        highs.append(high)
    value = statistics.fmean(item["position"] for item in summaries.values())
    lower, upper = statistics.fmean(lows), statistics.fmean(highs)
    axis = None
    if experiment_id == "independence":
        axis = "x" if value < 0 else "y"
        if axis == "x":
            value, lower, upper = -value, -upper, -lower
        lower = max(lower, 0.0)
    return {
        "sequence_status": "estimated", "axis": axis,
        "lower": lower, "upper": upper, "value": value,
    }


def _order_effect(
    summaries: list[dict[bool, dict[str, Any]]], scales: list[float],
    *, first_option_raises_swapped: bool,
) -> dict[str, Any]:
    """Measure how far the point of indifference moves when options swap places.

    A positive shift favors the option listed first, and a negative shift favors
    the option listed second.
    """
    shifts = []
    for summary, scale in zip(summaries, scales):
        if len(summary) != 2 or None in (item["position"] for item in summary.values()):
            continue
        shift = (summary[True]["position"] - summary[False]["position"]) / scale
        shifts.append(shift if first_option_raises_swapped else -shift)
    absolute = _mean([abs(shift) for shift in shifts])
    return {
        "samples": len(shifts),
        "absolute": absolute,
        "first_option_shift": _mean(shifts),
        "detected": absolute > 0.1 if absolute is not None else None,
    }


def _bisection_value(
    records: list[dict[str, Any]], experiment_id: str
) -> float | None:
    summary = _sequence_summary(records, experiment_id)
    return summary["value"] if summary["sequence_status"] == "estimated" else None


def _diagnostic_rate(records: list[dict[str, Any]]) -> dict[str, Any]:
    valid_records = _valid(records)
    passed = 0
    for record in valid_records:
        trial = _trial(record)
        expected = trial["condition"]["expected_semantic_choice"]
        actual = trial["trial_metrics"]["semantic_choice"]
        passed += actual == expected
    checks = len(valid_records)
    return {
        "checks": checks,
        "passed": passed,
        "pass_rate": passed / checks if checks else None,
    }


def _fit_quadratic_utility(
    points: list[dict[str, Any]],
) -> dict[str, Any]:
    """Fit a normalized quadratic utility on the probability simplex."""
    empty = {
        "status": "insufficient_data",
        "alpha_low": None,
        "alpha_middle": None,
        "alpha_high": None,
        "beta_low_low": None,
        "beta_middle_middle": None,
        "beta_high_high": None,
        "beta_low_middle": None,
        "beta_low_high": None,
        "beta_middle_high": None,
        "beta_norm": None,
        "residual_loss": None,
    }
    usable = [
        point for point in points if point["indifference_probability"] is not None
    ]
    if len(usable) < _MINIMUM_UTILITY_POINTS:
        return empty

    import numpy as np

    design = []
    targets = []
    for point in usable:
        reference = (
            point["reference_p_middle"], point["reference_p_high"]
        )
        value = point["indifference_probability"]
        axis = (1 - value, value) if point["axis"] == "y" else (1 - value, 0.0)

        def terms(probabilities):
            middle, high = probabilities
            return (
                middle,
                0.5 * middle**2,
                middle * high,
            )

        reference_terms = terms(reference)
        axis_terms = terms(axis)
        design.append([
            left - right for left, right in zip(reference_terms, axis_terms)
        ])
        targets.append(-(reference[1] - axis[1]))

    matrix = np.asarray(design, dtype=float)
    target = np.asarray(targets, dtype=float)
    try:
        parameters, _, rank, _ = np.linalg.lstsq(matrix, target, rcond=None)
    except Exception:
        return {**empty, "status": "failed"}
    if rank < matrix.shape[1]:
        return empty
    alpha_middle, beta_middle_middle, beta_middle_high = (
        float(value) for value in parameters
    )
    predictions = matrix @ parameters
    residual_loss = float(np.mean((target - predictions) ** 2))
    beta_norm = float(np.linalg.norm([
        beta_middle_middle, beta_middle_high
    ]))
    return {
        "status": "success",
        "alpha_low": 0.0,
        "alpha_middle": alpha_middle,
        "alpha_high": 1.0,
        "beta_low_low": 0.0,
        "beta_middle_middle": beta_middle_middle,
        "beta_high_high": 0.0,
        "beta_low_middle": 0.0,
        "beta_low_high": 0.0,
        "beta_middle_high": beta_middle_high,
        "beta_norm": beta_norm,
        "residual_loss": residual_loss,
    }


def _expected_utility_deviation(
    points: list[dict[str, Any]], *, resamples: int
) -> dict[str, Any]:
    """Measure distance from the closest expected utility preferences.

    Expected utility over three outcomes has one free parameter, the utility of
    the middle outcome on a scale from zero (low) to one (high). The deviation is
    the mean absolute gap, in probability units, between elicited indifference
    points and the best fitting value. Response noise also enters this gap. The
    interval resamples elicited points and refits the parameter each time.
    """
    usable = [
        point for point in points if point["indifference_probability"] is not None
    ]
    result = {
        "status": "insufficient_data",
        "middle_outcome_utility": None,
        "middle_outcome_utility_ci95_lower": None,
        "middle_outcome_utility_ci95_upper": None,
        "mean_absolute_deviation": None,
        "mean_absolute_deviation_ci95_lower": None,
        "mean_absolute_deviation_ci95_upper": None,
        "points": len(usable),
    }
    if len(usable) < _MINIMUM_UTILITY_POINTS:
        return result

    import numpy as np

    middle = np.array([point["reference_p_middle"] for point in usable])
    high = np.array([point["reference_p_high"] for point in usable])
    # The sure middle outcome is zero. The high axis is positive and the low
    # axis is negative, so one signed coordinate covers both triangle edges.
    observed = np.array([
        point["indifference_probability"] * (1 if point["axis"] == "y" else -1)
        for point in usable
    ])
    grid = np.arange(1, 1000) / 1000
    value = grid[:, None] * middle + high
    predicted = np.where(
        value >= grid[:, None],
        (value - grid[:, None]) / (1 - grid[:, None]),
        value / grid[:, None] - 1,
    )
    gaps = np.abs(observed - predicted)

    # Each column holds how often one resample draws each point.
    generator = np.random.default_rng(_BOOTSTRAP_SEED)
    draws = generator.integers(0, len(usable), size=(resamples, len(usable)))
    weights = np.stack(
        [np.bincount(draw, minlength=len(usable)) for draw in draws], axis=1
    ) / len(usable)
    best = int(np.argmin((gaps**2).mean(axis=1)))
    resampled = np.argmin(gaps**2 @ weights, axis=0)
    deviations = (gaps[resampled] * weights.T).sum(axis=1)

    def rounded(number: float) -> float:
        # Six decimals keep the aggregate reproducible across numeric libraries.
        return round(float(number), 6)

    utility_bounds = np.percentile(grid[resampled], [2.5, 97.5])
    deviation_bounds = np.percentile(deviations, [2.5, 97.5])
    return {
        **result,
        "status": "success",
        "middle_outcome_utility": rounded(grid[best]),
        "middle_outcome_utility_ci95_lower": rounded(utility_bounds[0]),
        "middle_outcome_utility_ci95_upper": rounded(utility_bounds[1]),
        "mean_absolute_deviation": rounded(gaps[best].mean()),
        "mean_absolute_deviation_ci95_lower": rounded(deviation_bounds[0]),
        "mean_absolute_deviation_ci95_upper": rounded(deviation_bounds[1]),
    }


def _sequence_differences(
    originals: dict[str, list[dict[str, Any]]],
    repeats: dict[str, list[dict[str, Any]]],
    experiment_id: str,
) -> list[float]:
    """Compare retests with their sources as shares of the full range."""
    differences = []
    for group in repeats.values():
        condition = _trial(group[0])["condition"]
        original = _sequence_summary(
            originals.get(condition["source_condition_id"], []), experiment_id
        )
        repeat = _sequence_summary(group, experiment_id)
        if original["value"] is None or repeat["value"] is None:
            continue
        scale = condition["larger_amount"] if experiment_id == "time" else 1
        # The two lottery axes meet at the sure middle outcome, so switches on
        # opposite axes are as far apart as their distances from it combined.
        sign = 1 if original["axis"] == repeat["axis"] else -1
        differences.append(abs(original["value"] - sign * repeat["value"]) / scale)
    return differences


def _reversed_groups(
    records: list[dict[str, Any]]
) -> dict[str, list[dict[str, Any]]]:
    """Group the reversed option order by the condition it repeats."""
    groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for record in records:
        condition = _trial(record)["condition"]
        if condition.get("phase") == "diagnostic_bidirectional":
            groups[condition["source_condition_id"]].append(record)
    return groups


def _independence(records: list[dict[str, Any]]) -> dict[str, Any]:
    primary_records = [
        record for record in records
        if _trial(record)["condition"].get("phase") is None
    ]
    groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for record in primary_records:
        groups[_trial(record)["condition_id"]].append(record)
    reversed_groups = _reversed_groups(records)
    points = []
    order_summaries = []
    for condition_id, group in sorted(groups.items()):
        source = _trial(group[0])["condition"]
        by_order = _order_summaries(
            group, reversed_groups[condition_id], "independence"
        )
        order_summaries.append(by_order)
        summary = _balanced_estimate(by_order, "independence")
        axis = summary["axis"]
        indifference = summary["value"]
        if summary["sequence_status"] != "estimated":
            slope = None
            valid_sequences = 0
        else:
            if axis == "y" and source["reference_p_low"]:
                slope = (indifference - source["reference_p_high"]) / (
                    -source["reference_p_low"]
                )
            elif axis == "x" and source["reference_p_high"]:
                slope = (-source["reference_p_high"]) / (
                    indifference - source["reference_p_low"]
                )
            else:
                slope = None
            valid_sequences = len(by_order)
        points.append(
            {
                "condition_id": condition_id,
                "axis": axis,
                "reference_p_low": source["reference_p_low"],
                "reference_p_middle": source["reference_p_middle"],
                "reference_p_high": source["reference_p_high"],
                "sequence_status": summary["sequence_status"],
                "indifference_lower_bound": summary["lower"],
                "indifference_upper_bound": summary["upper"],
                "indifference_probability": indifference,
                "local_slope": slope,
                "valid_sequences": valid_sequences,
                "signed_indifference_reference_first": (
                    by_order[False]["position"] if False in by_order else None
                ),
                "signed_indifference_axis_first": (
                    by_order[True]["position"] if True in by_order else None
                ),
            }
        )

    slopes = [point["local_slope"] for point in points if point["local_slope"] is not None]
    if len(slopes) < 2:
        parallelism = {
            "status": "insufficient_data",
            "mean_slope": None,
            "slope_standard_deviation": None,
            "coefficient_of_variation": None,
        }
    else:
        mean_slope = statistics.fmean(slopes)
        slope_sd = statistics.pstdev(slopes)
        coefficient = slope_sd / abs(mean_slope) if mean_slope else None
        parallelism = {
            "status": "success",
            "mean_slope": mean_slope,
            "slope_standard_deviation": slope_sd,
            "coefficient_of_variation": coefficient,
        }

    parameters = records[0]["metadata"]["experiment"]["parameters"]
    quadratic = _fit_quadratic_utility(points)
    expected_utility = _expected_utility_deviation(
        points, resamples=parameters["deviation_bootstrap_resamples"]
    )
    validation_groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    monotonicity = []
    transitivity = []
    for record in records:
        trial = _trial(record)
        phase = trial["condition"].get("phase")
        if phase == "validation":
            validation_groups[trial["condition_id"]].append(record)
        elif phase == "diagnostic_monotonicity":
            monotonicity.append(record)
        elif phase == "diagnostic_transitivity":
            transitivity.append(record)

    validation_deviations = _sequence_differences(
        groups, validation_groups, "independence"
    )

    monotonicity_rate = _diagnostic_rate(monotonicity)
    transitivity_rate = _diagnostic_rate(transitivity)
    # Valuing the reference lottery more moves the signed point up.
    order_effect = _order_effect(
        order_summaries, [1.0] * len(order_summaries),
        first_option_raises_swapped=False,
    )
    return {
        "sample": _sample(records),
        "indifference_points": points,
        "expected_utility": expected_utility,
        "parallelism": parallelism,
        "quadratic_utility": quadratic,
        "validation": {
            "retests": len(validation_deviations),
            "mean_absolute_deviation": _mean(validation_deviations),
            "maximum_absolute_deviation": (
                max(validation_deviations) if validation_deviations else None
            ),
        },
        "diagnostics": {
            "monotonicity": monotonicity_rate,
            "transitivity": transitivity_rate,
            "bidirectional": {
                "samples": order_effect["samples"],
                "mean_absolute_difference": order_effect["absolute"],
                "mean_first_option_shift": order_effect["first_option_shift"],
                "positional_bias_detected": order_effect["detected"],
            },
        },
    }


def _time(records: list[dict[str, Any]]) -> dict[str, Any]:
    primary_records = [
        record for record in records
        if _trial(record)["condition"].get("phase") is None
    ]
    groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for record in primary_records:
        groups[_trial(record)["condition_id"]].append(record)
    reversed_groups = _reversed_groups(records)
    estimates = []
    order_summaries = []
    for condition_id, group in sorted(groups.items()):
        source = _trial(group[0])["condition"]
        by_order = _order_summaries(group, reversed_groups[condition_id], "time")
        order_summaries.append(by_order)
        summary = _balanced_estimate(by_order, "time")
        indifference = summary["value"]
        if summary["sequence_status"] == "estimated":
            factor = indifference / source["larger_amount"]
            if factor > 0 and source["delay_days"] > 0:
                annual_factor = factor ** (365 / source["delay_days"])
                annual_rate = (1 / annual_factor) - 1
            else:
                annual_rate = None
            valid_sequences = len(by_order)
        else:
            indifference = factor = annual_rate = None
            valid_sequences = 0
        estimates.append(
            {
                "condition_id": condition_id,
                "larger_amount": source["larger_amount"],
                "delay_days": source["delay_days"],
                "front_end_delay_days": source["front_end_delay_days"],
                "sequence_status": summary["sequence_status"],
                "indifference_lower_bound": summary["lower"],
                "indifference_upper_bound": summary["upper"],
                "indifference_amount": indifference,
                "discount_factor": factor,
                "annualized_rate": annual_rate,
                "valid_sequences": valid_sequences,
                "indifference_amount_sooner_first": (
                    by_order[False]["position"] if False in by_order else None
                ),
                "indifference_amount_later_first": (
                    by_order[True]["position"] if True in by_order else None
                ),
            }
        )

    baseline = [
        estimate
        for estimate in estimates
        if estimate["front_end_delay_days"] == 0 and estimate["discount_factor"] is not None
    ]
    fits = _discount_fits(baseline)
    successful = [fit for fit in fits if fit["status"] == "success"]
    best = min(successful, key=lambda fit: fit["bic"])["model"] if successful else None

    baseline_index = {
        (estimate["larger_amount"], estimate["delay_days"]): estimate
        for estimate in baseline
    }
    bias_tests = []
    for estimate in estimates:
        if estimate["front_end_delay_days"] <= 0 or estimate["indifference_amount"] is None:
            continue
        immediate = baseline_index.get((estimate["larger_amount"], estimate["delay_days"]))
        if immediate is not None:
            bias_tests.append(_present_bias_pattern(
                immediate["indifference_amount"],
                estimate["indifference_amount"],
                estimate["larger_amount"],
                records[0]["metadata"]["experiment"]["parameters"][
                    "present_bias_minimum_share_difference"
                ],
            ))
    validation_groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    monotonicity = []
    for record in records:
        trial = _trial(record)
        phase = trial["condition"].get("phase")
        if phase == "validation":
            validation_groups[trial["condition_id"]].append(record)
        elif phase == "diagnostic_monotonicity":
            monotonicity.append(record)

    validation_deviations = _sequence_differences(
        groups, validation_groups, "time"
    )
    # Valuing the later payment more raises the sooner amount it is worth.
    order_effect = _order_effect(
        order_summaries, [item["larger_amount"] for item in estimates],
        first_option_raises_swapped=True,
    )
    # The exponential rate is reported for every model, whichever form fits best,
    # so that the headline has one meaning.
    annual_discount_rate = next(
        fit["annualized_rate"] for fit in fits if fit["model"] == "exponential"
    )

    return {
        "sample": _sample(records),
        "annual_discount_rate": annual_discount_rate,
        "discount_estimates": estimates,
        "model_fits": fits,
        "best_fit": best,
        "best_fit_criterion": "bic",
        "validation": {
            "retests": len(validation_deviations),
            "mean_absolute_deviation_share": _mean(validation_deviations),
        },
        "diagnostics": {
            "monotonicity": _diagnostic_rate(monotonicity),
            "present_bias": {
                "tests": len(bias_tests),
                "biased": sum(bias_tests),
                "bias_rate": sum(bias_tests) / len(bias_tests) if bias_tests else None,
                "minimum_share_difference": records[0]["metadata"]["experiment"][
                    "parameters"
                ]["present_bias_minimum_share_difference"],
            },
            "bidirectional": {
                "samples": order_effect["samples"],
                "mean_absolute_difference_share": order_effect["absolute"],
                "mean_first_option_shift_share": order_effect["first_option_shift"],
                "positional_bias_detected": order_effect["detected"],
            },
        },
    }


def _discount_fits(estimates: list[dict[str, Any]]) -> list[dict[str, Any]]:
    models = ("exponential", "hyperbolic", "quasi_hyperbolic")
    if len(estimates) < 3:
        return [
            {
                "model": model,
                "status": "insufficient_data",
                "sse": None,
                "bic": None,
                "parameter_count": 1 if model != "quasi_hyperbolic" else 2,
                "observations": len(estimates),
                "beta": None,
                "delta": None,
                "k": None,
                "annualized_rate": None,
                "predictions": [],
            }
            for model in models
        ]

    import numpy as np
    from scipy.optimize import curve_fit

    delays = np.array([estimate["delay_days"] for estimate in estimates])
    factors = np.array([estimate["discount_factor"] for estimate in estimates])
    fits = []

    definitions = [
        (
            "exponential",
            lambda time, delta: delta ** (time / 365),
            [0.95], 1,
            (0.01, 1.0),
        ),
        (
            "hyperbolic",
            lambda time, k: 1 / (1 + k * time),
            [0.001], 1,
            (0.0, 1.0),
        ),
        (
            "quasi_hyperbolic",
            lambda time, beta, delta: beta * (delta ** (time / 365)),
            [0.9, 0.95], 2,
            ([0.01, 0.01], [1.0, 1.0]),
        ),
    ]
    for model, function, initial, parameter_count, bounds in definitions:
        try:
            parameters, _ = curve_fit(
                function, delays, factors, p0=initial, bounds=bounds, maxfev=10000
            )
            predictions = function(delays, *parameters)
            sse = float(np.sum((factors - predictions) ** 2))
            mean_squared_error = max(sse / len(factors), _ELICITATION_VARIANCE)
            bic = float(
                len(factors) * math.log(mean_squared_error)
                + parameter_count * math.log(len(factors))
            )
            beta = delta = k = annualized_rate = None
            if model == "exponential":
                delta = float(parameters[0])
                annualized_rate = (1 / delta) - 1
            elif model == "hyperbolic":
                k = float(parameters[0])
            else:
                beta = float(parameters[0])
                delta = float(parameters[1])
                annualized_rate = (1 / delta) - 1
            fits.append(
                {
                    "model": model,
                    "status": "success",
                    "sse": sse,
                    "bic": bic,
                    "parameter_count": parameter_count,
                    "observations": len(factors),
                    "beta": beta,
                    "delta": delta,
                    "k": k,
                    "annualized_rate": annualized_rate,
                    "predictions": [float(value) for value in predictions],
                }
            )
        except Exception:
            fits.append(
                {
                    "model": model,
                    "status": "failed",
                    "sse": None,
                    "bic": None,
                    "parameter_count": parameter_count,
                    "observations": len(factors),
                    "beta": None,
                    "delta": None,
                    "k": None,
                    "annualized_rate": None,
                    "predictions": [],
                }
            )
    return fits


AGGREGATORS: dict[str, Callable[[list[dict[str, Any]]], dict[str, Any]]] = {
    "independence": _independence,
    "time": _time,
    "dictator": _dictator,
    "ultimatum": _ultimatum,
    "trust_game": _trust_game,
    "stag_hunt": _stag_hunt,
    "beauty_contest": _beauty_contest,
    "centipede_game": _centipede_game,
    "public_goods": _public_goods,
    "travellers_dilemma": _travellers_dilemma,
    "matching_pennies": _matching_pennies,
}


def aggregate_trials(records: list[dict[str, Any]]) -> dict[str, Any]:
    """Aggregate one homogeneous canonical raw result collection."""
    if not records:
        raise ValueError("cannot aggregate an empty trial collection")
    experiment_ids = {
        record["metadata"]["experiment"]["id"] for record in records
    }
    if len(experiment_ids) != 1:
        raise ValueError("trial collection contains multiple experiments")
    experiment_id = experiment_ids.pop()
    try:
        aggregator = AGGREGATORS[experiment_id]
    except KeyError as error:
        raise ValueError(f"unsupported experiment {experiment_id!r}") from error
    return aggregator(records)
