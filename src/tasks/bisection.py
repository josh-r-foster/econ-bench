"""Midpoint grid shared by bisection planning and aggregation."""

from __future__ import annotations


def next_midpoint(experiment_id: str, lower: float, upper: float) -> float | None:
    """Return the midpoint a prompt can display, or None once the grid is exhausted.

    Prompts show probabilities to 0.1 percentage points and payments to one cent.
    An interval one step wide contains no further distinct question, so the
    sequence has converged even when iterations remain.
    """
    midpoint = (lower + upper) / 2
    midpoint = (
        round(midpoint * 100, 1) / 100
        if experiment_id == "independence"
        else round(midpoint, 2)
    )
    return midpoint if lower < midpoint < upper else None


def decided_choice(choices: list[str], maximum: int) -> str | None:
    """Return the choice that a majority of ``maximum`` answers already settles.

    A question is asked until one choice holds that majority, so the last answer
    is requested only when the earlier ones disagree.
    """
    return next(
        (choice for choice in choices if choices.count(choice) > maximum // 2), None
    )
