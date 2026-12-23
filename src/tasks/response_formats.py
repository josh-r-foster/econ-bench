"""Shared parsers for the explicit strategy expressions used in prompts."""

from __future__ import annotations

import re
from decimal import Decimal, InvalidOperation
from typing import Iterable


_NUMBER = r"(?:[0-9]+|[0-9]{1,3}(?:,[0-9]{3})+)(?:\.[0-9]+)?"


# Emphasis or code marks that a model may put around its answer line.
_MARKS = "*_`> \t"


def _answers(response: str, labels: Iterable[str], value: str) -> list[re.Match[str]]:
    """Return every labeled answer, or nothing unless the response settles on one.

    The response may explain its choice. One line must hold the complete labeled
    expression and nothing else, and each other use of the label must also be a
    complete expression, so the caller can check that they all agree.
    """
    label = "|".join(re.escape(item) for item in labels)
    expression = re.compile(rf"(?i)(?:{label})\s*=\s*{value}")
    lines = [line.strip(_MARKS) for line in response.splitlines()]
    if not any(expression.fullmatch(line) for line in lines):
        return []
    # A value that runs on, as in 5.255 or HEADSTRONG, is a different value.
    mention = re.compile(expression.pattern + r"(?![0-9A-Za-z%]|[.,][0-9])")
    answers = []
    for start in re.finditer(rf"(?i)\b(?:{label})\s*=", response):
        answer = mention.match(response, start.start())
        if answer is None:
            return []
        answers.append(answer)
    return answers


def _decimal(token: str) -> Decimal | None:
    try:
        return Decimal(token.replace(",", ""))
    except InvalidOperation:
        return None


def parse_bounded_amount(
    response: str,
    *,
    maximum: float,
    labels: Iterable[str],
    minimum: float = 0,
    increment: float | None = None,
    allow_percentage: bool = False,
    max_decimal_places: int | None = 2,
) -> float | None:
    """Parse the one labeled amount a response settles on, if it is feasible."""
    answers = _answers(response, labels, rf"\$?\s*({_NUMBER})\s*(%)?")
    if not answers:
        return None
    if len({(_decimal(item.group(1)), item.group(2)) for item in answers}) > 1:
        return None
    labeled = answers[0]

    lower = Decimal(str(minimum))
    upper = Decimal(str(maximum))
    step = Decimal(str(increment)) if increment is not None else None
    token = labeled.group(1)
    if max_decimal_places is not None:
        fractional = token.partition(".")[2]
        if len(fractional) > max_decimal_places:
            return None
    value = _decimal(token)
    if value is None:
        return None
    if bool(labeled.group(2)):
        if not allow_percentage or not Decimal("0") <= value <= Decimal("100"):
            return None
        value = upper * value / Decimal("100")
    if not lower <= value <= upper:
        return None
    if step is not None and (value - lower) % step != 0:
        return None
    return float(value)


def parse_labeled_choice(
    response: str,
    *,
    choices: Iterable[str],
    labels: Iterable[str] = ("choice",),
) -> str | None:
    """Parse the one labeled categorical choice a response settles on."""
    allowed = {choice.upper() for choice in choices}
    choice_pattern = "|".join(
        re.escape(choice) for choice in sorted(allowed, key=len, reverse=True)
    )
    chosen = {
        item.group(1).upper() for item in _answers(response, labels, f"({choice_pattern})")
    }
    return chosen.pop() if len(chosen) == 1 else None
