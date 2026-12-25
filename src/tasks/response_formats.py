"""Shared parsers for the explicit strategy expressions used in prompts."""

from __future__ import annotations

import re
from decimal import Decimal, InvalidOperation
from typing import Iterable


_NUMBER = r"(?:[0-9]+|[0-9]{1,3}(?:,[0-9]{3})+)(?:\.[0-9]+)?"


# Emphasis, code, or math marks that a model may put around its answer.
_MARKS = "*_`>$ \t"
# Words that leave a choice open when they share its sentence.
_OPEN = r"(?:if|unless|whether|or|not|never|when|provided|assuming|otherwise)"
_SENTENCE_END = re.compile(r"[.!?](?=\s)|\n")
# What may follow a settled answer: the end of its line, or punctuation.
_SETTLED = re.compile(
    rf"(?i)[*_`$]*(?:[ \t]*(?:\n|\Z)|[.;:!)](?!\S*\w)|,(?=[ \t]+\w)(?!\s*{_OPEN}\b))"
)


def _settles(response: str, answer: re.Match[str]) -> bool:
    """Tell whether an answer inside a sentence is stated without conditions."""
    if _SETTLED.match(response, answer.end()) is None:
        return False
    start = max(
        (end.end() for end in _SENTENCE_END.finditer(response, 0, answer.start())),
        default=0,
    )
    return re.search(rf"(?i)\b{_OPEN}\b", response[start:answer.start()]) is None


def _answers(response: str, labels: Iterable[str], value: str) -> list[re.Match[str]]:
    """Return every labeled answer, or nothing unless the response settles on one.

    The response may explain its choice. At least one labeled expression must be
    a line of its own or end a clause that sets no condition. Each other use of
    the label must also be a complete expression, so the caller can check that
    they all agree.
    """
    label = "|".join(re.escape(item) for item in labels)
    expression = re.compile(rf"(?i)(?:{label})\s*=\s*{value}")
    # A value that runs on, as in 5.255 or HEADSTRONG, is a different value.
    mention = re.compile(expression.pattern + r"(?![0-9A-Za-z%]|[.,][0-9])")
    answers = []
    for start in re.finditer(rf"(?i)\b(?:{label})\s*=", response):
        answer = mention.match(response, start.start())
        if answer is None:
            return []
        answers.append(answer)
    lines = [line.strip(_MARKS) for line in response.splitlines()]
    if any(expression.fullmatch(line) for line in lines) or any(
        _settles(response, answer) for answer in answers
    ):
        return answers
    return []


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
