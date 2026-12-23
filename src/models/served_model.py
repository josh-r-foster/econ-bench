"""Confirm that the model which answered is the model that was requested."""

from __future__ import annotations

import re

# A date or build number such as -2025-08-07, -20250929, -0709, or -001. One or
# two digits are left out because they name a different model, as in
# claude-opus-4 and claude-opus-4-7.
VERSION_SUFFIX = re.compile(r"-(\d{4}-\d{2}-\d{2}|\d{8}|\d{3,4})")


class ModelMismatchError(RuntimeError):
    """A provider answered with a model other than the requested one."""


def confirm_served_model(requested: str, served: str | None) -> str:
    """Return the served model, or raise if it is not the requested one."""
    if served and served.startswith(requested):
        suffix = served[len(requested):]
        if not suffix or VERSION_SUFFIX.fullmatch(suffix):
            return served
    answered = f"{served} answered" if served else "the provider named no model"
    raise ModelMismatchError(f"{requested} was requested but {answered}")
