"""A hard spending limit shared by every run that draws on one named budget.

Before a question is sent, the most it could cost is set aside: its longest
possible prompt and a full-length answer at the published price. When the answer
arrives, the amount set aside is replaced by the cost of the tokens actually
used. A question whose highest possible cost does not fit is never sent, so the
limit holds even if every open question turns out as expensive as it could be.
"""

from __future__ import annotations

import argparse
import fcntl
import json
import re
import uuid
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterator

from src.results.provenance import utc_now

PROJECT_ROOT = Path(__file__).resolve().parents[2]
PRICING_PATH = PROJECT_ROOT / "config" / "model_pricing.json"
MODELS_PATH = PROJECT_ROOT / "config" / "models.json"
LEDGER_ROOT = PROJECT_ROOT / "data" / "releases" / "spending"
# Covers the few tokens a provider adds around a prompt.
PROMPT_OVERHEAD_TOKENS = 100
BUDGET_NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]*")


class SpendingLimitReached(RuntimeError):
    """The next question could take spending past the limit."""


@dataclass(frozen=True)
class Price:
    """Dollars per million tokens for one model and request mode."""

    input: float
    output: float

    def cost(self, prompt_tokens: int, completion_tokens: int) -> float:
        return (
            prompt_tokens * self.input + completion_tokens * self.output
        ) / 1_000_000

    def highest_cost(self, prompt: str, max_output_tokens: int) -> float:
        # A token covers at least one byte, so bytes bound the prompt's tokens.
        return self.cost(
            len(prompt.encode("utf-8")) + PROMPT_OVERHEAD_TOKENS, max_output_tokens
        )


def model_price(model_id: str, *, batch: bool) -> Price:
    pricing = json.loads(PRICING_PATH.read_text(encoding="utf-8"))
    record = next(
        (item for item in pricing["models"] if item["id"] == model_id), None
    )
    if record is None:
        raise ValueError(f"no reviewed price for {model_id!r}")
    models = json.loads(MODELS_PATH.read_text(encoding="utf-8"))["models"]
    provider = next(item["provider"] for item in models if item["id"] == model_id)
    multiplier = pricing["batch_price_multiplier"][provider] if batch else 1
    return Price(record["input"] * multiplier, record["output"] * multiplier)


@dataclass
class LedgerState:
    limit_usd: float | None = None
    open: dict[str, float] = field(default_factory=dict)
    settled: list[dict[str, Any]] = field(default_factory=list)

    @property
    def spent_usd(self) -> float:
        return sum(entry["usd"] for entry in self.settled)

    @property
    def committed_usd(self) -> float:
        return self.spent_usd + sum(self.open.values())


class Budget:
    """An append-only ledger that several runs can share, one limit for all."""

    def __init__(self, path: Path, limit_usd: float):
        if not limit_usd > 0:
            raise ValueError("the spending limit must be positive")
        self.path = path
        self.limit_usd = limit_usd
        path.parent.mkdir(parents=True, exist_ok=True)
        with self._locked() as (state, append):
            if state.limit_usd is None:
                append("limit", usd=limit_usd)
            elif state.limit_usd != limit_usd:
                raise ValueError(
                    f"budget {path.stem} has a limit of ${state.limit_usd:.2f}, not "
                    f"${limit_usd:.2f}. Use that limit or start a new budget"
                )

    @contextmanager
    def _locked(self) -> Iterator[tuple[LedgerState, Any]]:
        with self.path.open("a+", encoding="utf-8") as handle:
            fcntl.flock(handle, fcntl.LOCK_EX)
            handle.seek(0)

            def append(event: str, **fields: Any) -> None:
                handle.write(json.dumps({"event": event, "at": utc_now(), **fields}) + "\n")
                handle.flush()

            yield read_state(handle), append

    def state(self) -> LedgerState:
        with self._locked() as (state, _append):
            return state

    def remaining_usd(self) -> float:
        return self.limit_usd - self.state().committed_usd

    def reserve(self, ticket: str, usd: float, *, model_id: str) -> None:
        """Set aside the most a request could cost, or refuse it."""
        with self._locked() as (state, append):
            if ticket in state.open:
                raise ValueError(f"{ticket} is already set aside")
            if state.committed_usd + usd > self.limit_usd:
                raise SpendingLimitReached(
                    f"the next request could cost ${usd:.4f}, and "
                    f"${state.committed_usd:.4f} of the ${self.limit_usd:.2f} limit "
                    "is already spent or set aside"
                )
            append("reserved", ticket=ticket, model=model_id, usd=usd)

    def settle(
        self, ticket: str, usd: float | None, *, model_id: str, questions: int = 1,
        prompt_tokens: int = 0, completion_tokens: int = 0,
    ) -> None:
        """Replace a reservation with its cost, or keep it all when unknown."""
        with self._locked() as (state, append):
            if ticket not in state.open:
                return
            append(
                "settled", ticket=ticket, model=model_id,
                usd=state.open[ticket] if usd is None else usd,
                measured=usd is not None, questions=questions,
                prompt_tokens=prompt_tokens, completion_tokens=completion_tokens,
            )


def read_state(lines: Any) -> LedgerState:
    state = LedgerState()
    for line in lines:
        entry = json.loads(line)
        if entry["event"] == "limit":
            state.limit_usd = entry["usd"]
        elif entry["event"] == "reserved":
            state.open[entry["ticket"]] = entry["usd"]
        elif entry["event"] == "settled":
            state.open.pop(entry["ticket"], None)
            state.settled.append(entry)
    return state


def _refused_by_provider(error: Exception) -> bool:
    """Return whether the provider rejected a request instead of answering it."""
    status = getattr(error, "status_code", None) or getattr(error, "code", None)
    return isinstance(status, int) and 400 <= status < 500 and status != 408


class BudgetedInterface:
    """Charge every live call of a model interface to a budget."""

    def __init__(self, interface: Any, budget: Budget, model_id: str):
        self._interface = interface
        self._budget = budget
        self._model_id = model_id
        self._price = model_price(model_id, batch=False)

    def __getattr__(self, name: str) -> Any:
        return getattr(self._interface, name)

    def generate_response(self, *, prompt: str, max_new_tokens: int, **options: Any):
        ticket = f"live-{uuid.uuid4().hex}"
        self._budget.reserve(
            ticket, self._price.highest_cost(prompt, max_new_tokens),
            model_id=self._model_id,
        )
        try:
            result = self._interface.generate_response(
                prompt=prompt, max_new_tokens=max_new_tokens, **options
            )
        except Exception as error:
            refused = _refused_by_provider(error)
            self._budget.settle(
                ticket, 0.0 if refused else None, model_id=self._model_id, questions=0,
            )
            raise
        usage = getattr(self._interface, "last_usage", None)
        if usage is None or None in usage:
            self._budget.settle(ticket, None, model_id=self._model_id)
        else:
            self._budget.settle(
                ticket, self._price.cost(*usage), model_id=self._model_id,
                prompt_tokens=usage[0], completion_tokens=usage[1],
            )
        return result


def add_budget_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--budget",
        help="Name of the budget to charge. Runs that share a name share one limit",
    )
    parser.add_argument(
        "--max-spend-usd", type=float,
        help="Most that every run on this budget may cost in total",
    )


def budget_from_arguments(
    parser: argparse.ArgumentParser, args: argparse.Namespace, *, required: bool
) -> Budget | None:
    if args.budget is None and args.max_spend_usd is None and not required:
        return None
    if args.budget is None or args.max_spend_usd is None:
        parser.error("a paid run needs both --budget and --max-spend-usd")
    if not BUDGET_NAME.fullmatch(args.budget):
        parser.error("a budget name may use letters, digits, dots, dashes, underscores")
    try:
        return Budget(LEDGER_ROOT / f"{args.budget}.jsonl", args.max_spend_usd)
    except ValueError as error:
        parser.error(str(error))
