#!/usr/bin/env python3
"""Run one or more canonical EconBench experiments."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.models.spending import (
    SpendingLimitReached,
    add_budget_arguments,
    budget_from_arguments,
)
from src.tasks.batch_engine import (
    DEFAULT_POLL_SECONDS,
    FixtureBatchSender,
    run_batch_mode,
)
from src.tasks.config import active_experiments
from src.tasks.engine import (
    ProviderOutageError,
    new_run_id,
    report_provider_outage,
    run_batch,
)


def main(argv: list[str] | None = None) -> int:
    active = [item["id"] for item in active_experiments()]
    parser = argparse.ArgumentParser(description="Run canonical EconBench experiments")
    parser.add_argument("--model", required=True)
    parser.add_argument("--run-id")
    parser.add_argument("--experiments", nargs="+", choices=active)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument(
        "--fixture", action="store_true",
        help="Use the deterministic offline provider",
    )
    parser.add_argument(
        "--reuse-run", metavar="RUN_ID",
        help="Keep matching answers from this completed run and request only the rest",
    )
    parser.add_argument("--release-root", type=Path)
    parser.add_argument(
        "--batch", action="store_true",
        help="Send questions through the provider's discounted batch endpoint",
    )
    parser.add_argument(
        "--poll-seconds", type=float, default=DEFAULT_POLL_SECONDS,
        help="Seconds between batch status checks (default: %(default)s)",
    )
    parser.add_argument(
        "--resubmit-unconfirmed", action="store_true",
        help="Resend a batch after checking that the provider never received it",
    )
    add_budget_arguments(parser)
    args = parser.parse_args(argv)
    if args.reuse_run and args.batch:
        parser.error("--reuse-run works with regular calls, not with --batch")
    budget = budget_from_arguments(parser, args, required=not args.fixture)

    run_id = args.run_id or new_run_id()
    try:
        if args.batch:
            results = run_batch_mode(
                args.model, run_id=run_id, experiment_ids=args.experiments,
                sender=FixtureBatchSender() if args.fixture else None,
                resume=args.resume, release_root=args.release_root,
                poll_seconds=args.poll_seconds,
                resubmit_unconfirmed=args.resubmit_unconfirmed, budget=budget,
            )
        else:
            results = run_batch(
                args.model, run_id=run_id, experiment_ids=args.experiments,
                fixture=args.fixture, resume=args.resume,
                release_root=args.release_root, budget=budget,
                reuse_run_id=args.reuse_run,
            )
    except ProviderOutageError as exc:
        report_provider_outage(exc, run_id)
        return 1
    except SpendingLimitReached as exc:
        print(f"RUN STOPPED AT THE SPENDING LIMIT: {exc}", file=sys.stderr)
        return 1
    for result in results:
        print(result["paths"].derived)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
