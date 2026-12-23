#!/usr/bin/env python3
"""Report what a budget has spent and what a full run would cost at that rate."""

from __future__ import annotations

import argparse
import sys
from collections import defaultdict
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from scripts.estimate_release import build_estimate
from src.models.spending import LEDGER_ROOT, model_price, read_state


def build_report(path: Path) -> dict:
    with path.open(encoding="utf-8") as handle:
        state = read_state(handle)
    totals: dict[str, dict[str, float]] = defaultdict(lambda: defaultdict(float))
    for entry in state.settled:
        row = totals[entry["model"]]
        row["usd"] += entry["usd"]
        if entry["prompt_tokens"] or entry["completion_tokens"]:
            for name in ("questions", "prompt_tokens", "completion_tokens"):
                row[name] += entry[name]
    estimate = build_estimate()
    models = []
    for model_id, row in totals.items():
        questions = int(row["questions"])
        output = row["completion_tokens"] / questions if questions else None
        models.append({
            "id": model_id, "questions": questions, "spent_usd": row["usd"],
            "mean_output_tokens": output,
            "full_batch_run_usd": None if output is None else (
                model_price(model_id, batch=True).cost(
                    estimate["estimated_input_tokens_per_model"],
                    estimate["calls_per_model"] * output,
                )
            ),
        })
    return {
        "limit_usd": state.limit_usd, "spent_usd": state.spent_usd,
        "set_aside_usd": state.committed_usd - state.spent_usd, "models": models,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("budget", help="Budget name used for the runs")
    args = parser.parse_args(argv)
    path = LEDGER_ROOT / f"{args.budget}.jsonl"
    if not path.is_file():
        parser.error(f"no budget is recorded at {path}")
    report = build_report(path)
    print(
        f"Spent ${report['spent_usd']:.4f} of ${report['limit_usd']:.2f}, with "
        f"${report['set_aside_usd']:.4f} set aside for unfinished requests"
    )
    for row in report["models"]:
        line = f"{row['id']}: {row['questions']} answers, ${row['spent_usd']:.4f}"
        if row["mean_output_tokens"] is not None:
            line += (
                f", {row['mean_output_tokens']:.0f} output tokens per answer, "
                f"about ${row['full_batch_run_usd']:.2f} for a full batch run"
            )
        print(line)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
