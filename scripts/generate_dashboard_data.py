#!/usr/bin/env python3
"""Generate dashboard projections from canonical release results."""

import argparse
import json
import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from scripts.validate_results import _cell_status
from src.results.dashboard import generate_dashboard_file
from src.results.io import read_json


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--release-root",
        type=Path,
        default=PROJECT_ROOT / "data" / "releases" / "1.0.0",
    )
    parser.add_argument(
        "--output-dir", type=Path, default=PROJECT_ROOT / "web" / "data"
    )
    parser.add_argument("--models", nargs="*")
    parser.add_argument("--experiments", nargs="*")
    parser.add_argument(
        "--preview", action="store_true",
        help="Export results that fail the release checks, marked as previews",
    )
    args = parser.parse_args(argv)
    if args.preview and args.output_dir.resolve().is_relative_to(PROJECT_ROOT / "web"):
        parser.error("--preview needs an --output-dir outside web/")

    inputs = []
    for derived_path in sorted((args.release_root / "derived").glob("*/*.json")):
        derived = read_json(derived_path)
        metadata = derived["metadata"]
        model_id = metadata["model"]["id"]
        experiment_id = metadata["experiment"]["id"]
        if args.models and model_id not in args.models:
            continue
        if args.experiments and experiment_id not in args.experiments:
            continue
        run_id = metadata["run"]["id"]
        model_key = derived_path.parent.name
        raw_path = (
            args.release_root
            / "raw"
            / model_key
            / experiment_id
            / f"{run_id}.jsonl"
        )
        if not raw_path.is_file():
            print(f"Missing raw input {raw_path}", file=sys.stderr)
            return 1
        if not args.preview:
            cell = _cell_status(args.release_root, model_id, experiment_id)
            if cell["status"] != "PASS":
                print(
                    f"Rejected {derived_path}: {cell['status']} {cell['detail']}",
                    file=sys.stderr,
                )
                return 1
        inputs.append((raw_path, derived_path))

    # Every input has passed before the first public file is replaced.
    for raw_path, derived_path in inputs:
        # Projection validates the pair and reproduces the aggregate from raw trials.
        try:
            print(generate_dashboard_file(
                raw_path, derived_path, args.output_dir, preview=args.preview
            ))
        except ValueError as error:
            print(f"Rejected {derived_path}: {error}", file=sys.stderr)
            return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
