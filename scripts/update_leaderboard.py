#!/usr/bin/env python3
"""Regenerate dashboard projections and the website catalog from canonical results."""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--release-root", type=Path,
        default=PROJECT_ROOT / "data" / "releases" / "1.0.0",
    )
    parser.add_argument(
        "--output-dir", type=Path, default=PROJECT_ROOT / "web" / "data"
    )
    parser.add_argument("--models", nargs="*")
    args = parser.parse_args(argv)

    command = [
        sys.executable, str(PROJECT_ROOT / "scripts" / "generate_dashboard_data.py"),
        "--release-root", str(args.release_root),
        "--output-dir", str(args.output_dir),
    ]
    if args.models:
        command.extend(["--models", *args.models])
    subprocess.run(command, check=True)
    if args.output_dir.resolve() == (PROJECT_ROOT / "web" / "data").resolve():
        subprocess.run(
            [sys.executable, str(PROJECT_ROOT / "scripts" / "build_web_catalog.py")],
            check=True,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
