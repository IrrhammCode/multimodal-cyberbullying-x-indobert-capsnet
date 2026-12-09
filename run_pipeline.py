#!/usr/bin/env python3
"""End-to-end experiment runner for Scenarios 1 through 4."""

from __future__ import annotations

import argparse
import subprocess
import sys
import time
from pathlib import Path

from src.config import PROJECT_ROOT

STAGES: list[tuple[str, str]] = [
    ("preprocess", "scripts/00_preprocess_dataset.py"),
    ("cache", "scripts/01_cache_features.py"),
    ("text", "scripts/02_train_text_stream.py"),
    ("image", "scripts/03_train_image_stream.py"),
    ("fusion", "scripts/04_eval_late_fusion.py"),
    ("optimize", "scripts/05_benchmark_optimizers.py"),
]


def run_stage(name: str, script_rel: str) -> None:
    """Execute a pipeline stage script as a subprocess."""
    script_path = Path(PROJECT_ROOT) / script_rel
    if not script_path.exists():
        raise FileNotFoundError(f"Pipeline script not found: {script_path}")

    print(f"\n[STAGE] {name}: {script_rel}")
    t0 = time.time()
    result = subprocess.run([sys.executable, str(script_path)], cwd=PROJECT_ROOT, check=False)
    elapsed = time.time() - t0
    if result.returncode != 0:
        raise RuntimeError(f"Stage '{name}' failed with exit code {result.returncode}")
    print(f"[OK] Stage '{name}' completed in {elapsed:.1f}s")


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the multimodal cyberbullying experiment pipeline.")
    parser.add_argument(
        "--skip-preprocess",
        action="store_true",
        help="Skip raw CSV text cleaning.",
    )
    parser.add_argument(
        "--skip-cache",
        action="store_true",
        help="Skip backbone feature extraction (use existing data/cache/*.pt).",
    )
    parser.add_argument(
        "--only",
        choices=[name for name, _ in STAGES],
        default=None,
        help="Run a single pipeline stage.",
    )
    args = parser.parse_args()

    t_total = time.time()
    for name, script_rel in STAGES:
        if args.only and name != args.only:
            continue
        if name == "preprocess" and args.skip_preprocess:
            continue
        if name == "cache" and args.skip_cache:
            continue
        run_stage(name, script_rel)

    print(f"\n[OK] Pipeline finished in {(time.time() - t_total) / 60.0:.2f} minutes.")


if __name__ == "__main__":
    main()
