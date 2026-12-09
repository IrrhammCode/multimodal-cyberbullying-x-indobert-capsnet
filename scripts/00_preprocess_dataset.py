"""Step 00: Sanitize raw tweet text and normalize Indonesian slang."""

from __future__ import annotations

import argparse
import csv
import sys
import time
from pathlib import Path

from src.config import PROCESSED_DIR
from src.preprocessing import clean_text, normalize_slang


def preprocess_csv(input_path: Path, output_path: Path) -> None:
    """Read a CSV dataset, populate cleaned_text, and write the sanitized CSV."""
    if not input_path.exists():
        raise FileNotFoundError(f"Dataset file not found: {input_path}")

    t_start = time.time()
    with input_path.open("r", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        fieldnames = list(reader.fieldnames or [])
        rows = list(reader)

    if "cleaned_text" not in fieldnames:
        insert_idx = fieldnames.index("text") + 1 if "text" in fieldnames else len(fieldnames)
        fieldnames.insert(insert_idx, "cleaned_text")

    raw_lengths: list[int] = []
    clean_lengths: list[int] = []

    for idx, row in enumerate(rows, start=1):
        raw_text = row.get("text", "")
        sanitized = normalize_slang(clean_text(raw_text))
        row["cleaned_text"] = sanitized
        raw_lengths.append(len(raw_text))
        clean_lengths.append(len(sanitized))
        if idx % 10000 == 0 or idx == len(rows):
            print(f"[INFO] Processed {idx:,}/{len(rows):,} rows")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    avg_raw = sum(raw_lengths) / max(len(raw_lengths), 1)
    avg_clean = sum(clean_lengths) / max(len(clean_lengths), 1)
    reduction = ((avg_raw - avg_clean) / avg_raw * 100.0) if avg_raw > 0 else 0.0
    print(
        f"[OK] Saved {len(rows):,} sanitized rows to {output_path} in {time.time() - t_start:.2f}s "
        f"(avg length {avg_raw:.1f} -> {avg_clean:.1f} chars, -{reduction:.1f}%)"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Clean and normalize Indonesian tweet texts.")
    parser.add_argument(
        "--input",
        type=Path,
        default=PROCESSED_DIR / "dataset_final.csv",
        help="Path to raw/combined CSV containing a 'text' column.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Destination CSV path (defaults to overwriting --input in place).",
    )
    args = parser.parse_args()

    try:
        preprocess_csv(args.input, args.output or args.input)
    except FileNotFoundError as err:
        print(f"[ERROR] {err}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
