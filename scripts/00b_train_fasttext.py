"""Step 00b: Train 300-d FastText subword embeddings (3 <= n <= 6) on corpus splits."""

from __future__ import annotations

import argparse
import os
import time
from pathlib import Path

import pandas as pd
from gensim.models import FastText

from src.config import (
    EMBEDDINGS_DIR,
    FASTTEXT_DIM,
    FASTTEXT_MAX_N,
    FASTTEXT_MIN_N,
    PROCESSED_DIR,
    RANDOM_SEED,
)


def load_sentences(csv_path: Path, text_column: str = "cleaned_text") -> list[list[str]]:
    """Load tokenized non-empty sentences from a preprocessed CSV file."""
    df = pd.read_csv(csv_path)
    if text_column not in df.columns:
        raise KeyError(f"Column '{text_column}' not found in {csv_path}")
    return [tokens for text in df[text_column].fillna("").astype(str) if (tokens := text.split())]


def train_fasttext_corpus(
    corpus_paths: list[Path],
    output_path: Path,
    vector_size: int = FASTTEXT_DIM,
    min_n: int = FASTTEXT_MIN_N,
    max_n: int = FASTTEXT_MAX_N,
    epochs: int = 10,
    seed: int = RANDOM_SEED,
) -> FastText:
    """Train a skip-gram FastText model on one or more preprocessed corpora."""
    sentences: list[list[str]] = []
    for path in corpus_paths:
        loaded = load_sentences(path)
        print(f"[INFO] Loaded {len(loaded):,} documents from {path}")
        sentences.extend(loaded)

    total_tokens = sum(len(s) for s in sentences)
    print(
        f"[INFO] Training FastText (dim={vector_size}, char_ngrams=[{min_n},{max_n}], "
        f"docs={len(sentences):,}, tokens={total_tokens:,})"
    )
    t0 = time.time()
    model = FastText(
        sentences=sentences,
        vector_size=vector_size,
        window=5,
        min_count=2,
        min_n=min_n,
        max_n=max_n,
        sg=1,
        workers=max(1, (os.cpu_count() or 2) - 1),
        epochs=epochs,
        seed=seed,
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    model.save(str(output_path))
    print(
        f"[OK] Saved FastText model to {output_path} in {time.time() - t0:.1f}s "
        f"(vocab={len(model.wv):,})"
    )
    return model


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Train 300-d FastText subword embeddings (Table II corpora)."
    )
    parser.add_argument(
        "--corpus",
        nargs="+",
        type=Path,
        default=[PROCESSED_DIR / "train.csv"],
        help="One or more preprocessed CSV files (strictly train-only for tweets).",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=EMBEDDINGS_DIR / "fasttext_tweets_corpus.model",
        help="Output path for the trained Gensim FastText model.",
    )
    parser.add_argument("--epochs", type=int, default=10)
    args = parser.parse_args()

    train_fasttext_corpus(
        corpus_paths=args.corpus,
        output_path=args.output,
        epochs=args.epochs,
    )


if __name__ == "__main__":
    main()
