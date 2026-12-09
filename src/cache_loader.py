"""Validation and reconstruction helpers for pre-extracted feature caches."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import pandas as pd
import torch
from sklearn.feature_extraction.text import TfidfVectorizer

from src.config import (
    CACHE_DIR,
    CACHE_PARTS_DIR,
    PROCESSED_DIR,
    TFIDF_MAX_FEATURES,
    TFIDF_NGRAM_RANGE,
)
from src.utils import safe_torch_load

logger = logging.getLogger(__name__)

DEFAULT_SPLIT_SIZES: dict[str, int] = {
    "train": 48888,
    "val": 6111,
    "test": 6111,
}


def get_canonical_shapes(
    cache_dir: Path = CACHE_DIR,
    processed_dir: Path = PROCESSED_DIR,
) -> dict[str, int]:
    """Infer split sizes from cached labels, processed CSVs, or paper defaults."""
    labels_path = cache_dir / "labels.pt"
    if labels_path.exists():
        try:
            labels = safe_torch_load(labels_path, map_location="cpu")
            return {
                "train": len(labels["train"]),
                "val": len(labels["val"]),
                "test": len(labels["test"]),
            }
        except Exception:
            pass

    train_csv = processed_dir / "train.csv"
    if train_csv.exists():
        try:
            return {
                split: len(pd.read_csv(processed_dir / f"{split}.csv"))
                for split in ("train", "val", "test")
            }
        except Exception:
            pass

    return dict(DEFAULT_SPLIT_SIZES)


def _shapes_match(data: dict[str, Any], expected: dict[str, int]) -> bool:
    return all(len(data.get(split, [])) == expected[split] for split in ("train", "val", "test"))


def ensure_labels_cache(
    cache_dir: Path = CACHE_DIR,
    processed_dir: Path = PROCESSED_DIR,
) -> Path:
    """Validate or rebuild labels.pt from processed train/val/test CSV splits."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    labels_path = cache_dir / "labels.pt"
    expected = get_canonical_shapes(cache_dir=cache_dir, processed_dir=processed_dir)

    if labels_path.exists():
        try:
            existing = safe_torch_load(labels_path, map_location="cpu")
            if _shapes_match(existing, expected):
                return labels_path
        except Exception:
            pass

    payload = {}
    for split in ("train", "val", "test"):
        df = pd.read_csv(processed_dir / f"{split}.csv")
        payload[split] = torch.tensor(df["final_label"].values, dtype=torch.long)

    torch.save(payload, labels_path)
    logger.info("Rebuilt labels cache at %s", labels_path)
    return labels_path


def _ensure_part_cache(
    target_name: str,
    part_name: str,
    cache_dir: Path = CACHE_DIR,
    parts_dir: Path = CACHE_PARTS_DIR,
) -> Path:
    cache_dir.mkdir(parents=True, exist_ok=True)
    target_path = cache_dir / target_name
    part_path = parts_dir / part_name
    expected = get_canonical_shapes(cache_dir=cache_dir)

    if target_path.exists():
        try:
            existing = safe_torch_load(target_path, map_location="cpu")
            if _shapes_match(existing, expected):
                return target_path
        except Exception:
            pass

    if part_path.exists():
        part = safe_torch_load(part_path, map_location="cpu")
        reconstructed = {split: part[split].float() for split in ("train", "val", "test")}
        torch.save(reconstructed, target_path)
        logger.info("Reconstructed %s from %s", target_path, part_path)

    return target_path


def ensure_indobert_cache(
    cache_dir: Path = CACHE_DIR,
    parts_dir: Path = CACHE_PARTS_DIR,
) -> Path:
    """Validate or reconstruct indobert_embeddings.pt."""
    return _ensure_part_cache(
        "indobert_embeddings.pt",
        "indobert_canonical.pt",
        cache_dir=cache_dir,
        parts_dir=parts_dir,
    )


def ensure_fasttext_cache(
    cache_dir: Path = CACHE_DIR,
    parts_dir: Path = CACHE_PARTS_DIR,
) -> Path:
    """Validate or reconstruct fasttext_features.pt."""
    return _ensure_part_cache(
        "fasttext_features.pt",
        "fasttext_canonical.pt",
        cache_dir=cache_dir,
        parts_dir=parts_dir,
    )


def ensure_tfidf_cache(
    cache_dir: Path = CACHE_DIR,
    processed_dir: Path = PROCESSED_DIR,
) -> Path:
    """Validate or rebuild 5000-d TF-IDF features fit strictly on the training split."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    target_path = cache_dir / "tfidf_features.pt"
    expected = get_canonical_shapes(cache_dir=cache_dir, processed_dir=processed_dir)

    if target_path.exists():
        try:
            existing = safe_torch_load(target_path, map_location="cpu")
            if (
                _shapes_match(existing, expected)
                and existing.get("vocab_size") == TFIDF_MAX_FEATURES
            ):
                return target_path
        except Exception:
            pass

    dfs = {split: pd.read_csv(processed_dir / f"{split}.csv") for split in ("train", "val", "test")}
    vectorizer = TfidfVectorizer(
        max_features=TFIDF_MAX_FEATURES,
        ngram_range=TFIDF_NGRAM_RANGE,
        sublinear_tf=True,
        min_df=2,
    )
    x_tr = torch.from_numpy(
        vectorizer.fit_transform(dfs["train"]["cleaned_text"].fillna("")).toarray()
    ).float()
    x_va = torch.from_numpy(
        vectorizer.transform(dfs["val"]["cleaned_text"].fillna("")).toarray()
    ).float()
    x_te = torch.from_numpy(
        vectorizer.transform(dfs["test"]["cleaned_text"].fillna("")).toarray()
    ).float()

    torch.save(
        {"train": x_tr, "val": x_va, "test": x_te, "vocab_size": len(vectorizer.vocabulary_)},
        target_path,
    )
    logger.info("Rebuilt TF-IDF cache at %s", target_path)
    return target_path


def ensure_resnet_cache(
    cache_dir: Path = CACHE_DIR,
    parts_dir: Path = CACHE_PARTS_DIR,
) -> Path:
    """Validate or reconstruct resnet_embeddings.pt from split cache parts."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    target_path = cache_dir / "resnet_embeddings.pt"
    expected = get_canonical_shapes(cache_dir=cache_dir)

    if target_path.exists():
        try:
            existing = safe_torch_load(target_path, map_location="cpu")
            feats = existing.get("features", {})
            train_mask = existing.get("masks", {}).get("train", torch.tensor([0]))
            if train_mask.sum().item() > 0 and _shapes_match(feats, expected):
                return target_path
        except Exception:
            pass

    part_paths = [parts_dir / f"resnet_part{i}.pt" for i in (1, 2, 3)]
    if all(p.exists() for p in part_paths):
        p1, p2, p3 = (safe_torch_load(p, map_location="cpu") for p in part_paths)
        reconstructed = {
            "features": {
                "train": torch.cat([p1["train_a"].float(), p2["train_b"].float()], dim=0),
                "val": p3["val"].float(),
                "test": p3["test"].float(),
            },
            "masks": {
                "train": torch.cat([p1["mask_train_a"], p2["mask_train_b"]], dim=0),
                "val": p3["mask_val"],
                "test": p3["mask_test"],
            },
        }
        torch.save(reconstructed, target_path)
        logger.info("Reconstructed ResNet-50 cache at %s", target_path)

    return target_path


def ensure_all_caches(
    cache_dir: Path = CACHE_DIR,
    processed_dir: Path = PROCESSED_DIR,
    parts_dir: Path = CACHE_PARTS_DIR,
) -> None:
    """Validate or reconstruct all five feature caches."""
    ensure_labels_cache(cache_dir=cache_dir, processed_dir=processed_dir)
    ensure_indobert_cache(cache_dir=cache_dir, parts_dir=parts_dir)
    ensure_fasttext_cache(cache_dir=cache_dir, parts_dir=parts_dir)
    ensure_tfidf_cache(cache_dir=cache_dir, processed_dir=processed_dir)
    ensure_resnet_cache(cache_dir=cache_dir, parts_dir=parts_dir)
