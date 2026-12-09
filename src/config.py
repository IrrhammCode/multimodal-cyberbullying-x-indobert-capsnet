"""Central configuration and hyperparameters for the multimodal pipeline."""

from __future__ import annotations

import os
import sys
from pathlib import Path

import torch

# Project directories
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
PROCESSED_DIR = DATA_DIR / "processed"
CACHE_DIR = DATA_DIR / "cache"
CACHE_PARTS_DIR = DATA_DIR / "cache_parts"
IMAGE_DIR = DATA_DIR / "images"
EMBEDDINGS_DIR = DATA_DIR / "embeddings"
SAVED_WEIGHTS_DIR = PROJECT_ROOT / "models" / "saved_weights"
CHECKPOINT_DIR = PROJECT_ROOT / "checkpoints"
RESULTS_DIR = PROJECT_ROOT / "results"

# External dataset location
DATASET_URL = (
    "https://drive.google.com/drive/folders/"
    "1CnLZGe6f_hcyNSgN_mWEpzEcDLKqRxBz?usp=sharing"
)

# Data partitioning (stratified 80:10:10 split)
TRAIN_RATIO = 0.80
VAL_RATIO = 0.10
TEST_RATIO = 0.10
RANDOM_SEED = 42

# Text modality configuration (IndoLEM Twitter-domain IndoBERT, Koto et al., 2020)
BERT_MODEL_NAME = "indolem/indobertweet-base-uncased"
BERT_HIDDEN_SIZE = 768
MAX_TEXT_LENGTH = 128
TFIDF_MAX_FEATURES = 5000
TFIDF_PROJ_DIM = 64
TFIDF_NGRAM_RANGE = (1, 2)
FASTTEXT_DIM = 300
FASTTEXT_MIN_N = 3
FASTTEXT_MAX_N = 6
FASTTEXT_TOPN = 5
FASTTEXT_MIN_SIMILARITY = 0.70
TEXT_CONCAT_DIM = BERT_HIDDEN_SIZE + TFIDF_PROJ_DIM + FASTTEXT_DIM  # 1,132-d

# Visual modality configuration
IMAGE_SIZE = 224
IMAGE_CHANNELS = 3
IMAGE_FEATURE_DIM = 2048
IMAGE_MEAN = (0.485, 0.456, 0.406)
IMAGE_STD = (0.229, 0.224, 0.225)
RESNET_FREEZE_BACKBONE = True

# Capsule Network configuration (Sabour et al., NeurIPS 2017; Sec. III.D)
NUM_PRIMARY_CAPSULES = 8
PRIMARY_CAPSULE_DIM = 16
NUM_DIGIT_CAPSULES = 10
DIGIT_CAPSULE_DIM = 16
ROUTING_ITERATIONS = 3
CAPSNET_OUTPUT_DIM = NUM_DIGIT_CAPSULES * DIGIT_CAPSULE_DIM

# Multimodal Decision Late Fusion configuration
DEFAULT_FUSION_WEIGHT = 0.80
DEFAULT_DECISION_THRESHOLD = 0.50

# Training defaults (paper protocol)
DEFAULT_BATCH_SIZE = 256
DEFAULT_LEARNING_RATE = 2.5e-4
DEFAULT_WEIGHT_DECAY = 1e-4
DEFAULT_DROPOUT = 0.30
DEFAULT_EPOCHS = 25
DEFAULT_PATIENCE = 5
NUM_CLASSES = 2

# Hardware defaults
NUM_WORKERS = 0 if sys.platform == "darwin" else min(4, os.cpu_count() or 1)
PIN_MEMORY = torch.cuda.is_available()

LABEL_MAP: dict[int, str] = {
    0: "non-cyberbullying",
    1: "cyberbullying",
}

FASTTEXT_CANDIDATES: tuple[Path, ...] = (
    EMBEDDINGS_DIR / "fasttext_cyberbullying_multidomain.kv",
    EMBEDDINGS_DIR / "fasttext_cyberbullying_multidomain.model",
    EMBEDDINGS_DIR / "fasttext_tweets_corpus.model",
    EMBEDDINGS_DIR / "fasttext_berita_corpus.model",
    EMBEDDINGS_DIR / "cc.id.300.bin",
)


def resolve_fasttext_path() -> Path:
    """Return the first existing FastText model artifact, or the default target path."""
    for candidate in FASTTEXT_CANDIDATES:
        if candidate.exists():
            return candidate
    return FASTTEXT_CANDIDATES[1]


def ensure_project_dirs() -> None:
    """Create local data and output directories on demand."""
    for directory in (
        RAW_DIR,
        PROCESSED_DIR,
        CACHE_DIR,
        IMAGE_DIR,
        EMBEDDINGS_DIR,
        SAVED_WEIGHTS_DIR,
        CHECKPOINT_DIR,
        RESULTS_DIR,
    ):
        directory.mkdir(parents=True, exist_ok=True)
