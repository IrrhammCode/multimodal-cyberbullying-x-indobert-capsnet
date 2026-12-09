"""Shared utilities for determinism, safe checkpoint I/O, metrics, and statistics."""

from __future__ import annotations

import os
import random
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.utils.class_weight import compute_class_weight
from statsmodels.stats.contingency_tables import mcnemar


def get_device() -> torch.device:
    """Select the best available compute device (CUDA, Apple MPS, or CPU)."""
    if torch.cuda.is_available():
        return torch.device("cuda")
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def seed_everything(seed: int = 42) -> None:
    """Fix random seeds across Python, NumPy, and PyTorch for reproducible runs."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    try:
        torch.use_deterministic_algorithms(True, warn_only=True)
    except RuntimeError:
        pass
    os.environ["PYTHONHASHSEED"] = str(seed)
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")


def safe_torch_load(
    path: str | Path,
    map_location: str | torch.device = "cpu",
) -> Any:
    """Load PyTorch tensor/state_dict checkpoints with weights_only=True."""
    return torch.load(path, map_location=map_location, weights_only=True)


def compute_balanced_class_weights(
    labels: np.ndarray | torch.Tensor,
    device: torch.device,
) -> torch.Tensor:
    """Compute inverse-frequency balanced class weights for binary CrossEntropyLoss."""
    y_np = labels.detach().cpu().numpy() if isinstance(labels, torch.Tensor) else np.asarray(labels)
    weights = compute_class_weight("balanced", classes=np.array([0, 1]), y=y_np)
    return torch.tensor(weights, dtype=torch.float32, device=device)


def compute_binary_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
) -> dict[str, float | int]:
    """Compute binary classification metrics including Macro-F1 and confusion counts."""
    y_true = np.asarray(y_true).astype(int)
    y_pred = np.asarray(y_pred).astype(int)
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    tn, fp, fn, tp = cm.ravel()

    return {
        "accuracy": round(float(accuracy_score(y_true, y_pred) * 100.0), 2),
        "precision": round(float(precision_score(y_true, y_pred, zero_division=0) * 100.0), 2),
        "recall": round(float(recall_score(y_true, y_pred, zero_division=0) * 100.0), 2),
        "macro_f1": round(
            float(f1_score(y_true, y_pred, average="macro", zero_division=0) * 100.0), 2
        ),
        "binary_f1": round(float(f1_score(y_true, y_pred, zero_division=0) * 100.0), 2),
        "TN": int(tn),
        "FP": int(fp),
        "FN": int(fn),
        "TP": int(tp),
    }


def run_mcnemar_test(
    y_true: np.ndarray,
    pred_prev: np.ndarray,
    pred_curr: np.ndarray,
    exact: bool | None = None,
) -> dict[str, float | int | bool]:
    """Run paired McNemar significance test between a baseline and candidate model."""
    y_true = np.asarray(y_true).astype(int)
    prev_ok = np.asarray(pred_prev).astype(int) == y_true
    curr_ok = np.asarray(pred_curr).astype(int) == y_true

    both_correct = int(np.sum(prev_ok & curr_ok))
    only_prev = int(np.sum(prev_ok & ~curr_ok))  # c in paper Table IX
    only_curr = int(np.sum(~prev_ok & curr_ok))  # b in paper Table IX
    both_wrong = int(np.sum(~prev_ok & ~curr_ok))

    discordant = only_curr + only_prev
    use_exact = (discordant < 25) if exact is None else exact
    table = [[both_correct, only_prev], [only_curr, both_wrong]]
    result = mcnemar(table, exact=use_exact, correction=not use_exact)

    p_value = float(result.pvalue)
    return {
        "b_curr_only": only_curr,
        "c_prev_only": only_prev,
        "statistic": round(float(result.statistic), 4),
        "p_value": round(p_value, 6),
        "significant": bool(p_value < 0.05),
    }


def build_optimizer(
    name: str,
    model: nn.Module,
    lr: float,
    weight_decay: float = 1e-4,
) -> torch.optim.Optimizer:
    """Instantiate one of the benchmarked PyTorch optimizers."""
    key = name.strip().lower()
    params = model.parameters()

    if key == "adam":
        return torch.optim.Adam(params, lr=lr, weight_decay=weight_decay)
    if key == "adamw":
        return torch.optim.AdamW(params, lr=lr, weight_decay=weight_decay)
    if key == "nadam":
        return torch.optim.NAdam(params, lr=lr, weight_decay=weight_decay)
    if key == "adamax":
        return torch.optim.Adamax(params, lr=lr, weight_decay=weight_decay)
    if key == "adagrad":
        return torch.optim.Adagrad(params, lr=lr, weight_decay=weight_decay)
    if key == "adadelta":
        return torch.optim.Adadelta(params, lr=lr, weight_decay=weight_decay)
    if key == "sgd":
        return torch.optim.SGD(params, lr=lr, momentum=0.9, weight_decay=weight_decay)
    if key == "rmsprop":
        return torch.optim.RMSprop(params, lr=lr, alpha=0.99, weight_decay=weight_decay)

    raise ValueError(f"Unsupported optimizer: {name}")
