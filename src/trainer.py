"""Reusable training and evaluation engine for cached-feature classification heads."""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

from src.utils import build_optimizer, compute_binary_metrics, seed_everything


@dataclass
class TrainConfig:
    """Training hyperparameters for cached-feature classifiers."""

    epochs: int = 25
    batch_size: int = 256
    lr: float = 1e-3
    optimizer: str = "adamw"
    weight_decay: float = 1e-4
    patience: int = 5
    seed: int = 42


def predict_loader_proba(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
) -> np.ndarray:
    """Run forward inference over a DataLoader whose final tuple element is the label."""
    model.eval()
    probs: list[np.ndarray] = []
    with torch.no_grad():
        for batch in loader:
            inputs = [tensor.to(device) for tensor in batch[:-1]]
            logits = model(*inputs)
            pos_probs = F.softmax(logits, dim=1)[:, 1].cpu().numpy()
            probs.append(pos_probs)
    return np.concatenate(probs, axis=0)


def train_and_evaluate(
    model: nn.Module,
    train_dataset: TensorDataset,
    val_dataset: TensorDataset,
    test_dataset: TensorDataset,
    class_weights: torch.Tensor,
    device: torch.device,
    config: TrainConfig,
    model_name: str = "Model",
    verbose: bool = True,
) -> dict[str, Any]:
    """Train a classifier with early stopping on validation accuracy and return metrics."""
    seed_everything(config.seed)
    generator = torch.Generator().manual_seed(config.seed)
    t_start = time.time()

    model = model.to(device)
    optimizer = build_optimizer(
        config.optimizer,
        model,
        lr=config.lr,
        weight_decay=config.weight_decay,
    )
    criterion = nn.CrossEntropyLoss(weight=class_weights.to(device))

    train_loader = DataLoader(
        train_dataset,
        batch_size=config.batch_size,
        shuffle=True,
        generator=generator,
    )
    train_eval_loader = DataLoader(train_dataset, batch_size=config.batch_size, shuffle=False)
    val_loader = DataLoader(val_dataset, batch_size=config.batch_size, shuffle=False)
    test_loader = DataLoader(test_dataset, batch_size=config.batch_size, shuffle=False)

    y_val = val_dataset.tensors[-1].cpu().numpy()
    y_test = test_dataset.tensors[-1].cpu().numpy()

    best_val_acc = -1.0
    best_epoch = 0
    best_state: dict[str, torch.Tensor] | None = None
    patience_counter = 0

    if verbose:
        print(
            f"[INFO] Training {model_name} "
            f"(opt={config.optimizer}, lr={config.lr:.2e}, bs={config.batch_size}, seed={config.seed})"
        )

    for epoch in range(1, config.epochs + 1):
        model.train()
        running_loss = 0.0
        total_samples = 0

        for batch in train_loader:
            inputs = [tensor.to(device) for tensor in batch[:-1]]
            targets = batch[-1].to(device)

            optimizer.zero_grad()
            logits = model(*inputs)
            loss = criterion(logits, targets)
            loss.backward()
            optimizer.step()

            batch_len = targets.size(0)
            running_loss += loss.item() * batch_len
            total_samples += batch_len

        val_probs = predict_loader_proba(model, val_loader, device)
        val_preds = (val_probs >= 0.5).astype(int)
        val_metrics = compute_binary_metrics(y_val, val_preds)

        marker = ""
        if float(val_metrics["accuracy"]) > best_val_acc:
            best_val_acc = float(val_metrics["accuracy"])
            best_epoch = epoch
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            patience_counter = 0
            marker = " [best]"
        else:
            patience_counter += 1

        if verbose:
            avg_loss = running_loss / max(total_samples, 1)
            print(
                f"  Epoch {epoch:2d}/{config.epochs} | "
                f"loss={avg_loss:.4f} | "
                f"val_acc={val_metrics['accuracy']:.2f}% | "
                f"val_macro_f1={val_metrics['macro_f1']:.2f}%{marker}"
            )

        if patience_counter >= config.patience:
            if verbose:
                print(f"  Early stopping at epoch {epoch} (patience={config.patience})")
            break

    if best_state is not None:
        model.load_state_dict(best_state)

    prob_tr = predict_loader_proba(model, train_eval_loader, device)
    prob_va = predict_loader_proba(model, val_loader, device)
    prob_te = predict_loader_proba(model, test_loader, device)

    pred_va = (prob_va >= 0.5).astype(int)
    pred_te = (prob_te >= 0.5).astype(int)

    val_summary = compute_binary_metrics(y_val, pred_va)
    test_summary = compute_binary_metrics(y_test, pred_te)
    runtime_sec = round(time.time() - t_start, 2)

    if verbose:
        print(
            f"[OK] {model_name} finished in {runtime_sec}s | "
            f"val_acc={val_summary['accuracy']:.2f}% | "
            f"test_acc={test_summary['accuracy']:.2f}% | "
            f"test_macro_f1={test_summary['macro_f1']:.2f}%"
        )

    return {
        "model": model_name,
        "best_epoch": best_epoch,
        "runtime_sec": runtime_sec,
        "val": val_summary,
        "test": test_summary,
        "test_pred": pred_te,
        "prob_tr": prob_tr,
        "prob_va": prob_va,
        "prob_te": prob_te,
        "state_dict": best_state,
    }
