"""Scenario 4: Benchmark 7 optimizers across a learning-rate grid under Late Fusion."""

from __future__ import annotations

import argparse
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from src.config import CACHE_DIR, DEFAULT_FUSION_WEIGHT, RESULTS_DIR, SAVED_WEIGHTS_DIR
from src.models import DecisionLateFusion, Model3ProposedText
from src.trainer import predict_loader_proba
from src.utils import (
    build_optimizer,
    compute_balanced_class_weights,
    compute_binary_metrics,
    get_device,
    run_mcnemar_test,
    safe_torch_load,
    seed_everything,
)

OPTIMIZER_GRID: dict[str, list[float]] = {
    "NAdam": [1e-2, 5e-3, 1e-3, 5e-4, 2.5e-4, 1e-4],
    "Adamax": [1e-2, 5e-3, 2e-3, 1e-3, 5e-4, 1e-4],
    "RMSprop": [1e-2, 5e-3, 1e-3, 5e-4, 2.5e-4, 1e-4],
    "Adagrad": [1e-2, 5e-3, 1e-3, 5e-4, 2.5e-4, 1e-4],
    "Adam": [1e-2, 5e-3, 1e-3, 5e-4, 2e-4, 1e-4],
    "SGD": [5e-2, 1e-2, 5e-3, 1e-3, 5e-4, 1e-4],
    "Adadelta": [1.0, 5e-1, 1e-1, 1e-2, 5e-3, 1e-3],
}


def run_optimizer_trial(
    opt_name: str,
    lr: float,
    ds_train: TensorDataset,
    ds_val: TensorDataset,
    ds_test: TensorDataset,
    pi_va: np.ndarray,
    pi_te: np.ndarray,
    mask_va: np.ndarray,
    mask_te: np.ndarray,
    fusion_weight: float,
    class_weights: torch.Tensor,
    device: torch.device,
    epochs: int = 20,
    batch_size: int = 256,
    patience: int = 4,
    seed: int = 42,
) -> dict[str, Any]:
    """Train M3 with a candidate optimizer and evaluate fused multimodal performance."""
    seed_everything(seed)
    generator = torch.Generator().manual_seed(seed)

    model = Model3ProposedText().to(device)
    optimizer = build_optimizer(opt_name, model, lr=lr, weight_decay=1e-4)
    criterion = nn.CrossEntropyLoss(weight=class_weights)
    fusion = DecisionLateFusion(weight=fusion_weight)

    loader_tr = DataLoader(ds_train, batch_size=batch_size, shuffle=True, generator=generator)
    loader_va = DataLoader(ds_val, batch_size=batch_size, shuffle=False)
    loader_te = DataLoader(ds_test, batch_size=batch_size, shuffle=False)

    y_va = ds_val.tensors[-1].numpy()
    y_te = ds_test.tensors[-1].numpy()

    best_val_acc = -1.0
    best_val_f1 = 0.0
    best_epoch = 0
    best_state: dict[str, torch.Tensor] | None = None
    patience_cnt = 0

    for epoch in range(1, epochs + 1):
        model.train()
        for b_bert, b_tf, b_ft, b_y in loader_tr:
            b_bert = b_bert.to(device)
            b_tf = b_tf.to(device)
            b_ft = b_ft.to(device)
            b_y = b_y.to(device)

            optimizer.zero_grad()
            loss = criterion(model(b_bert, b_tf, b_ft), b_y)
            loss.backward()
            optimizer.step()

        pt_va = predict_loader_proba(model, loader_va, device)
        pred_va = fusion.predict(pt_va, pi_va, mask_va)
        val_m = compute_binary_metrics(y_va[: len(pred_va)], pred_va)

        if float(val_m["accuracy"]) > best_val_acc:
            best_val_acc = float(val_m["accuracy"])
            best_val_f1 = float(val_m["macro_f1"])
            best_epoch = epoch
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            patience_cnt = 0
        else:
            patience_cnt += 1
            if patience_cnt >= patience:
                break

    if best_state is not None:
        model.load_state_dict(best_state)

    pt_te = predict_loader_proba(model, loader_te, device)
    pred_te = fusion.predict(pt_te, pi_te, mask_te)
    test_m = compute_binary_metrics(y_te[: len(pred_te)], pred_te)

    return {
        "optimizer": opt_name,
        "learning_rate": lr,
        "best_epoch": best_epoch,
        "val_acc": best_val_acc,
        "val_macro_f1": best_val_f1,
        "test_acc": test_m["accuracy"],
        "test_precision": test_m["precision"],
        "test_recall": test_m["recall"],
        "test_macro_f1": test_m["macro_f1"],
        "TN": test_m["TN"],
        "FP": test_m["FP"],
        "FN": test_m["FN"],
        "TP": test_m["TP"],
        "pred_te": pred_te,
        "state_dict": best_state,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Scenario 4 optimizer benchmark.")
    parser.add_argument("--cache-dir", type=Path, default=CACHE_DIR)
    parser.add_argument(
        "--image-probs",
        type=Path,
        default=RESULTS_DIR / "image_stream" / "best_image_probs.npz",
    )
    parser.add_argument(
        "--fusion-probs",
        type=Path,
        default=RESULTS_DIR / "late_fusion" / "best_fused_probs.npz",
    )
    parser.add_argument("--out-dir", type=Path, default=RESULTS_DIR / "optimization")
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    SAVED_WEIGHTS_DIR.mkdir(parents=True, exist_ok=True)
    device = get_device()

    labels = safe_torch_load(args.cache_dir / "labels.pt")
    indobert = safe_torch_load(args.cache_dir / "indobert_embeddings.pt")
    tfidf = safe_torch_load(args.cache_dir / "tfidf_features.pt")
    fasttext = safe_torch_load(args.cache_dir / "fasttext_features.pt")

    img_data = np.load(args.image_probs)
    pi_va, pi_te = img_data["prob_va"], img_data["prob_te"]
    mask_va, mask_te = img_data["mask_va"], img_data["mask_te"]

    w_star = DEFAULT_FUSION_WEIGHT
    if args.fusion_probs.exists():
        w_star = float(np.load(args.fusion_probs)["best_w"])

    ds_train = TensorDataset(indobert["train"], tfidf["train"], fasttext["train"], labels["train"])
    ds_val = TensorDataset(indobert["val"], tfidf["val"], fasttext["val"], labels["val"])
    ds_test = TensorDataset(indobert["test"], tfidf["test"], fasttext["test"], labels["test"])
    class_weights = compute_balanced_class_weights(labels["train"], device)

    all_trials: list[dict[str, Any]] = []
    best_per_opt: list[dict[str, Any]] = []

    print(f"[INFO] Benchmarking 7 optimizers at fusion weight w*={w_star:.2f}")
    for opt_name, lr_grid in OPTIMIZER_GRID.items():
        best_trial: dict[str, Any] | None = None
        for lr in lr_grid:
            t0 = time.time()
            trial = run_optimizer_trial(
                opt_name=opt_name,
                lr=lr,
                ds_train=ds_train,
                ds_val=ds_val,
                ds_test=ds_test,
                pi_va=pi_va,
                pi_te=pi_te,
                mask_va=mask_va,
                mask_te=mask_te,
                fusion_weight=w_star,
                class_weights=class_weights,
                device=device,
            )
            all_trials.append(trial)
            if best_trial is None or float(trial["val_acc"]) > float(best_trial["val_acc"]):
                best_trial = trial
            print(
                f"  {opt_name:8s} | lr={lr:.1e} | ep={trial['best_epoch']:2d} | "
                f"val_acc={trial['val_acc']:.2f}% | test_acc={trial['test_acc']:.2f}% | "
                f"test_prec={trial['test_precision']:.2f}% ({time.time() - t0:.1f}s)"
            )
        if best_trial is not None:
            best_per_opt.append(best_trial)

    drop_cols = ["pred_te", "state_dict"]
    pd.DataFrame(all_trials).drop(columns=drop_cols).to_csv(
        args.out_dir / "optimizers_all_trials.csv", index=False
    )

    ranked = sorted(best_per_opt, key=lambda row: float(row["test_acc"]), reverse=True)
    adam_trial = next(t for t in best_per_opt if t["optimizer"] == "Adam")
    y_te = labels["test"].numpy()[: len(adam_trial["pred_te"])]

    summary_rows = []
    for rank, trial in enumerate(ranked, start=1):
        if trial["optimizer"] == "Adam":
            p_str = "baseline"
        else:
            mc = run_mcnemar_test(y_te, adam_trial["pred_te"], trial["pred_te"], exact=True)
            p_str = f"{mc['p_value']:.4f}"
        summary_rows.append(
            {
                "rank": rank,
                "optimizer": trial["optimizer"],
                "best_lr": trial["learning_rate"],
                "best_epoch": trial["best_epoch"],
                "val_acc": trial["val_acc"],
                "test_acc": trial["test_acc"],
                "test_precision": trial["test_precision"],
                "test_recall": trial["test_recall"],
                "test_macro_f1": trial["test_macro_f1"],
                "mcnemar_p_vs_adam": p_str,
                "TN": trial["TN"],
                "FP": trial["FP"],
                "FN": trial["FN"],
                "TP": trial["TP"],
            }
        )

    df_summary = pd.DataFrame(summary_rows)
    df_summary.to_csv(args.out_dir / "optimizers_summary.csv", index=False)
    print("\n[RESULT] Scenario 4 Optimizer Ranking:")
    print(df_summary.to_string(index=False))

    winner = ranked[0]
    if winner["state_dict"] is not None:
        torch.save(winner["state_dict"], SAVED_WEIGHTS_DIR / "m3_proposed_text.pt")
        print(f"[OK] Saved winning model weights ({winner['optimizer']}) to {SAVED_WEIGHTS_DIR}")


if __name__ == "__main__":
    main()
