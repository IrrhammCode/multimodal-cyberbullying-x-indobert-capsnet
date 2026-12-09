"""Scenario 2: Visual stream evaluation (V1 ResNet-50 vs V2 ResNet-50 + CapsNet)."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.preprocessing import StandardScaler
from torch.utils.data import TensorDataset

from src.cache_loader import ensure_resnet_cache
from src.config import (
    CACHE_DIR,
    DEFAULT_BATCH_SIZE,
    DEFAULT_EPOCHS,
    DEFAULT_LEARNING_RATE,
    DEFAULT_PATIENCE,
    DEFAULT_WEIGHT_DECAY,
    RANDOM_SEED,
    RESULTS_DIR,
    SAVED_WEIGHTS_DIR,
)
from src.models import ModelV1ResNet, ModelV2ResNetCapsNet
from src.trainer import TrainConfig, train_and_evaluate
from src.utils import (
    compute_balanced_class_weights,
    get_device,
    run_mcnemar_test,
    safe_torch_load,
)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Scenario 2 visual stream models.")
    parser.add_argument("--cache-dir", type=Path, default=CACHE_DIR)
    parser.add_argument("--out-dir", type=Path, default=RESULTS_DIR / "image_stream")
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    SAVED_WEIGHTS_DIR.mkdir(parents=True, exist_ok=True)
    device = get_device()

    ensure_resnet_cache(cache_dir=args.cache_dir)
    labels = safe_torch_load(args.cache_dir / "labels.pt")
    resnet_cache = safe_torch_load(args.cache_dir / "resnet_embeddings.pt")

    feats = resnet_cache["features"]
    masks = resnet_cache["masks"]

    # Fit standardization strictly on training features
    scaler = StandardScaler()
    x_tr = torch.from_numpy(scaler.fit_transform(feats["train"].numpy())).float()
    x_va = torch.from_numpy(scaler.transform(feats["val"].numpy())).float()
    x_te = torch.from_numpy(scaler.transform(feats["test"].numpy())).float()

    torch.save(
        {
            "mean": torch.tensor(scaler.mean_, dtype=torch.float32),
            "scale": torch.tensor(scaler.scale_, dtype=torch.float32),
        },
        SAVED_WEIGHTS_DIR / "image_scaler.pt",
    )

    y_tr, y_va, y_te = labels["train"], labels["val"], labels["test"]
    ds_train = TensorDataset(x_tr, y_tr)
    ds_val = TensorDataset(x_va, y_va)
    ds_test = TensorDataset(x_te, y_te)
    class_weights = compute_balanced_class_weights(y_tr, device)

    cfg = TrainConfig(
        epochs=DEFAULT_EPOCHS,
        batch_size=DEFAULT_BATCH_SIZE,
        lr=DEFAULT_LEARNING_RATE,
        optimizer="adam",
        weight_decay=DEFAULT_WEIGHT_DECAY,
        patience=DEFAULT_PATIENCE,
        seed=RANDOM_SEED,
    )

    res_v1 = train_and_evaluate(
        ModelV1ResNet(), ds_train, ds_val, ds_test, class_weights, device, cfg, "V1: ResNet-50"
    )
    res_v2 = train_and_evaluate(
        ModelV2ResNetCapsNet(),
        ds_train,
        ds_val,
        ds_test,
        class_weights,
        device,
        cfg,
        "V2: ResNet-50 + CapsNet",
    )

    mc = run_mcnemar_test(y_te.numpy(), res_v1["test_pred"], res_v2["test_pred"])
    df_summary = pd.DataFrame(
        [
            {
                "model": res_v1["model"],
                "val_acc": res_v1["val"]["accuracy"],
                "test_acc": res_v1["test"]["accuracy"],
                "test_precision": res_v1["test"]["precision"],
                "test_recall": res_v1["test"]["recall"],
                "test_macro_f1": res_v1["test"]["macro_f1"],
                "mcnemar_p_vs_v1": "-",
                "TN": res_v1["test"]["TN"],
                "FP": res_v1["test"]["FP"],
                "FN": res_v1["test"]["FN"],
                "TP": res_v1["test"]["TP"],
            },
            {
                "model": res_v2["model"],
                "val_acc": res_v2["val"]["accuracy"],
                "test_acc": res_v2["test"]["accuracy"],
                "test_precision": res_v2["test"]["precision"],
                "test_recall": res_v2["test"]["recall"],
                "test_macro_f1": res_v2["test"]["macro_f1"],
                "mcnemar_p_vs_v1": f"{mc['p_value']:.4f}",
                "TN": res_v2["test"]["TN"],
                "FP": res_v2["test"]["FP"],
                "FN": res_v2["test"]["FN"],
                "TP": res_v2["test"]["TP"],
            },
        ]
    )
    df_summary.to_csv(args.out_dir / "image_models_summary.csv", index=False)
    print("\n[RESULT] Scenario 2 Summary:")
    print(df_summary.to_string(index=False))

    if res_v2["state_dict"] is not None:
        torch.save(res_v2["state_dict"], SAVED_WEIGHTS_DIR / "v2_proposed_resnet_capsnet.pt")

    np.savez(
        args.out_dir / "best_image_probs.npz",
        model_name=res_v2["model"],
        prob_tr=res_v2["prob_tr"],
        prob_va=res_v2["prob_va"],
        prob_te=res_v2["prob_te"],
        mask_tr=masks["train"].numpy(),
        mask_va=masks["val"].numpy(),
        mask_te=masks["test"].numpy(),
    )
    print(
        f"[OK] Visual CapsNet McNemar vs V1: b={mc['b_curr_only']}, "
        f"c={mc['c_prev_only']}, p={mc['p_value']:.6f}"
    )


if __name__ == "__main__":
    main()
