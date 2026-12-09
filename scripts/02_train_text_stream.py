"""Scenario 1: Text stream architecture ablations (M1 -> M2 -> M3) with McNemar tests."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import TensorDataset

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
from src.models import Model1IndoBERT, Model2IndoBERTTFIDF, Model3ProposedText
from src.trainer import TrainConfig, train_and_evaluate
from src.utils import (
    compute_balanced_class_weights,
    get_device,
    run_mcnemar_test,
    safe_torch_load,
)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Scenario 1 text ablation models.")
    parser.add_argument("--cache-dir", type=Path, default=CACHE_DIR)
    parser.add_argument("--out-dir", type=Path, default=RESULTS_DIR / "text_stream")
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    SAVED_WEIGHTS_DIR.mkdir(parents=True, exist_ok=True)
    device = get_device()

    labels = safe_torch_load(args.cache_dir / "labels.pt")
    indobert = safe_torch_load(args.cache_dir / "indobert_embeddings.pt")
    tfidf = safe_torch_load(args.cache_dir / "tfidf_features.pt")
    fasttext = safe_torch_load(args.cache_dir / "fasttext_features.pt")

    ds_train = TensorDataset(indobert["train"], tfidf["train"], fasttext["train"], labels["train"])
    ds_val = TensorDataset(indobert["val"], tfidf["val"], fasttext["val"], labels["val"])
    ds_test = TensorDataset(indobert["test"], tfidf["test"], fasttext["test"], labels["test"])
    class_weights = compute_balanced_class_weights(labels["train"], device)

    base_cfg = TrainConfig(
        epochs=DEFAULT_EPOCHS,
        batch_size=DEFAULT_BATCH_SIZE,
        lr=DEFAULT_LEARNING_RATE,
        optimizer="adam",
        weight_decay=DEFAULT_WEIGHT_DECAY,
        patience=DEFAULT_PATIENCE,
        seed=RANDOM_SEED,
    )

    experiment_plan = [
        ("M1: IndoBERT Baseline", Model1IndoBERT, base_cfg),
        ("M2: IndoBERT + TF-IDF", Model2IndoBERTTFIDF, base_cfg),
        ("M3: IndoBERT + TF-IDF + FastText", Model3ProposedText, base_cfg),
    ]

    runs = []
    for name, model_cls, cfg in experiment_plan:
        result = train_and_evaluate(
            model=model_cls(),
            train_dataset=ds_train,
            val_dataset=ds_val,
            test_dataset=ds_test,
            class_weights=class_weights,
            device=device,
            config=cfg,
            model_name=name,
        )
        runs.append(result)

    y_test = labels["test"].numpy()
    baseline_pred = runs[0]["test_pred"]
    summary_rows = []
    mcnemar_rows = []

    for idx, run in enumerate(runs):
        vs_base = "-"
        if idx > 0:
            mc = run_mcnemar_test(y_test, baseline_pred, run["test_pred"])
            vs_base = f"{mc['p_value']:.4f}"
            mcnemar_rows.append(
                {
                    "comparison": f"{runs[0]['model']} vs {run['model']}",
                    "b_curr_only": mc["b_curr_only"],
                    "c_prev_only": mc["c_prev_only"],
                    "statistic": mc["statistic"],
                    "p_value": mc["p_value"],
                    "significant": mc["significant"],
                }
            )

        summary_rows.append(
            {
                "model": run["model"],
                "val_acc": run["val"]["accuracy"],
                "test_acc": run["test"]["accuracy"],
                "test_precision": run["test"]["precision"],
                "test_recall": run["test"]["recall"],
                "test_macro_f1": run["test"]["macro_f1"],
                "mcnemar_p_vs_m1": vs_base,
                "TN": run["test"]["TN"],
                "FP": run["test"]["FP"],
                "FN": run["test"]["FN"],
                "TP": run["test"]["TP"],
                "runtime_s": run["runtime_sec"],
            }
        )

    df_summary = pd.DataFrame(summary_rows)
    df_summary.to_csv(args.out_dir / "text_models_summary.csv", index=False)
    pd.DataFrame(mcnemar_rows).to_csv(args.out_dir / "text_mcnemar_tests.csv", index=False)
    print("\n[RESULT] Scenario 1 Summary:")
    print(df_summary.to_string(index=False))

    # Select winner strictly on validation accuracy
    best_idx = int(df_summary["val_acc"].idxmax())
    best_run = runs[best_idx]
    if best_run["state_dict"] is not None:
        torch.save(best_run["state_dict"], SAVED_WEIGHTS_DIR / "m3_proposed_text.pt")

    np.savez(
        args.out_dir / "best_text_probs.npz",
        model_name=best_run["model"],
        prob_tr=best_run["prob_tr"],
        prob_va=best_run["prob_va"],
        prob_te=best_run["prob_te"],
        y_tr=labels["train"].numpy(),
        y_va=labels["val"].numpy(),
        y_te=y_test,
    )
    print(f"[OK] Winner selected on validation accuracy: {best_run['model']}")


if __name__ == "__main__":
    main()
