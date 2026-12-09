"""Scenario 3: Decision Late Fusion weight calibration (w in [0.00, 1.00], step 0.05)."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from src.config import RESULTS_DIR
from src.models import DecisionLateFusion
from src.utils import compute_binary_metrics, run_mcnemar_test


def main() -> None:
    parser = argparse.ArgumentParser(description="Calibrate Decision Late Fusion weights.")
    parser.add_argument(
        "--text-probs",
        type=Path,
        default=RESULTS_DIR / "text_stream" / "best_text_probs.npz",
    )
    parser.add_argument(
        "--image-probs",
        type=Path,
        default=RESULTS_DIR / "image_stream" / "best_image_probs.npz",
    )
    parser.add_argument("--out-dir", type=Path, default=RESULTS_DIR / "late_fusion")
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    text_data = np.load(args.text_probs)
    img_data = np.load(args.image_probs)

    pt_tr, pt_va, pt_te = text_data["prob_tr"], text_data["prob_va"], text_data["prob_te"]
    pi_tr, pi_va, pi_te = img_data["prob_tr"], img_data["prob_va"], img_data["prob_te"]
    mask_tr, mask_va, mask_te = img_data["mask_tr"], img_data["mask_va"], img_data["mask_te"]
    y_va, y_te = text_data["y_va"], text_data["y_te"]

    weights = np.round(np.arange(0.0, 1.0001, 0.05), 2)
    scan_rows = []
    best_w = 0.80
    best_val_acc = -1.0
    best_bundle: dict[str, np.ndarray] = {}

    for w in weights:
        fusion = DecisionLateFusion(weight=float(w))
        p_va = fusion.predict_proba(pt_va, pi_va, mask_va)
        p_te = fusion.predict_proba(pt_te, pi_te, mask_te)
        pred_va = (p_va >= 0.50).astype(int)
        pred_te = (p_te >= 0.50).astype(int)

        m_va = compute_binary_metrics(y_va[: len(pred_va)], pred_va)
        m_te = compute_binary_metrics(y_te[: len(pred_te)], pred_te)

        marker = ""
        if float(m_va["accuracy"]) > best_val_acc:
            best_val_acc = float(m_va["accuracy"])
            best_w = float(w)
            best_bundle = {
                "prob_tr": fusion.predict_proba(pt_tr, pi_tr, mask_tr),
                "prob_va": p_va,
                "prob_te": p_te,
                "pred_te": pred_te,
            }
            marker = " [best]"

        scan_rows.append(
            {
                "w_text": float(w),
                "w_image": round(1.0 - float(w), 2),
                "val_acc": m_va["accuracy"],
                "val_macro_f1": m_va["macro_f1"],
                "test_acc": m_te["accuracy"],
                "test_precision": m_te["precision"],
                "test_recall": m_te["recall"],
                "test_macro_f1": m_te["macro_f1"],
                "TN": m_te["TN"],
                "FP": m_te["FP"],
                "FN": m_te["FN"],
                "TP": m_te["TP"],
            }
        )
        print(
            f"  w={w:.2f} | val_acc={m_va['accuracy']:.2f}% | "
            f"test_acc={m_te['accuracy']:.2f}% | test_macro_f1={m_te['macro_f1']:.2f}%{marker}"
        )

    df_scan = pd.DataFrame(scan_rows)
    df_scan.to_csv(args.out_dir / "late_fusion_weight_scan.csv", index=False)

    text_only_pred = (pt_te[: len(best_bundle["pred_te"])] >= 0.50).astype(int)
    y_eval = y_te[: len(best_bundle["pred_te"])]
    mc = run_mcnemar_test(y_eval, text_only_pred, best_bundle["pred_te"])

    np.savez(
        args.out_dir / "best_fused_probs.npz",
        best_w=best_w,
        prob_tr=best_bundle["prob_tr"],
        prob_va=best_bundle["prob_va"],
        prob_te=best_bundle["prob_te"],
        pred_te=best_bundle["pred_te"],
        y_te=y_eval,
    )
    print(
        f"\n[OK] Optimal weight w*={best_w:.2f} (val_acc={best_val_acc:.2f}%) | "
        f"McNemar vs text-only: b={mc['b_curr_only']}, c={mc['c_prev_only']}, "
        f"p={mc['p_value']:.6f} (significant={mc['significant']})"
    )


if __name__ == "__main__":
    main()
