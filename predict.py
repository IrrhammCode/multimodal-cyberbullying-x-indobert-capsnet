#!/usr/bin/env python3
"""Command-line inference interface for multimodal cyberbullying detection.

Runs the published IEEE COMNETSAT 2026 framework:
  - Text stream  : M3 (IndoBERT + TF-IDF 5000-d + FastText 300-d)
  - Visual stream: V2 (ResNet-50 + Visual CapsNet)
  - Fusion       : Decision Late Fusion (w* = 0.80) with missing-image fallback
"""

from __future__ import annotations

import argparse
import json
import pickle
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from src.config import (
    BERT_MODEL_NAME,
    DEFAULT_DECISION_THRESHOLD,
    DEFAULT_FUSION_WEIGHT,
    FASTTEXT_DIM,
    IMAGE_MEAN,
    IMAGE_SIZE,
    IMAGE_STD,
    MAX_TEXT_LENGTH,
    SAVED_WEIGHTS_DIR,
    resolve_fasttext_path,
)
from src.models import DecisionLateFusion, Model3ProposedText, ModelV2ResNetCapsNet
from src.preprocessing import FastTextExpander, preprocess_text
from src.utils import get_device, safe_torch_load


def _mean_pool(last_hidden_state: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
    mask = attention_mask.unsqueeze(-1).expand(last_hidden_state.size()).float()
    summed = torch.sum(last_hidden_state * mask, dim=1)
    denom = torch.clamp(mask.sum(dim=1), min=1e-9)
    return summed / denom


class MultimodalCyberbullyingDetector:
    """End-to-end multimodal inference engine with adaptive text-only fallback."""

    def __init__(
        self,
        weights_dir: Path = SAVED_WEIGHTS_DIR,
        fasttext_path: Path | None = None,
        fusion_weight: float = DEFAULT_FUSION_WEIGHT,
        threshold: float = DEFAULT_DECISION_THRESHOLD,
        device: torch.device | None = None,
        verbose: bool = True,
    ) -> None:
        self.device = device or get_device()
        self.weights_dir = Path(weights_dir)
        self.threshold = float(threshold)
        self.verbose = verbose

        self._log(f"[INFO] Initializing detector on device: {self.device}")
        from torchvision import models, transforms
        from transformers import AutoModel, AutoTokenizer

        self.tokenizer = AutoTokenizer.from_pretrained(BERT_MODEL_NAME)
        self.bert_backbone = AutoModel.from_pretrained(BERT_MODEL_NAME).to(self.device).eval()

        tfidf_path = self.weights_dir / "tfidf_vectorizer.pkl"
        if not tfidf_path.exists():
            raise FileNotFoundError(
                f"Missing TF-IDF vectorizer at {tfidf_path}. Run scripts/01_cache_features.py first."
            )
        with tfidf_path.open("rb") as handle:
            self.tfidf_vec = pickle.load(handle)

        ft_artifact = fasttext_path or resolve_fasttext_path()
        self.ft_expander = FastTextExpander(model_path=ft_artifact)

        self.text_model = Model3ProposedText().to(self.device)
        m3_path = self.weights_dir / "m3_proposed_text.pt"
        self.text_model.load_state_dict(safe_torch_load(m3_path, map_location=self.device))
        self.text_model.eval()

        self.resnet_backbone = (
            models.resnet50(weights=models.ResNet50_Weights.IMAGENET1K_V2).to(self.device).eval()
        )
        self.resnet_backbone.fc = torch.nn.Identity()
        self.img_transform = transforms.Compose(
            [
                transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
                transforms.ToTensor(),
                transforms.Normalize(mean=list(IMAGE_MEAN), std=list(IMAGE_STD)),
            ]
        )

        self.image_model = ModelV2ResNetCapsNet().to(self.device)
        v2_path = self.weights_dir / "v2_proposed_resnet_capsnet.pt"
        self.image_model.load_state_dict(safe_torch_load(v2_path, map_location=self.device))
        self.image_model.eval()

        scaler = safe_torch_load(self.weights_dir / "image_scaler.pt", map_location="cpu")
        self.img_mean = scaler["mean"].to(self.device)
        self.img_scale = scaler["scale"].to(self.device)

        self.late_fusion = DecisionLateFusion(weight=fusion_weight)
        self._log("[OK] Detector ready.")

    def _log(self, message: str) -> None:
        if self.verbose:
            print(message)

    def _extract_fasttext(self, text: str) -> torch.Tensor:
        words = text.split()
        if not words or self.ft_expander.wv is None:
            return torch.zeros(1, FASTTEXT_DIM, device=self.device)

        vectors = []
        for word in words:
            try:
                vectors.append(self.ft_expander.wv[word])
            except KeyError:
                continue
        if not vectors:
            return torch.zeros(1, FASTTEXT_DIM, device=self.device)

        avg = np.mean(vectors, axis=0).astype(np.float32)
        return torch.from_numpy(avg).unsqueeze(0).to(self.device)

    def _predict_image(self, image_path: Path | None) -> tuple[bool, float | None, str]:
        if image_path is None:
            return False, None, "not provided (fallback to text)"
        if not image_path.exists():
            return False, None, f"not found: {image_path} (fallback to text)"

        try:
            with Image.open(image_path) as img:
                tensor = self.img_transform(img.convert("RGB")).unsqueeze(0).to(self.device)
            with torch.no_grad():
                raw_feat = self.resnet_backbone(tensor)
                scaled = (raw_feat - self.img_mean) / self.img_scale
                logits = self.image_model(scaled)
                prob = float(F.softmax(logits, dim=1)[0, 1].item())
            return True, prob, f"loaded: {image_path.name}"
        except Exception as err:
            return False, None, f"read error ({err}); fallback to text"

    def predict(self, raw_text: str, image_path: str | Path | None = None) -> dict[str, Any]:
        """Predict cyberbullying probability for a text or text-image pair."""
        t0 = time.time()
        normalized = preprocess_text(raw_text, use_fasttext=False) or "kosong"
        expanded_for_tfidf = self.ft_expander.expand_text_for_tfidf(normalized)

        encoded = self.tokenizer(
            [normalized],
            padding=True,
            truncation=True,
            max_length=MAX_TEXT_LENGTH,
            return_tensors="pt",
        ).to(self.device)
        with torch.no_grad():
            outputs = self.bert_backbone(**encoded)
            bert_vec = _mean_pool(outputs.last_hidden_state, encoded["attention_mask"])

        tfidf_arr = self.tfidf_vec.transform([expanded_for_tfidf]).toarray()
        tfidf_vec = torch.from_numpy(tfidf_arr).float().to(self.device)
        ft_vec = self._extract_fasttext(normalized)

        with torch.no_grad():
            text_logits = self.text_model(bert_vec, tfidf_vec, ft_vec)
            prob_text = float(F.softmax(text_logits, dim=1)[0, 1].item())

        img_path_obj = Path(image_path) if image_path else None
        has_image, prob_image, img_status = self._predict_image(img_path_obj)

        prob_fused = float(
            self.late_fusion.predict_proba(
                [prob_text],
                [prob_image if prob_image is not None else 0.0],
                [has_image],
            )[0]
        )
        is_cb = bool(prob_fused >= self.threshold)
        confidence = prob_fused if is_cb else (1.0 - prob_fused)

        return {
            "label": "cyberbullying" if is_cb else "non-cyberbullying",
            "is_cyberbullying": is_cb,
            "prob_fused": round(prob_fused, 4),
            "confidence": round(confidence, 4),
            "prob_text": round(prob_text, 4),
            "prob_image": round(prob_image, 4) if prob_image is not None else None,
            "fusion_weight": self.late_fusion.weight,
            "has_image": has_image,
            "image_status": img_status,
            "raw_text": raw_text,
            "cleaned_text": normalized,
            "latency_ms": round((time.time() - t0) * 1000.0, 1),
        }


def print_result(result: dict[str, Any], as_json: bool = False) -> None:
    """Format prediction output as plain text or JSON."""
    if as_json:
        print(json.dumps(result, indent=2, ensure_ascii=False))
        return

    print("\n[RESULT] Multimodal Cyberbullying Prediction")
    print(f"  Label         : {result['label'].upper()}")
    print(f"  Fused Score   : {result['prob_fused'] * 100:.2f}% (confidence {result['confidence'] * 100:.2f}%)")
    print(f"  Text Stream   : {result['prob_text'] * 100:.2f}% (M3: IndoBERT + TF-IDF + FastText)")
    if result["has_image"] and result["prob_image"] is not None:
        w = result["fusion_weight"]
        print(f"  Visual Stream : {result['prob_image'] * 100:.2f}% (V2: ResNet-50 + CapsNet)")
        print(f"  Fusion Rule   : {w:.2f} * P_text + {1.0 - w:.2f} * P_img")
    else:
        print(f"  Visual Stream : {result['image_status']}")
        print("  Fusion Rule   : 1.00 * P_text (fallback masking)")
    print(f"  Cleaned Text  : {result['cleaned_text']}")
    print(f"  Latency       : {result['latency_ms']:.1f} ms\n")


def run_interactive(detector: MultimodalCyberbullyingDetector, as_json: bool = False) -> None:
    """Start an interactive REPL session for manual post inspection."""
    print("[INFO] Interactive mode started. Type 'exit' or 'quit' to stop.")
    while True:
        try:
            text = input("\ntext> ").strip()
            if not text:
                continue
            if text.lower() in {"exit", "quit", "q"}:
                break
            image = input("image (optional)> ").strip() or None
            result = detector.predict(text, image)
            print_result(result, as_json=as_json)
        except (KeyboardInterrupt, EOFError):
            print("\n[INFO] Session terminated.")
            break


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Multimodal cyberbullying inference CLI (IndoBERT + CapsNet + Late Fusion)."
    )
    parser.add_argument("--text", "-t", type=str, help="Indonesian tweet text to classify.")
    parser.add_argument("--image", "-img", type=str, default=None, help="Optional image file path.")
    parser.add_argument("--interactive", "-i", action="store_true", help="Launch interactive REPL.")
    parser.add_argument("--json", action="store_true", help="Emit JSON output.")
    parser.add_argument(
        "--weights-dir",
        type=Path,
        default=SAVED_WEIGHTS_DIR,
        help="Directory containing saved model weights and scalers.",
    )
    parser.add_argument(
        "--fusion-weight",
        type=float,
        default=DEFAULT_FUSION_WEIGHT,
        help="Text modality weight w in [0.0, 1.0] (default: 0.80).",
    )
    args = parser.parse_args()

    if not args.text and not args.interactive:
        parser.print_help()
        sys.exit(0)

    detector = MultimodalCyberbullyingDetector(
        weights_dir=args.weights_dir,
        fusion_weight=args.fusion_weight,
        verbose=not args.json,
    )
    if args.interactive:
        run_interactive(detector, as_json=args.json)
    else:
        result = detector.predict(args.text, args.image)
        print_result(result, as_json=args.json)


if __name__ == "__main__":
    main()
