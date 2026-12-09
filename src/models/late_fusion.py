"""Decision-level late fusion with adaptive missing-modality fallback masking."""

from __future__ import annotations

import numpy as np

from src.config import DEFAULT_DECISION_THRESHOLD, DEFAULT_FUSION_WEIGHT


class DecisionLateFusion:
    """Linear probability interpolation with automatic fallback for text-only posts.

    Formula:
        P_fused = w * P_text + (1 - w) * P_img,   if mask_img == True
        P_fused = P_text,                         if mask_img == False
    """

    def __init__(self, weight: float = DEFAULT_FUSION_WEIGHT) -> None:
        if not 0.0 <= weight <= 1.0:
            raise ValueError(f"Fusion weight must lie in [0.0, 1.0], got {weight}")
        self.weight = float(weight)

    def set_weight(self, weight: float) -> None:
        """Update text modality interpolation weight w in [0.0, 1.0]."""
        if not 0.0 <= weight <= 1.0:
            raise ValueError(f"Fusion weight must lie in [0.0, 1.0], got {weight}")
        self.weight = float(weight)

    def predict_proba(
        self,
        p_text: np.ndarray | list[float],
        p_image: np.ndarray | list[float],
        image_mask: np.ndarray | list[bool],
    ) -> np.ndarray:
        """Compute fused cyberbullying posterior probabilities."""
        text_arr = np.asarray(p_text, dtype=np.float64)
        img_arr = np.asarray(p_image, dtype=np.float64)
        mask_arr = np.asarray(image_mask, dtype=bool)

        length = min(len(text_arr), len(img_arr), len(mask_arr))
        text_arr = text_arr[:length]
        img_arr = img_arr[:length]
        mask_arr = mask_arr[:length]

        fused = self.weight * text_arr + (1.0 - self.weight) * img_arr
        return np.where(mask_arr, fused, text_arr)

    def predict(
        self,
        p_text: np.ndarray | list[float],
        p_image: np.ndarray | list[float],
        image_mask: np.ndarray | list[bool],
        threshold: float = DEFAULT_DECISION_THRESHOLD,
    ) -> np.ndarray:
        """Convert fused posterior probabilities into binary predictions."""
        probs = self.predict_proba(p_text, p_image, image_mask)
        return (probs >= threshold).astype(int)
