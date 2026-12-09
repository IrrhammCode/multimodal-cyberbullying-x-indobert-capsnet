"""Text modality architectures for Scenario 1 ablations (M1, M2, and M3)."""

from __future__ import annotations

import torch
import torch.nn as nn

from src.config import (
    BERT_HIDDEN_SIZE,
    DEFAULT_DROPOUT,
    FASTTEXT_DIM,
    NUM_CLASSES,
    TFIDF_MAX_FEATURES,
    TFIDF_PROJ_DIM,
)


class Model1IndoBERT(nn.Module):
    """M1 baseline classifier operating on 768-d mean-pooled IndoBERT embeddings."""

    def __init__(
        self,
        in_features: int = BERT_HIDDEN_SIZE,
        hidden_dim: int = 128,
        num_classes: int = NUM_CLASSES,
        dropout: float = DEFAULT_DROPOUT,
    ) -> None:
        super().__init__()
        self.head = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(in_features, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, num_classes),
        )

    def forward(
        self,
        bert: torch.Tensor,
        tfidf: torch.Tensor | None = None,
        fasttext: torch.Tensor | None = None,
    ) -> torch.Tensor:
        return self.head(bert)


class Model2IndoBERTTFIDF(nn.Module):
    """M2 ablation concatenating IndoBERT (768-d) with projected TF-IDF (64-d)."""

    def __init__(
        self,
        bert_dim: int = BERT_HIDDEN_SIZE,
        tfidf_dim: int = TFIDF_MAX_FEATURES,
        tfidf_proj_dim: int = TFIDF_PROJ_DIM,
        hidden_dim: int = 128,
        num_classes: int = NUM_CLASSES,
        dropout: float = DEFAULT_DROPOUT,
    ) -> None:
        super().__init__()
        self.tfidf_proj = nn.Sequential(
            nn.Linear(tfidf_dim, tfidf_proj_dim),
            nn.ReLU(),
        )
        self.concat_dim = bert_dim + tfidf_proj_dim
        self.classifier = nn.Sequential(
            nn.LayerNorm(self.concat_dim),
            nn.Linear(self.concat_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, num_classes),
        )

    def forward(
        self,
        bert: torch.Tensor,
        tfidf: torch.Tensor,
        fasttext: torch.Tensor | None = None,
    ) -> torch.Tensor:
        e_tfidf = self.tfidf_proj(tfidf)
        return self.classifier(torch.cat([bert, e_tfidf], dim=-1))


class Model3ProposedText(nn.Module):
    """M3 proposed hybrid text stream (Sec. III.C and Fig. 1).

    Projects 5,000-d TF-IDF n-grams via ReLU(W_t h_tfidf + b_t) into 64-d, then
    concatenates [h_bert (768) || e_tfidf (64) || h_ft (300)] = 1,132-d before
    a LayerNorm + GELU dense classification head with dropout p = 0.30.
    """

    def __init__(
        self,
        bert_dim: int = BERT_HIDDEN_SIZE,
        tfidf_dim: int = TFIDF_MAX_FEATURES,
        tfidf_proj_dim: int = TFIDF_PROJ_DIM,
        fasttext_dim: int = FASTTEXT_DIM,
        hidden_dim: int = 256,
        num_classes: int = NUM_CLASSES,
        dropout: float = DEFAULT_DROPOUT,
    ) -> None:
        super().__init__()
        self.tfidf_proj = nn.Sequential(
            nn.Linear(tfidf_dim, tfidf_proj_dim),
            nn.ReLU(),
        )
        self.concat_dim = bert_dim + tfidf_proj_dim + fasttext_dim  # 1,132-d
        self.classifier = nn.Sequential(
            nn.LayerNorm(self.concat_dim),
            nn.Linear(self.concat_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.LayerNorm(hidden_dim // 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim // 2, num_classes),
        )

    def forward(
        self,
        bert: torch.Tensor,
        tfidf: torch.Tensor,
        fasttext: torch.Tensor,
    ) -> torch.Tensor:
        e_tfidf = self.tfidf_proj(tfidf)
        h_text = torch.cat([bert, e_tfidf, fasttext], dim=-1)
        return self.classifier(h_text)
