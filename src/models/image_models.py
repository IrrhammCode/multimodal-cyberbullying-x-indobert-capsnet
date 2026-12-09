"""Visual modality architectures for Scenario 2 (ResNet-50 and ResNet-50 + CapsNet)."""

from __future__ import annotations

import torch
import torch.nn as nn
from torchvision import models

from src.config import CAPSNET_OUTPUT_DIM, IMAGE_FEATURE_DIM, RESNET_FREEZE_BACKBONE
from src.models.capsnet import CapsNetBlock


class ResNet50Extractor(nn.Module):
    """Pretrained ResNet-50 feature extractor producing 2048-d visual embeddings."""

    def __init__(self, freeze_backbone: bool = RESNET_FREEZE_BACKBONE) -> None:
        super().__init__()
        self.backbone = models.resnet50(weights=models.ResNet50_Weights.IMAGENET1K_V2)
        self.output_dim = int(self.backbone.fc.in_features)
        self.backbone.fc = nn.Identity()

        if freeze_backbone:
            for param in self.backbone.parameters():
                param.requires_grad = False
            for param in self.backbone.layer4.parameters():
                param.requires_grad = True

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.backbone(x)


class ModelV1ResNet(nn.Module):
    """V1 visual baseline operating on 2048-d ResNet-50 features."""

    def __init__(
        self,
        in_features: int = IMAGE_FEATURE_DIM,
        hidden_dim: int = 256,
        num_classes: int = 2,
        dropout: float = 0.30,
    ) -> None:
        super().__init__()
        self.head = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(in_features, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(x)


class ModelV2ResNetCapsNet(nn.Module):
    """V2 proposed visual stream refining ResNet-50 embeddings via CapsNet routing."""

    def __init__(
        self,
        in_features: int = IMAGE_FEATURE_DIM,
        proj_dim: int = 512,
        num_classes: int = 2,
        dropout: float = 0.30,
    ) -> None:
        super().__init__()
        self.proj = nn.Sequential(
            nn.Linear(in_features, proj_dim),
            nn.LayerNorm(proj_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
        )
        self.capsnet = CapsNetBlock(in_features=proj_dim, dropout=dropout)
        self.classifier = nn.Sequential(
            nn.Linear(CAPSNET_OUTPUT_DIM, 64),
            nn.LayerNorm(64),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(64, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        projected = self.proj(x)
        capsules = self.capsnet(projected)
        return self.classifier(capsules)


class EndToEndResNetCapsNet(nn.Module):
    """End-to-end visual classifier combining ResNet50Extractor and ModelV2ResNetCapsNet."""

    def __init__(
        self,
        num_classes: int = 2,
        freeze_backbone: bool = True,
        dropout: float = 0.30,
    ) -> None:
        super().__init__()
        self.extractor = ResNet50Extractor(freeze_backbone=freeze_backbone)
        self.head = ModelV2ResNetCapsNet(
            in_features=self.extractor.output_dim,
            num_classes=num_classes,
            dropout=dropout,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.extractor(x))
