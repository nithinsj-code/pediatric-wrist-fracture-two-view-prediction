"""Phase 4 model architectures: Single-view DenseNet121 (A) and shared-encoder learned fusion (C)."""

from __future__ import annotations

import random

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models


def set_seed(seed: int) -> None:
    """Fix random seeds across Python, NumPy, and PyTorch."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def build_densenet121_encoder(pretrained: bool = True) -> tuple[nn.Module, int]:
    """Return DenseNet121 convolutional feature extractor and embedding dimension (1024)."""
    weights = models.DenseNet121_Weights.IMAGENET1K_V1 if pretrained else None
    backbone = models.densenet121(weights=weights)
    features = backbone.features
    feat_dim = backbone.classifier.in_features  # 1024
    return features, feat_dim


class SingleViewNet(nn.Module):
    """Model A: DenseNet121 single-view fracture classifier (outputs raw logit)."""

    def __init__(self, pretrained: bool = True, dropout: float = 0.2) -> None:
        super().__init__()
        self.features, self.feat_dim = build_densenet121_encoder(pretrained=pretrained)
        self.dropout = nn.Dropout(p=dropout)
        self.classifier = nn.Linear(self.feat_dim, 1)

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        fmap = self.features(x)
        fmap = F.relu(fmap, inplace=False)
        pooled = F.adaptive_avg_pool2d(fmap, (1, 1)).flatten(1)
        return pooled

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        feat = self.encode(x)
        return self.classifier(self.dropout(feat)).squeeze(-1)


class TwoViewFusionNet(nn.Module):
    """Model C: Shared DenseNet121 encoder + concatenated AP/lateral features + small MLP head."""

    def __init__(
        self,
        pretrained: bool = True,
        hidden_dim: int = 256,
        dropout: float = 0.3,
    ) -> None:
        super().__init__()
        self.features, self.feat_dim = build_densenet121_encoder(pretrained=pretrained)
        self.head = nn.Sequential(
            nn.Dropout(p=dropout),
            nn.Linear(self.feat_dim * 2, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(p=dropout),
            nn.Linear(hidden_dim, 1),
        )

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        fmap = self.features(x)
        fmap = F.relu(fmap, inplace=False)
        pooled = F.adaptive_avg_pool2d(fmap, (1, 1)).flatten(1)
        return pooled

    def forward(self, x_ap: torch.Tensor, x_lat: torch.Tensor) -> torch.Tensor:
        f_ap = self.encode(x_ap)
        f_lat = self.encode(x_lat)
        fused = torch.cat([f_ap, f_lat], dim=1)
        return self.head(fused).squeeze(-1)
