"""Classifieurs 64x64 distincts pour la Phase 3 (étanchéité perte/filtrage vs évaluation).

Conformément à la décision D10 et aux règles du sujet :
- **Classifieur auxiliaire** (Modèles B et C) : ``ResNet-18`` adapté ``64x64``
  (stem 3x3 stride=1 sans MaxPool destructif), entraîné *from scratch* uniquement sur
  ``train_reduced.csv``, puis gelé.
- **Classifieur d'évaluation applicative** : ``DenseNet-121`` adapté ``64x64``
  (stem 3x3 stride=1 sans MaxPool), famille d'architecture strictement distincte
  (connexions denses vs blocs résiduels), entraîné *from scratch* sur 3 graines.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.models import densenet121, resnet18

from src.data.stylegan_dataset import CLASS_NAMES

DEFAULT_NUM_CLASSES = len(CLASS_NAMES)


class AuxResNet18(nn.Module):
    """ResNet-18 adapté 64x64 (from scratch) pour cohérence de classe (B) et filtrage (C)."""

    arch_name = "aux_resnet18_64"

    def __init__(self, num_classes: int = DEFAULT_NUM_CLASSES, dropout: float = 0.2) -> None:
        super().__init__()
        backbone = resnet18(weights=None)
        backbone.conv1 = nn.Conv2d(3, 64, kernel_size=3, stride=1, padding=1, bias=False)
        backbone.maxpool = nn.Identity()
        in_features = backbone.fc.in_features
        backbone.fc = nn.Identity()
        self.backbone = backbone
        self.dropout = nn.Dropout(p=dropout)
        self.head = nn.Linear(in_features, num_classes)
        self.feature_dim = in_features

    def extract_features(self, x: torch.Tensor) -> torch.Tensor:
        return self.backbone(x)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        feats = self.extract_features(x)
        return self.head(self.dropout(feats))


class EvalDenseNet121(nn.Module):
    """DenseNet-121 adapté 64x64 (from scratch) réservé exclusivement à l'évaluation applicative."""

    arch_name = "eval_densenet121_64"

    def __init__(self, num_classes: int = DEFAULT_NUM_CLASSES, dropout: float = 0.2) -> None:
        super().__init__()
        backbone = densenet121(weights=None)
        backbone.features.conv0 = nn.Conv2d(3, 64, kernel_size=3, stride=1, padding=1, bias=False)
        backbone.features.pool0 = nn.Identity()
        in_features = backbone.classifier.in_features
        backbone.classifier = nn.Identity()
        self.features = backbone.features
        self.dropout = nn.Dropout(p=dropout)
        self.head = nn.Linear(in_features, num_classes)
        self.feature_dim = in_features

    def extract_features(self, x: torch.Tensor) -> torch.Tensor:
        out = self.features(x)
        out = F.relu(out, inplace=True)
        out = F.adaptive_avg_pool2d(out, (1, 1))
        return torch.flatten(out, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        feats = self.extract_features(x)
        return self.head(self.dropout(feats))
