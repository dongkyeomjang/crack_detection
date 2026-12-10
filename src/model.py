"""Crack-detection classifier model.

The :class:`CrackDetector` wraps a MobileNetV3-Small backbone (optionally
pretrained on ImageNet) and replaces the original classification head with a
small binary head::

    FC -> ReLU -> Dropout(0.3) -> FC -> Sigmoid

``forward`` returns the crack probability in ``[0.0, 1.0]``.
"""

from __future__ import annotations

import torch
import torch.nn as nn
from torchvision import models

try:  # torchvision >= 0.13 weights enum API
    from torchvision.models import MobileNet_V3_Small_Weights

    _HAS_WEIGHTS_ENUM = True
except ImportError:  # pragma: no cover - older torchvision fallback
    _HAS_WEIGHTS_ENUM = False


class CrackDetector(nn.Module):
    """Binary crack classifier built on MobileNetV3-Small.

    Args:
        pretrained: Load ImageNet-pretrained backbone weights.
        freeze_backbone: When ``True`` the convolutional backbone is frozen and
            only the classification head is trained (transfer-learning mode,
            much faster on CPU).
        dropout: Dropout probability in the head (spec value: 0.3).
        hidden_dim: Width of the first head FC layer.
    """

    def __init__(
        self,
        pretrained: bool = True,
        freeze_backbone: bool = False,
        dropout: float = 0.3,
        hidden_dim: int = 256,
    ) -> None:
        super().__init__()

        if pretrained and _HAS_WEIGHTS_ENUM:
            weights = MobileNet_V3_Small_Weights.IMAGENET1K_V1
            backbone = models.mobilenet_v3_small(weights=weights)
        elif pretrained:  # pragma: no cover - legacy API path
            backbone = models.mobilenet_v3_small(pretrained=True)
        else:
            backbone = models.mobilenet_v3_small(weights=None)

        # Keep the feature extractor and global pooling; drop the original
        # 1000-class classification head.
        self.features = backbone.features
        self.avgpool = backbone.avgpool
        # MobileNetV3-Small produces 576 features before its classifier.
        in_features = backbone.classifier[0].in_features

        if freeze_backbone:
            for param in self.features.parameters():
                param.requires_grad = False

        # Custom binary classification head (spec).
        self.classifier = nn.Sequential(
            nn.Linear(in_features, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(p=dropout),
            nn.Linear(hidden_dim, 1),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Run a forward pass.

        Args:
            x: Input batch of shape ``(N, 3, H, W)``.

        Returns:
            Tensor of shape ``(N,)`` with crack probabilities in ``[0, 1]``.
        """
        x = self.features(x)
        x = self.avgpool(x)
        x = torch.flatten(x, 1)
        x = self.classifier(x)
        return x.squeeze(1)
