from __future__ import annotations

import torch.nn as nn
import torch.nn.functional as F


class LightweightCNN(nn.Module):
    """Small regression CNN with three downsampling stages."""

    def __init__(self, width: int = 24):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, width, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(width),
            nn.ReLU(inplace=True),
            nn.Conv2d(width, width * 2, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(width * 2),
            nn.ReLU(inplace=True),
            nn.Conv2d(width * 2, width * 4, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(width * 4),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
        )
        self.regressor = nn.Sequential(nn.Linear(width * 4, width * 2), nn.ReLU(inplace=True), nn.Linear(width * 2, 1))
        self.mask_head = nn.Sequential(
            nn.Conv2d(width * 4, width * 2, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(width * 2),
            nn.ReLU(inplace=True),
            nn.Conv2d(width * 2, 1, kernel_size=1),
        )

    def forward(self, inputs):
        features = self.features[:-2](inputs)
        pooled = self.features[-2:](features).flatten(1)
        density = self.regressor(pooled).squeeze(1)
        mask_logits = self.mask_head(features)
        mask_logits = F.interpolate(mask_logits, size=inputs.shape[-2:], mode="bilinear", align_corners=False)
        return density, mask_logits
