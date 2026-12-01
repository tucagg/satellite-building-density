"""Define the architecture of our compact CNN trained from scratch."""

import torch.nn as nn

import torch.nn.functional as F

class LightweightCNN(nn.Module):
    """Predict building density and a pixel mask from an image."""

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

            nn.Conv2d(width * 4, width * 8, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(width * 8),
            nn.ReLU(inplace=True),

            nn.AdaptiveAvgPool2d(1),

            nn.Flatten(),
        )

        self.regressor = nn.Sequential(
            nn.Linear(width * 8, width * 4),
            nn.ReLU(inplace=True),
            nn.Linear(width * 4, width * 2),
            nn.ReLU(inplace=True),
            nn.Linear(width * 2, 1),
        )

        self.mask_head = nn.Sequential(

            nn.Conv2d(width * 8, width * 4, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(width * 4),
            nn.ReLU(inplace=True),

            nn.Conv2d(width * 4, 1, kernel_size=1),
        )

    def forward(self, inputs):
        """Run a batch through the model and return density and raw mask scores."""

        features = self.features[:-2](inputs)

        pooled = self.features[-2:](features).flatten(1)

        density = self.regressor(pooled).squeeze(1)

        mask_logits = self.mask_head(features)

        mask_logits = F.interpolate(
            mask_logits,
            size=inputs.shape[-2:],
            mode="bilinear",
            align_corners=False,
        )

        return density, mask_logits
