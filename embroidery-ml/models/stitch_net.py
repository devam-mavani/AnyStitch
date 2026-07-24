"""
StitchNet — Embroidery Digitizing Model

Architecture:
  - EfficientNet-B0 backbone (pretrained, partially frozen)  <- downgraded from B2 for speed
  - Input patch size 128x128
  - Regression head  -> predicts [angle, density, length]  (3 outputs)
  - Classification head -> predicts region type [fill, satin, running]

Why EfficientNet-B0 instead of B2 (speed fix):
  - Profiling showed B2 forward+backward = ~410 ms/step on M4 MPS,
    projecting to ~294s/epoch for the model alone (measured ~500-580s/epoch
    in practice once dataloading/validation overhead is included).
  - B0 has ~5.3M params vs B2's ~9M, and a smaller 1280-dim feature vector
    vs B2's 1408 - meaningfully cheaper per step on MPS.
  - B0 is still a real upgrade over the original MobileNetV2 in representation
    quality, just lighter than B2.

Why freeze_backbone=True now matters more:
  - Freezing the first 5 of 9 MBConv blocks (already supported below) skips
    gradient computation for those layers entirely during backward(),
    which is the single biggest per-step cost reduction available without
    changing the architecture further.
  - Combined with the B0 swap, this should bring epoch time down sharply
    from the ~500-580s baseline.

Feature dim: 1280 (EfficientNet-B0 out_channels after AdaptiveAvgPool2d)
"""

import torch
import torch.nn as nn
import torchvision.models as models
from typing import Tuple


NUM_REGRESSION_OUTPUTS = 3    # angle, density, length
NUM_REGION_CLASSES     = 3    # fill, satin, running

# EfficientNet-B0 output feature dimension after global average pool
EFFICIENTNET_B0_FEATURES = 1280


class StitchNet(nn.Module):

    def __init__(self, pretrained: bool = True, freeze_backbone: bool = True):
        super().__init__()

        # -- Backbone: EfficientNet-B0 (downgraded from B2 for MPS speed) ----
        weights = models.EfficientNet_B0_Weights.DEFAULT if pretrained else None
        backbone = models.efficientnet_b0(weights=weights)

        # Strip the classifier head - keep only the feature extractor
        self.features = backbone.features
        self.pool = nn.AdaptiveAvgPool2d((1, 1))

        if freeze_backbone:
            # Freeze first 5 of 9 MBConv blocks (keep later blocks trainable)
            for i, layer in enumerate(self.features):
                if i < 5:
                    for p in layer.parameters():
                        p.requires_grad = False

        # -- Shared neck ------------------------------------------------------
        self.neck = nn.Sequential(
            nn.Flatten(),
            nn.Linear(EFFICIENTNET_B0_FEATURES, 512),
            nn.BatchNorm1d(512),
            nn.ReLU(inplace=True),
            nn.Dropout(0.25),
            nn.Linear(512, 256),
            nn.BatchNorm1d(256),
            nn.ReLU(inplace=True),
            nn.Dropout(0.20),
        )

        # -- Regression head: angle, density, length --------------------------
        self.regression_head = nn.Sequential(
            nn.Linear(256, 128),
            nn.ReLU(inplace=True),
            nn.Dropout(0.15),
            nn.Linear(128, NUM_REGRESSION_OUTPUTS),
            nn.Sigmoid()
        )

        # -- Classification head: fill / satin / running ----------------------
        self.classification_head = nn.Sequential(
            nn.Linear(256, 64),
            nn.ReLU(inplace=True),
            nn.Linear(64, NUM_REGION_CLASSES)
        )

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        x: (B, 3, 128, 128)
        Returns:
          reg_out: (B, 3) -- [angle, density, length] in [0,1]
          cls_out: (B, 3) -- logits for [fill, satin, running]
        """
        feats   = self.features(x)
        pooled  = self.pool(feats)
        neck    = self.neck(pooled)
        reg_out = self.regression_head(neck)
        cls_out = self.classification_head(neck)
        return reg_out, cls_out

    def predict(self, x: torch.Tensor) -> dict:
        """Convenience method for inference -- returns denormalized values."""
        from data.dst_parser import (ANGLE_MAX, DENSITY_MIN, DENSITY_MAX,
                                      LENGTH_MIN, LENGTH_MAX)

        self.eval()
        with torch.no_grad():
            reg, cls = self.forward(x)

        reg     = reg[0].cpu().numpy()
        cls_idx = cls[0].argmax().item()

        angle_deg  = float(reg[0]) * ANGLE_MAX
        density_mm = float(reg[1]) * (DENSITY_MAX - DENSITY_MIN) + DENSITY_MIN
        length_mm  = float(reg[2]) * (LENGTH_MAX  - LENGTH_MIN)  + LENGTH_MIN

        region_names = ['fill', 'satin', 'running']

        return {
            'stitch_angle_deg':  round(angle_deg, 1),
            'stitch_density_mm': round(density_mm, 3),
            'stitch_length_mm':  round(length_mm, 3),
            'region_type':       region_names[cls_idx],
            'region_type_idx':   cls_idx,
        }


class StitchLoss(nn.Module):
    """
    Combined loss:
      - Weighted MSE for regression (angle, density, length)
      - CrossEntropy for region type classification
    """

    def __init__(self,
                 regression_weight: float = 1.0,
                 cls_weight:        float = 0.5,
                 angle_weight:      float = 2.0,
                 label_smoothing:   float = 0.0):
        super().__init__()
        self.reg_weight   = regression_weight
        self.cls_weight   = cls_weight
        self.angle_weight = angle_weight
        self.mse = nn.MSELoss(reduction='none')
        self.ce  = nn.CrossEntropyLoss(label_smoothing=label_smoothing)

    def forward(self,
                reg_pred:   torch.Tensor,   # (B, 3)
                reg_target: torch.Tensor,   # (B, 3)
                cls_pred:   torch.Tensor,   # (B, 3)
                cls_target: torch.Tensor    # (B,) long
                ) -> Tuple[torch.Tensor, dict]:

        mse_per = self.mse(reg_pred, reg_target)   # (B, 3)

        weights = torch.ones(3, device=reg_pred.device)
        weights[0] = self.angle_weight

        reg_loss = (mse_per * weights).mean()
        cls_loss = self.ce(cls_pred, cls_target)

        total = self.reg_weight * reg_loss + self.cls_weight * cls_loss

        return total, {
            'reg_loss': reg_loss.item(),
            'cls_loss': cls_loss.item(),
            'total':    total.item(),
        }
