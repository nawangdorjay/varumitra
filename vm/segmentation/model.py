"""vm.segmentation.model — attention U-Net for water-extent mapping.

Design (SOTA-aligned with the flood-segmentation literature):
  * U-Net encoder-decoder with skip connections (Ronneberger 2015) — the
    architecture the WorldFloods benchmark standardised on.
  * Attention gates on skip paths (Oktay et al., 2018) so the decoder
    suppresses non-water features (cloud, shadow, bare soil lookalikes).
  * GroupNorm + SiLU: batch-size-robust normalisation (CPU smoke runs use
    small batches; GroupNorm avoids BatchNorm's batch statistics coupling).
  * Deep supervision head on the bottleneck (auxiliary loss) — stabilises
    early training and is standard in modern segmentation stacks.
  * Compound BCE + Dice loss — the class-imbalance workhorse for surface
    water where water is 5-30% of pixels.

The same model class accepts 6-channel demo tiles or 6/13-channel real
Sentinel-2 stacks (in_channels is a constructor arg).
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class ConvBlock(nn.Module):
    def __init__(self, c_in: int, c_out: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(c_in, c_out, 3, padding=1, bias=False),
            nn.GroupNorm(8, c_out),
            nn.SiLU(inplace=True),
            nn.Conv2d(c_out, c_out, 3, padding=1, bias=False),
            nn.GroupNorm(8, c_out),
            nn.SiLU(inplace=True),
        )

    def forward(self, x):
        return self.net(x)


class AttentionGate(nn.Module):
    """Additive attention gate (Oktay et al. 2018) on a skip connection."""

    def __init__(self, c_skip: int, c_gate: int, c_out: int):
        super().__init__()
        self.Wx = nn.Conv2d(c_skip, c_out, 1, bias=False)
        self.Wg = nn.Conv2d(c_gate, c_out, 1, bias=False)
        self.psi = nn.Conv2d(c_out, 1, 1, bias=False)

    def forward(self, x, g):
        attn = torch.sigmoid(self.psi(F.silu(self.Wx(x) + self.Wg(g))))
        return x * attn


class Down(nn.Module):
    def __init__(self, c_in, c_out):
        super().__init__()
        self.pool = nn.MaxPool2d(2)
        self.block = ConvBlock(c_in, c_out)

    def forward(self, x):
        return self.block(self.pool(x))


class Up(nn.Module):
    def __init__(self, c_in, c_skip, c_out, attention=True):
        super().__init__()
        self.up = nn.ConvTranspose2d(c_in, c_in, 2, stride=2)
        self.att = AttentionGate(c_skip, c_in, c_skip // 2) if attention else None
        self.block = ConvBlock(c_in + c_skip, c_out)

    def forward(self, x, skip):
        x = self.up(x)
        if x.shape[-2:] != skip.shape[-2:]:
            x = F.interpolate(x, size=skip.shape[-2:], mode="bilinear", align_corners=False)
        if self.att is not None:
            skip = self.att(skip, x)
        return self.block(torch.cat([x, skip], dim=1))


class FloodUNet(nn.Module):
    """Attention U-Net producing per-pixel water probability.

    Args:
        in_channels: 6 for the demo stack (B02,B03,B04,B08,B11,B12 order),
        or 13 for full Sentinel-2 L1C stacks.
        base: width of the first encoder stage (32 default = 0.6M params,
        64 = 2.3M for real-data runs).
    """

    def __init__(self, in_channels: int = 6, base: int = 32, deep_supervision: bool = True):
        super().__init__()
        b = base
        self.deep_supervision = deep_supervision
        self.stem = ConvBlock(in_channels, b)
        self.enc1 = Down(b, b * 2)
        self.enc2 = Down(b * 2, b * 4)
        self.enc3 = Down(b * 4, b * 8)
        self.bottleneck = ConvBlock(b * 8, b * 16)
        self.aux_head = nn.Conv2d(b * 16, 1, 1) if deep_supervision else None
        self.dec3 = Up(b * 16, b * 8, b * 8)
        self.dec2 = Up(b * 8, b * 4, b * 4)
        self.dec1 = Up(b * 4, b * 2, b * 2)
        self.dec0 = Up(b * 2, b, b)
        self.head = nn.Conv2d(b, 1, 1)

    def forward(self, x):
        s0 = self.stem(x)
        s1 = self.enc1(s0)
        s2 = self.enc2(s1)
        s3 = self.enc3(s2)
        z = self.bottleneck(s3)
        aux = None
        if self.aux_head is not None:
            aux = torch.sigmoid(self.aux_head(z))
        z = self.dec3(z, s3)
        z = self.dec2(z, s2)
        z = self.dec1(z, s1)
        z = self.dec0(z, s0)
        return torch.sigmoid(self.head(z)), aux


# ---------------------------------------------------------------- loss & metrics

class BCEDiceLoss(nn.Module):
    def __init__(self, bce_weight: float = 0.5):
        super().__init__()
        self.bce_weight = bce_weight

    def forward(self, prob, target, aux=None, aux_target=None):
        eps = 1e-6
        bce = F.binary_cross_entropy(prob.clamp(eps, 1 - eps), target)
        inter = (prob * target).sum(dim=(1, 2, 3))
        union = prob.sum(dim=(1, 2, 3)) + target.sum(dim=(1, 2, 3)) + eps
        dice = 1 - (2 * inter + eps) / union
        loss = self.bce_weight * bce + (1 - self.bce_weight) * dice.mean()
        if aux is not None and aux_target is not None:
            loss = loss + 0.25 * F.binary_cross_entropy(
                aux.clamp(eps, 1 - eps), F.adaptive_avg_pool2d(aux_target, aux.shape[-2:]))
        return loss


@torch.no_grad()
def iou_score(prob: torch.Tensor, target: torch.Tensor, threshold: float = 0.5) -> float:
    pred = (prob > threshold).float()
    inter = (pred * target).sum().item()
    union = pred.sum().item() + target.sum().item() - inter
    return inter / union if union > 0 else 1.0


@torch.no_grad()
def precision_recall(prob: torch.Tensor, target: torch.Tensor, threshold: float = 0.5):
    pred = (prob > threshold).float()
    tp = (pred * target).sum().item()
    fp = pred.sum().item() - tp
    fn = target.sum().item() - tp
    precision = tp / (tp + fp) if tp + fp else 1.0
    recall = tp / (tp + fn) if tp + fn else 1.0
    return precision, recall
