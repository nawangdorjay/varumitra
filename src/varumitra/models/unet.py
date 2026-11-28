"""Attention U-Net for Sentinel-2 flood-water segmentation.

Architecture (state-of-the-art for binary flood mapping at capstone
scale - cf. Attention U-Net, Oktay et al. 2018; UNet+, Zhou et al. 2018):

  * encoder/decoder depth 4, base width 32 (CPU-trainable)
  * residual ConvBlocks (conv-BN-ReLU x2 + identity shortcut)
  * additive AttentionGates on every skip connection - they learn to
    suppress irrelevant background features and sharpen thin water
    boundaries, which matters with ~1-20% water pixels per patch
  * deep supervision: auxiliary logits at 1/2 and 1/4 resolution are
    trained together with the full-resolution head and discarded at
    inference (regularization for small datasets)

Inputs: 6 channels - Sentinel-2 L2A surface reflectance
        (red, green, NIR, SWIR16) plus two physics-informed indices
        (NDWI = (G-NIR)/(G+NIR), MNDWI = (G-SWIR)/(G+SWIR)).
Output: 1 logit map (water probability after sigmoid).
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class ConvBlock(nn.Module):
    """(conv 3x3, BN, ReLU) x2 with an identity shortcut when shapes match."""

    def __init__(self, in_ch: int, out_ch: int):
        super().__init__()
        self.conv1 = nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(out_ch)
        self.conv2 = nn.Conv2d(out_ch, out_ch, kernel_size=3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_ch)
        self.shortcut = (nn.Identity() if in_ch == out_ch
                         else nn.Conv2d(in_ch, out_ch, kernel_size=1, bias=False))

    def forward(self, x):
        out = F.relu(self.bn1(self.conv1(x)), inplace=True)
        out = self.bn2(self.conv2(out))
        return F.relu(out + self.shortcut(x), inplace=True)


class AttentionGate(nn.Module):
    """Additive attention gate (Oktay et al. 2018) on skip connections."""

    def __init__(self, gate_ch: int, skip_ch: int, inter_ch: int):
        super().__init__()
        self.w_gate = nn.Conv2d(gate_ch, inter_ch, kernel_size=1, bias=False)
        self.w_skip = nn.Conv2d(skip_ch, inter_ch, kernel_size=1, bias=False)
        self.psi = nn.Conv2d(inter_ch, 1, kernel_size=1, bias=False)
        self.relu = nn.ReLU(inplace=True)
        self.sigmoid = nn.Sigmoid()

    def forward(self, gate, skip):
        attn = self.relu(self.w_gate(gate) + self.w_skip(skip))
        attn = self.sigmoid(self.psi(attn))
        return skip * attn


class UNet(nn.Module):
    """Attention U-Net with deep supervision."""

    def __init__(self, in_ch: int = 6, out_ch: int = 1, base: int = 32, depth: int = 4):
        super().__init__()
        self.depth = depth
        self.downs = nn.ModuleList()
        self.pools = nn.ModuleList()
        ch = in_ch
        for i in range(depth):
            out = base * (2 ** i)
            self.downs.append(ConvBlock(ch, out))
            self.pools.append(nn.MaxPool2d(2))
            ch = out
        self.bottleneck = ConvBlock(ch, ch * 2)
        ch = ch * 2
        self.upconvs = nn.ModuleList()
        self.attns = nn.ModuleList()
        self.ups = nn.ModuleList()
        for i in range(depth):
            skip_ch = base * (2 ** (depth - 1 - i))
            self.upconvs.append(nn.ConvTranspose2d(ch, skip_ch, kernel_size=2, stride=2))
            self.attns.append(AttentionGate(skip_ch, skip_ch, skip_ch // 2))
            self.ups.append(ConvBlock(ch, skip_ch))
            ch = skip_ch
        self.head = nn.Conv2d(ch, out_ch, kernel_size=1)
        self.aux_heads = nn.ModuleList([
            nn.Conv2d(base * (2 ** (depth - 1 - i)), out_ch, kernel_size=1)
            for i in range(depth - 1)
        ])

    def forward(self, x):
        skips, aux_logits = [], []
        xi = x
        for down, pool in zip(self.downs, self.pools):
            xi = down(xi)
            skips.append(xi)
            xi = pool(xi)
        xi = self.bottleneck(xi)
        for i in range(self.depth):
            xi = self.upconvs[i](xi)
            skip = skips[self.depth - 1 - i]
            skip = self.attns[i](gate=xi, skip=skip)
            xi = self.ups[i](torch.cat([xi, skip], dim=1))
            if i < self.depth - 1:
                aux_logits.append(self.aux_heads[i](xi))
        return {"logits": self.head(xi), "aux_logits": aux_logits}


def dice_bce_loss(logits: torch.Tensor, target: torch.Tensor,
                 mask: torch.Tensor | None = None,
                 pos_weight: float = 1.0) -> torch.Tensor:
    """Weighted BCE + soft Dice, honouring a validity mask (cloud pixels)."""
    if logits.dim() == target.dim() + 1:
        logits = logits.squeeze(1)          # (B,1,H,W) -> (B,H,W)
        if mask is not None and mask.dim() == target.dim() + 1:
            mask = mask.squeeze(1)
    if mask is not None:
        logits = logits * mask
        target = target * mask
    bce = F.binary_cross_entropy_with_logits(
        logits, target, pos_weight=torch.tensor(pos_weight, dtype=logits.dtype))
    prob = torch.sigmoid(logits)
    inter = (prob * target * (mask if mask is not None else 1)).sum()
    union = (prob * (mask if mask is not None else 1)).sum() + \
            (target * (mask if mask is not None else 1)).sum()
    dice_term = 1.0 - 2.0 * inter / (union + 1e-7)
    return bce + dice_term
