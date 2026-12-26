"""Lesion U-Net: one probability per pixel, lesion or background.

The network outputs a logit, not a probability. sigmoid(logit) is P(lesion).
Training uses BCE-with-logits plus a soft Dice term. The number we report
and use to keep a checkpoint is hard Dice: overlap of the 0/1 masks after
thresholding P(lesion) at config.UNET_THRESHOLD.
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from . import config


class DoubleConv(nn.Module):
    """Two 3×3 convolutions. Padding keeps height and width unchanged."""

    def __init__(self, in_ch: int, out_ch: int):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_ch, out_ch, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class UNet(nn.Module):
    """Encoder, bottleneck, decoder, and skip connections.

    Encoder: four stages. Each stage reads the image (or the previous stage)
    and max-pools, so the map shrinks and each cell sees a wider patch.
    Decoder: ConvTranspose doubles the map and we concatenate the matching
    encoder map (the skip) so the outline stays sharp.
    Head: one channel. Positive logit → lesion, negative → background.
    """

    def __init__(self, in_channels: int = 3, base: int = config.UNET_BASE):
        super().__init__()
        self.enc1 = DoubleConv(in_channels, base)
        self.enc2 = DoubleConv(base, base * 2)
        self.enc3 = DoubleConv(base * 2, base * 4)
        self.enc4 = DoubleConv(base * 4, base * 8)
        self.pool = nn.MaxPool2d(2)
        self.bottleneck = DoubleConv(base * 8, base * 16)

        self.up4 = nn.ConvTranspose2d(base * 16, base * 8, kernel_size=2, stride=2)
        self.dec4 = DoubleConv(base * 16, base * 8)
        self.up3 = nn.ConvTranspose2d(base * 8, base * 4, kernel_size=2, stride=2)
        self.dec3 = DoubleConv(base * 8, base * 4)
        self.up2 = nn.ConvTranspose2d(base * 4, base * 2, kernel_size=2, stride=2)
        self.dec2 = DoubleConv(base * 4, base * 2)
        self.up1 = nn.ConvTranspose2d(base * 2, base, kernel_size=2, stride=2)
        self.dec1 = DoubleConv(base * 2, base)
        self.head = nn.Conv2d(base, 1, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        e1 = self.enc1(x)
        e2 = self.enc2(self.pool(e1))
        e3 = self.enc3(self.pool(e2))
        e4 = self.enc4(self.pool(e3))
        b = self.bottleneck(self.pool(e4))

        d4 = self.dec4(torch.cat([self.up4(b), e4], dim=1))
        d3 = self.dec3(torch.cat([self.up3(d4), e3], dim=1))
        d2 = self.dec2(torch.cat([self.up2(d3), e2], dim=1))
        d1 = self.dec1(torch.cat([self.up1(d2), e1], dim=1))
        return self.head(d1)


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def dice_score(pred: np.ndarray, target: np.ndarray, eps: float = 1e-8) -> float:
    """Hard Dice between two binary masks. 1 = same lesion pixels, 0 = no overlap.

    Both-empty counts as 1: the model and the expert agree there is no lesion.
    """
    p = np.asarray(pred).astype(bool).ravel()
    t = np.asarray(target).astype(bool).ravel()
    inter = np.logical_and(p, t).sum(dtype=np.float64)
    total = p.sum(dtype=np.float64) + t.sum(dtype=np.float64)
    return float((2.0 * inter + eps) / (total + eps))


def soft_dice(probs: torch.Tensor, target: torch.Tensor, eps: float = 1.0) -> torch.Tensor:
    """Mean soft Dice over the batch. Each image counts equally.

    probs and target are (N, 1, H, W). eps=1 keeps an empty mask from
    dividing by zero and scores two empty masks as a perfect match.
    """
    dims = (1, 2, 3)
    inter = (probs * target).sum(dim=dims)
    total = probs.sum(dim=dims) + target.sum(dim=dims)
    return ((2.0 * inter + eps) / (total + eps)).mean()


def bce_dice_loss(logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """BCE asks each pixel; Dice asks whether the lesion shape overlaps.

    BCE alone is happy to call almost every pixel background, because
    background is most of the photo. Dice penalises a missed lesion.
    """
    bce = F.binary_cross_entropy_with_logits(logits, target)
    dice = soft_dice(torch.sigmoid(logits), target)
    return bce + (1.0 - dice)


def dark_pixel_mask(rgb: np.ndarray, percentile: float = config.BASELINE_DARK_PERCENTILE) -> np.ndarray:
    """Baseline: the darkest non-padding pixels are the lesion.

    rgb is H×W×3, uint8 or 0–1. Padding from pad_to_square is 0, so those
    pixels are ignored. This is the number the U-Net has to beat.
    """
    img = rgb.astype(np.float32)
    if img.max() > 1.5:
        img = img / 255.0
    gray = img.mean(axis=2)
    content = gray > 0
    if int(content.sum()) < 10:
        content = np.ones(gray.shape, dtype=bool)
    thresh = np.percentile(gray[content], percentile)
    return ((gray <= thresh) & content).astype(np.uint8)
