"""Lightweight 1-D CNN for speech emotion recognition.

Architecture:
    Conv1D(64)  → BN → ReLU → MaxPool(2) → Dropout
    Conv1D(128) → BN → ReLU → MaxPool(2) → Dropout
    Conv1D(256) → BN → ReLU → MaxPool(2) → Dropout
    Global Average Pooling
    Linear(256) → ReLU → Dropout
    Linear(num_classes)

Input shape:  (B, C=120, T=300)
Output shape: (B, num_classes)
Parameters: ~1.2M (well under 2M target).
"""
from __future__ import annotations

import torch
import torch.nn as nn


class ConvBlock(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, kernel: int = 3, dropout: float = 0.1):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv1d(in_ch, out_ch, kernel_size=kernel, padding=kernel // 2),
            nn.BatchNorm1d(out_ch),
            nn.ReLU(inplace=True),
            nn.MaxPool1d(kernel_size=2),
            nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class LightCNN(nn.Module):
    """Lightweight CNN for MFCC-based SER."""

    def __init__(
        self,
        in_channels: int = 120,
        num_classes: int = 8,
        filters: list[int] | tuple[int, ...] = (64, 128, 256),
        kernel_size: int = 3,
        dropout: float = 0.3,
        fc_hidden: int = 256,
    ):
        super().__init__()
        blocks: list[nn.Module] = []
        in_ch = in_channels
        for f in filters:
            blocks.append(ConvBlock(in_ch, f, kernel=kernel_size, dropout=dropout * 0.5))
            in_ch = f
        self.conv_blocks = nn.Sequential(*blocks)
        self.global_pool = nn.AdaptiveAvgPool1d(1)
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(in_ch, fc_hidden),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(fc_hidden, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.conv_blocks(x)
        x = self.global_pool(x)           # (B, C, 1)
        x = self.classifier(x)
        return x

    # helper used by Grad-CAM
    def features(self, x: torch.Tensor) -> torch.Tensor:
        return self.conv_blocks(x)

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


def build_model_from_config(cfg) -> LightCNN:
    return LightCNN(
        in_channels=cfg.model.in_channels,
        num_classes=cfg.model.num_classes,
        filters=tuple(cfg.model.filters),
        kernel_size=cfg.model.kernel_size,
        dropout=cfg.model.dropout,
        fc_hidden=cfg.model.fc_hidden,
    )
