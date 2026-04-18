"""Misc training utilities."""
from __future__ import annotations

import json
import random
from pathlib import Path

import numpy as np
import torch
from torch.utils.data._utils.collate import default_collate


def set_seed(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def ser_collate(batch):
    """Collate (feat_tensor, label, meta_dict) triplets.

    PyTorch's default collate does not like heterogeneous dict values,
    so we stack tensors & labels but keep the meta as a list of dicts.
    """
    feats  = torch.stack([b[0] for b in batch], dim=0)
    labels = torch.tensor([b[1] for b in batch], dtype=torch.long)
    metas  = [b[2] for b in batch]
    return feats, labels, metas


def plot_history(history_json: Path, out_path: Path) -> None:
    """Plot training and validation loss / accuracy curves."""
    import matplotlib.pyplot as plt

    with open(history_json) as f:
        epochs = json.load(f)

    ep = [e["epoch"] for e in epochs]
    tl = [e["train_loss"] for e in epochs]
    vl = [e["val_loss"]   for e in epochs]
    ta = [e["train_acc"]  for e in epochs]
    va = [e["val_acc"]    for e in epochs]

    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    axes[0].plot(ep, tl, label="train"); axes[0].plot(ep, vl, label="val")
    axes[0].set_title("Loss"); axes[0].set_xlabel("Epoch"); axes[0].legend()
    axes[0].grid(alpha=0.3)

    axes[1].plot(ep, ta, label="train"); axes[1].plot(ep, va, label="val")
    axes[1].set_title("Accuracy"); axes[1].set_xlabel("Epoch"); axes[1].legend()
    axes[1].grid(alpha=0.3)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close(fig)
