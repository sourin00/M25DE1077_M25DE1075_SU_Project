"""Standard classification metrics: accuracy, F1, confusion matrix, latency."""
from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score,
                             precision_score, recall_score, classification_report)


@torch.no_grad()
def predict(model, loader: DataLoader, device: torch.device):
    """Run inference → returns (preds, labels, metas, probs)."""
    model.eval().to(device)
    all_preds, all_labels, all_metas, all_probs = [], [], [], []

    for feats, labels, metas in tqdm(loader, desc="Predicting", leave=False):
        feats = feats.to(device)
        logits = model(feats)
        probs = torch.softmax(logits, dim=1).cpu().numpy()
        preds = probs.argmax(axis=1)
        all_preds.append(preds)
        all_labels.append(labels.numpy())
        all_probs.append(probs)
        all_metas.extend(metas)

    return (
        np.concatenate(all_preds),
        np.concatenate(all_labels),
        all_metas,
        np.concatenate(all_probs),
    )


def core_metrics(y_true: np.ndarray, y_pred: np.ndarray, class_names: list[str]) -> dict:
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "f1_macro": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "f1_weighted": float(f1_score(y_true, y_pred, average="weighted", zero_division=0)),
        "precision_macro": float(precision_score(y_true, y_pred, average="macro", zero_division=0)),
        "recall_macro": float(recall_score(y_true, y_pred, average="macro", zero_division=0)),
        "per_class_f1": f1_score(y_true, y_pred, average=None, labels=list(range(len(class_names))), zero_division=0).tolist(),
        "class_names": class_names,
        "classification_report": classification_report(
            y_true, y_pred, target_names=class_names, zero_division=0,
        ),
    }


def plot_confusion_matrix(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    class_names: list[str],
    out_path: Path,
    title: str = "Confusion Matrix",
    normalize: bool = True,
) -> None:
    import matplotlib.pyplot as plt
    import seaborn as sns

    cm = confusion_matrix(y_true, y_pred, labels=list(range(len(class_names))))
    if normalize:
        with np.errstate(all="ignore"):
            cm = cm.astype(float) / cm.sum(axis=1, keepdims=True)
        cm = np.nan_to_num(cm)

    fig, ax = plt.subplots(figsize=(8, 7))
    sns.heatmap(
        cm, annot=True, fmt=".2f" if normalize else "d",
        cmap="Blues", xticklabels=class_names, yticklabels=class_names,
        cbar_kws={"label": "proportion" if normalize else "count"}, ax=ax,
    )
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title(title)
    plt.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_path, dpi=150)
    plt.close(fig)


def measure_latency(model, in_channels: int, seq_len: int, device: torch.device,
                    n_warmup: int = 20, n_runs: int = 200) -> dict:
    """Per-sample inference latency."""
    model.eval().to(device)
    x = torch.randn(1, in_channels, seq_len, device=device)

    # warm-up
    with torch.no_grad():
        for _ in range(n_warmup):
            _ = model(x)

    if device.type == "cuda":
        torch.cuda.synchronize()
    if device.type == "mps":
        torch.mps.synchronize()

    t0 = time.perf_counter()
    with torch.no_grad():
        for _ in range(n_runs):
            _ = model(x)
    if device.type == "cuda":
        torch.cuda.synchronize()
    if device.type == "mps":
        torch.mps.synchronize()
    elapsed = time.perf_counter() - t0
    mean_ms = elapsed * 1000 / n_runs
    return {"mean_latency_ms": mean_ms, "throughput_sps": 1000 / mean_ms,
            "device": str(device)}
