"""Robustness evaluation.

Sweeps additive white Gaussian noise at configurable SNRs, plus a telephone-
bandwidth test (16 kHz → 8 kHz → 16 kHz) to measure degradation under
channel-mismatched conditions.
"""
from __future__ import annotations

from pathlib import Path
from typing import Callable

import librosa
import numpy as np
import torch
from sklearn.metrics import accuracy_score, f1_score
from tqdm import tqdm


def add_white_noise(y: np.ndarray, snr_db: float, rng: np.random.Generator | None = None) -> np.ndarray:
    rng = rng or np.random.default_rng(0)
    sig_power = float(np.mean(y ** 2) + 1e-10)
    noise_power = sig_power / (10 ** (snr_db / 10))
    noise = rng.standard_normal(len(y)) * np.sqrt(noise_power)
    return (y + noise).astype(np.float32)


def telephone_bandwidth(y: np.ndarray, sr: int = 16000, low_sr: int = 8000) -> np.ndarray:
    """Down-sample to 8 kHz and up-sample back to mimic narrowband telephony."""
    low  = librosa.resample(y, orig_sr=sr, target_sr=low_sr)
    back = librosa.resample(low, orig_sr=low_sr, target_sr=sr)
    # ensure same length as original
    if len(back) > len(y):
        back = back[:len(y)]
    elif len(back) < len(y):
        back = np.pad(back, (0, len(y) - len(back)))
    return back.astype(np.float32)


def _predict_on_waveforms(
    samples: list,                    # list[SERSample]
    model: torch.nn.Module,
    feature_extractor: Callable,
    device: torch.device,
    transform: Callable[[np.ndarray], np.ndarray] | None = None,
    sr: int = 16000,
    batch_size: int = 32,
) -> tuple[np.ndarray, np.ndarray]:
    """Run inference with an optional waveform transform applied before MFCC."""
    model.eval().to(device)
    y_true, y_pred = [], []
    buf_feats, buf_labels = [], []

    def flush():
        if not buf_feats:
            return
        x = torch.stack(buf_feats).to(device)
        with torch.no_grad():
            logits = model(x)
            preds = logits.argmax(dim=1).cpu().numpy()
        y_true.extend(buf_labels)
        y_pred.extend(preds.tolist())
        buf_feats.clear()
        buf_labels.clear()

    for s in tqdm(samples, desc="Robustness", leave=False):
        y, _ = librosa.load(str(s.path), sr=sr, mono=True)
        peak = float(np.max(np.abs(y))) or 1.0
        y = (y / peak).astype(np.float32)
        if transform is not None:
            y = transform(y)
        feat = feature_extractor(s.path, waveform=y)
        buf_feats.append(torch.from_numpy(feat).float())
        buf_labels.append(s.label)
        if len(buf_feats) >= batch_size:
            flush()
    flush()
    return np.array(y_true), np.array(y_pred)


def noise_sweep(
    samples: list,
    model: torch.nn.Module,
    feature_extractor: Callable,
    device: torch.device,
    snrs_db: list[float],
    sr: int = 16000,
    batch_size: int = 32,
    seed: int = 0,
) -> list[dict]:
    """Evaluate accuracy at each SNR."""
    rng = np.random.default_rng(seed)
    rows = []
    # clean baseline
    y_true, y_pred = _predict_on_waveforms(
        samples, model, feature_extractor, device,
        transform=None, sr=sr, batch_size=batch_size,
    )
    rows.append({
        "condition": "clean",
        "snr_db":    None,
        "accuracy":  float(accuracy_score(y_true, y_pred)),
        "f1_macro":  float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
    })

    for snr in snrs_db:
        def tf(y, s=snr):
            return add_white_noise(y, s, rng=rng)
        y_true, y_pred = _predict_on_waveforms(
            samples, model, feature_extractor, device,
            transform=tf, sr=sr, batch_size=batch_size,
        )
        rows.append({
            "condition": f"noise_{snr}dB",
            "snr_db":    snr,
            "accuracy":  float(accuracy_score(y_true, y_pred)),
            "f1_macro":  float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        })
    return rows


def bandwidth_test(
    samples: list,
    model: torch.nn.Module,
    feature_extractor: Callable,
    device: torch.device,
    sr: int = 16000,
    batch_size: int = 32,
) -> dict:
    """Evaluate accuracy after 8 kHz resampling round-trip."""
    y_true, y_pred = _predict_on_waveforms(
        samples, model, feature_extractor, device,
        transform=lambda y: telephone_bandwidth(y, sr=sr, low_sr=8000),
        sr=sr, batch_size=batch_size,
    )
    return {
        "condition": "telephone_8kHz",
        "accuracy":  float(accuracy_score(y_true, y_pred)),
        "f1_macro":  float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
    }


def plot_noise_curve(rows: list[dict], out_path: Path) -> None:
    """Accuracy vs. SNR curve (with clean baseline as a dashed line)."""
    import matplotlib.pyplot as plt
    import pandas as pd

    df = pd.DataFrame(rows)
    noise_df = df[df["snr_db"].notnull()].sort_values("snr_db")
    clean_acc = float(df[df["condition"] == "clean"]["accuracy"].iloc[0])

    fig, ax = plt.subplots(figsize=(7, 5))
    ax.plot(noise_df["snr_db"], noise_df["accuracy"], marker="o",
            color="#2176AE", linewidth=2, label="accuracy")
    ax.plot(noise_df["snr_db"], noise_df["f1_macro"], marker="s",
            color="#17A589", linewidth=2, label="macro-F1")
    ax.axhline(clean_acc, linestyle="--", color="#888", label=f"clean ({clean_acc:.2f})")
    ax.set_xlabel("SNR (dB)")
    ax.set_ylabel("score")
    ax.set_title("Robustness to additive white noise")
    ax.grid(alpha=0.3); ax.legend()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.tight_layout(); plt.savefig(out_path, dpi=150); plt.close(fig)
