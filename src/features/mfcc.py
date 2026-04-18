"""MFCC + delta + delta-delta feature extraction.

Produces features of shape (C, T) where:
    C = 3 × n_mfcc   (when use_deltas=True)
    T = number of frames padded/truncated to max_length_s · sr / hop_length
"""
from __future__ import annotations

from pathlib import Path

import librosa
import numpy as np


class MFCCExtractor:
    def __init__(
        self,
        sample_rate: int = 16000,
        n_mfcc: int = 40,
        n_fft: int = 512,
        win_length_ms: float = 25.0,
        hop_length_ms: float = 10.0,
        n_mels: int = 80,
        use_deltas: bool = True,
        max_length_s: float = 3.0,
    ):
        self.sr = sample_rate
        self.n_mfcc = n_mfcc
        self.n_fft = n_fft
        self.win_length = int(sample_rate * win_length_ms / 1000)
        self.hop_length = int(sample_rate * hop_length_ms / 1000)
        self.n_mels = n_mels
        self.use_deltas = use_deltas
        self.target_frames = int(max_length_s * 1000 / hop_length_ms)

    # ─────────────────────────────────────────────
    def _load(self, path: str | Path) -> np.ndarray:
        y, _ = librosa.load(str(path), sr=self.sr, mono=True)
        # normalise peak amplitude
        peak = float(np.max(np.abs(y))) or 1.0
        return (y / peak).astype(np.float32)

    def _mfcc(self, y: np.ndarray) -> np.ndarray:
        mfcc = librosa.feature.mfcc(
            y=y,
            sr=self.sr,
            n_mfcc=self.n_mfcc,
            n_fft=self.n_fft,
            win_length=self.win_length,
            hop_length=self.hop_length,
            n_mels=self.n_mels,
            window="hamming",
        )  # shape (n_mfcc, T)
        if self.use_deltas:
            d1 = librosa.feature.delta(mfcc, order=1)
            d2 = librosa.feature.delta(mfcc, order=2)
            mfcc = np.concatenate([mfcc, d1, d2], axis=0)  # (3*n_mfcc, T)
        return mfcc.astype(np.float32)

    @staticmethod
    def _pad_or_truncate(feat: np.ndarray, target: int) -> np.ndarray:
        c, t = feat.shape
        if t == target:
            return feat
        if t > target:
            # centre-crop
            start = (t - target) // 2
            return feat[:, start:start + target]
        # pad right with zeros
        pad = np.zeros((c, target - t), dtype=feat.dtype)
        return np.concatenate([feat, pad], axis=1)

    @staticmethod
    def _normalise(feat: np.ndarray) -> np.ndarray:
        """Per-utterance z-score normalisation per coefficient."""
        mu  = feat.mean(axis=1, keepdims=True)
        std = feat.std(axis=1, keepdims=True) + 1e-8
        return (feat - mu) / std

    # ─────────────────────────────────────────────
    def __call__(
        self,
        path: str | Path,
        augmenter=None,
        waveform: np.ndarray | None = None,
    ) -> np.ndarray:
        """Extract normalised, fixed-length feature tensor.

        Args:
            path: audio file path.
            augmenter: optional waveform augmenter (callable).
            waveform: optional pre-loaded waveform (for noise-robustness tests).
        """
        y = self._load(path) if waveform is None else waveform.astype(np.float32)
        if augmenter is not None:
            y = augmenter(y)
        feat = self._mfcc(y)
        feat = self._pad_or_truncate(feat, self.target_frames)
        feat = self._normalise(feat)
        return feat
