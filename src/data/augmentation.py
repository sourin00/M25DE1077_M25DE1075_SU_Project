"""Waveform-level augmentations for training."""
from __future__ import annotations

import random

import librosa
import numpy as np


class Augmenter:
    """Probabilistic wrapper of time-stretch, pitch-shift, and additive noise."""

    def __init__(
        self,
        sample_rate: int = 16000,
        p_time_stretch: float = 0.3,
        p_pitch_shift: float = 0.3,
        p_noise: float = 0.3,
        time_stretch_range: tuple[float, float] = (0.9, 1.1),
        pitch_shift_semitones: tuple[int, int] = (-2, 2),
        noise_snr_db: tuple[float, float] = (10.0, 30.0),
        seed: int | None = None,
    ):
        self.sr = sample_rate
        self.p_ts = p_time_stretch
        self.p_ps = p_pitch_shift
        self.p_no = p_noise
        self.ts_range = time_stretch_range
        self.ps_range = pitch_shift_semitones
        self.snr_range = noise_snr_db
        self.rng = random.Random(seed)
        self.np_rng = np.random.default_rng(seed)

    # ─── Individual transforms ──────────────────────────────
    def _time_stretch(self, y: np.ndarray) -> np.ndarray:
        rate = self.rng.uniform(*self.ts_range)
        return librosa.effects.time_stretch(y, rate=rate)

    def _pitch_shift(self, y: np.ndarray) -> np.ndarray:
        n_steps = self.rng.uniform(*self.ps_range)
        return librosa.effects.pitch_shift(y, sr=self.sr, n_steps=n_steps)

    def _add_noise(self, y: np.ndarray) -> np.ndarray:
        snr_db = self.rng.uniform(*self.snr_range)
        sig_power = float(np.mean(y ** 2) + 1e-10)
        noise_power = sig_power / (10 ** (snr_db / 10))
        noise = self.np_rng.standard_normal(len(y)) * np.sqrt(noise_power)
        return y + noise.astype(y.dtype)

    # ─── Pipeline ──────────────────────────────────────────
    def __call__(self, y: np.ndarray) -> np.ndarray:
        if self.rng.random() < self.p_ts:
            try:
                y = self._time_stretch(y)
            except Exception:
                pass
        if self.rng.random() < self.p_ps:
            try:
                y = self._pitch_shift(y)
            except Exception:
                pass
        if self.rng.random() < self.p_no:
            y = self._add_noise(y)
        return y.astype(np.float32)
