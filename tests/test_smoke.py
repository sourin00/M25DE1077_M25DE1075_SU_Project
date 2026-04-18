"""Smoke tests — do not require the real dataset.

Run with:
    pytest -q tests/
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.config import load_config                          # noqa: E402
from src.features.mfcc import MFCCExtractor                 # noqa: E402
from src.models.cnn import LightCNN, build_model_from_config # noqa: E402
from src.data.augmentation import Augmenter                 # noqa: E402
from src.explainability.gradcam import GradCAM1D, get_last_conv  # noqa: E402


def _make_dummy_wav(tmp_path, duration_s=2.0, sr=16000):
    t = np.linspace(0, duration_s, int(duration_s * sr), endpoint=False)
    y = 0.5 * np.sin(2 * np.pi * 200 * t).astype(np.float32)   # 200 Hz tone
    wav_path = tmp_path / "dummy.wav"
    import soundfile as sf
    sf.write(wav_path, y, sr)
    return wav_path


def test_config_loader():
    cfg = load_config(ROOT / "configs" / "config.yaml")
    assert cfg.feature.n_mfcc == 40
    assert cfg.model.num_classes == 8


def test_mfcc_shape(tmp_path):
    wav = _make_dummy_wav(tmp_path)
    ex = MFCCExtractor(n_mfcc=40, use_deltas=True, max_length_s=3.0)
    feat = ex(str(wav))
    assert feat.shape[0] == 120
    assert feat.shape[1] == 300      # 3 s × 100 frames/s


def test_augmenter_noise_only(tmp_path):
    aug = Augmenter(p_time_stretch=0, p_pitch_shift=0, p_noise=1.0, seed=0)
    y = np.zeros(16000, dtype=np.float32)
    y_aug = aug(y)
    # pure silence + noise should produce non-zero variance
    assert np.std(y_aug) > 0


def test_model_forward():
    cfg = load_config(ROOT / "configs" / "config.yaml")
    model = build_model_from_config(cfg)
    x = torch.randn(2, cfg.model.in_channels, 300)
    y = model(x)
    assert y.shape == (2, cfg.model.num_classes)
    assert model.count_parameters() < 2_000_000, \
        f"Model has {model.count_parameters():,} params (target <2M)"


def test_gradcam():
    cfg = load_config(ROOT / "configs" / "config.yaml")
    model = build_model_from_config(cfg).eval()
    cam = GradCAM1D(model, target_layer=get_last_conv(model))
    x = torch.randn(1, cfg.model.in_channels, 300)
    heat = cam(x)
    assert heat.shape == (300,)
    assert heat.min() >= 0.0
    assert heat.max() <= 1.0 + 1e-6
    cam.close()
