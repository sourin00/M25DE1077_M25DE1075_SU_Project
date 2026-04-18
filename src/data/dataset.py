"""Dataset classes for RAVDESS and CREMA-D.

RAVDESS filename schema: 03-01-06-01-02-01-12.wav
    [modality]-[vocal_channel]-[emotion]-[intensity]-[statement]-[repetition]-[actor]

    emotion: 01 neutral · 02 calm · 03 happy · 04 sad · 05 angry
             06 fearful · 07 disgust · 08 surprised
    intensity: 01 normal · 02 strong
    actor:   odd = male, even = female
"""
from __future__ import annotations

import json
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import numpy as np
import torch
from torch.utils.data import Dataset

# ─── Label tables ─────────────────────────────────────────────────
RAVDESS_EMOTIONS = {
    "01": "neutral",
    "02": "calm",
    "03": "happy",
    "04": "sad",
    "05": "angry",
    "06": "fearful",
    "07": "disgust",
    "08": "surprised",
}
EMOTION_TO_IDX = {e: i for i, e in enumerate(RAVDESS_EMOTIONS.values())}
IDX_TO_EMOTION = {i: e for e, i in EMOTION_TO_IDX.items()}

# CREMA-D uses a 6-way emotion code embedded in the filename:
# 1001_DFA_ANG_XX.wav  → ANG, HAP, NEU, SAD, FEA, DIS
CREMAD_LABELS = {
    "NEU": "neutral",
    "HAP": "happy",
    "SAD": "sad",
    "ANG": "angry",
    "FEA": "fearful",
    "DIS": "disgust",
}


@dataclass
class SERSample:
    """Single labelled audio sample."""
    path: Path
    emotion: str            # textual label
    label: int              # integer index
    actor_id: int
    gender: str             # 'male' / 'female'
    intensity: str = "normal"
    dataset: str = "ravdess"

    @property
    def age_group(self) -> str:
        """Coarse age bucket (not available in RAVDESS — used as placeholder).

        We cannot recover real actor ages from RAVDESS; treat all actors as
        'adult'. If the user extends to IEMOCAP/MSP-Improv, age can be filled.
        """
        return "adult"


# ─── RAVDESS parsing ──────────────────────────────────────────────
def parse_ravdess_filename(path: Path) -> dict | None:
    """Parse RAVDESS filename → metadata dict. Returns None on mismatch."""
    stem = path.stem
    parts = stem.split("-")
    if len(parts) != 7:
        return None
    modality, _voc, emo, intens, _stmt, _rep, actor = parts
    if modality != "03":  # audio-only
        return None
    if emo not in RAVDESS_EMOTIONS:
        return None
    try:
        actor_id = int(actor)
    except ValueError:
        return None
    return {
        "emotion_str": RAVDESS_EMOTIONS[emo],
        "label": EMOTION_TO_IDX[RAVDESS_EMOTIONS[emo]],
        "intensity": "strong" if intens == "02" else "normal",
        "actor_id": actor_id,
        "gender": "male" if actor_id % 2 == 1 else "female",
    }


def scan_ravdess(root: Path) -> list[SERSample]:
    """Collect all valid RAVDESS speech WAVs."""
    root = Path(root)
    samples: list[SERSample] = []
    for wav in root.rglob("*.wav"):
        meta = parse_ravdess_filename(wav)
        if meta is None:
            continue
        samples.append(SERSample(
            path=wav,
            emotion=meta["emotion_str"],
            label=meta["label"],
            actor_id=meta["actor_id"],
            gender=meta["gender"],
            intensity=meta["intensity"],
            dataset="ravdess",
        ))
    return samples


def scan_cremad(root: Path) -> list[SERSample]:
    """Collect all CREMA-D WAVs from AudioWAV/."""
    audiowav = Path(root) / "AudioWAV"
    samples: list[SERSample] = []
    if not audiowav.exists():
        return samples
    for wav in sorted(audiowav.glob("*.wav")):
        parts = wav.stem.split("_")   # 1001_DFA_ANG_XX
        if len(parts) < 3:
            continue
        speaker_id, _, emo_code = parts[0], parts[1], parts[2]
        if emo_code not in CREMAD_LABELS:
            continue
        emo_name = CREMAD_LABELS[emo_code]
        if emo_name not in EMOTION_TO_IDX:
            continue
        try:
            actor_id = int(speaker_id)
        except ValueError:
            continue
        samples.append(SERSample(
            path=wav,
            emotion=emo_name,
            label=EMOTION_TO_IDX[emo_name],
            actor_id=actor_id,
            gender="unknown",   # CREMA-D gender can be looked up from demographics CSV
            dataset="cremad",
        ))
    return samples


# ─── Actor-level splits ───────────────────────────────────────────
def actor_split(
    samples: Sequence[SERSample],
    train_ratio: float = 0.8,
    val_ratio: float = 0.1,
    seed: int = 42,
) -> tuple[list[SERSample], list[SERSample], list[SERSample]]:
    """Split by actor so no speaker appears in two splits."""
    actors = sorted({s.actor_id for s in samples})
    rng = random.Random(seed)
    rng.shuffle(actors)
    n = len(actors)
    n_tr = int(n * train_ratio)
    n_val = int(n * val_ratio)
    train_actors = set(actors[:n_tr])
    val_actors = set(actors[n_tr:n_tr + n_val])
    # rest goes to test
    test_actors = set(actors[n_tr + n_val:])

    tr  = [s for s in samples if s.actor_id in train_actors]
    val = [s for s in samples if s.actor_id in val_actors]
    te  = [s for s in samples if s.actor_id in test_actors]
    return tr, val, te


def save_split_manifest(splits: dict[str, list[SERSample]], path: Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    serial = {
        name: [
            {"path": str(s.path), "emotion": s.emotion, "label": s.label,
             "actor_id": s.actor_id, "gender": s.gender, "intensity": s.intensity,
             "dataset": s.dataset}
            for s in lst
        ]
        for name, lst in splits.items()
    }
    with open(path, "w") as f:
        json.dump(serial, f, indent=2)


# ─── PyTorch Dataset ──────────────────────────────────────────────
class SERDataset(Dataset):
    """PyTorch dataset returning (features, label) pairs.

    Features are pre-computed MFCC + Δ + ΔΔ arrays of shape (C, T).
    """

    def __init__(
        self,
        samples: list[SERSample],
        feature_extractor,           # callable: path → np.ndarray
        augmenter=None,              # optional callable: waveform → waveform
        cache_dir: str | None = None,
    ):
        self.samples = samples
        self.feature_extractor = feature_extractor
        self.augmenter = augmenter
        self.cache_dir = Path(cache_dir) if cache_dir else None
        if self.cache_dir:
            self.cache_dir.mkdir(parents=True, exist_ok=True)

    def __len__(self) -> int:
        return len(self.samples)

    def _cache_key(self, sample: SERSample) -> Path | None:
        if not self.cache_dir:
            return None
        safe = f"{sample.dataset}_{sample.path.stem}.npy"
        return self.cache_dir / safe

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, int, dict]:
        s = self.samples[idx]

        # When augmentation is enabled we cannot use the cached feature,
        # since augmentation happens on the waveform before feature extraction.
        if self.augmenter is None:
            cache = self._cache_key(s)
            if cache is not None and cache.exists():
                feat = np.load(cache)
            else:
                feat = self.feature_extractor(str(s.path))
                if cache is not None:
                    np.save(cache, feat)
        else:
            feat = self.feature_extractor(str(s.path), augmenter=self.augmenter)

        meta = {
            "actor_id": s.actor_id,
            "gender":   s.gender,
            "emotion":  s.emotion,
            "dataset":  s.dataset,
            "path":     str(s.path),
        }
        return torch.from_numpy(feat).float(), s.label, meta
