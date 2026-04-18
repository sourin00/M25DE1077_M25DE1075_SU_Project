"""CLI: train LightCNN on RAVDESS.

Usage
-----
    python scripts/train.py
    python scripts/train.py --config configs/config.yaml
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import torch
from torch.utils.data import DataLoader

from src.config import load_config
from src.data.augmentation import Augmenter
from src.data.dataset import (SERDataset, actor_split, save_split_manifest,
                              scan_ravdess, IDX_TO_EMOTION)
from src.device import device_info, get_device
from src.features.mfcc import MFCCExtractor
from src.models.cnn import build_model_from_config
from src.training.train import train
from src.training.utils import plot_history, ser_collate, set_seed


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/config.yaml")
    args = ap.parse_args()

    cfg = load_config(args.config)
    set_seed(cfg.training.seed)

    device = get_device(cfg.device)
    print(f"Device: {device} ({device_info(device)})")

    # ─── Data ────────────────────────────────────────────
    ravdess_root = Path(cfg.data.ravdess_root)
    samples = scan_ravdess(ravdess_root)
    if not samples:
        raise FileNotFoundError(
            f"No RAVDESS samples under {ravdess_root}. "
            f"Run: python scripts/download_data.py --dataset ravdess"
        )
    print(f"Loaded {len(samples)} RAVDESS samples.")

    tr, val, te = actor_split(
        samples,
        train_ratio=cfg.split.train_ratio,
        val_ratio=cfg.split.val_ratio,
        seed=cfg.training.seed,
    )
    print(f"Split (actor-disjoint): train={len(tr)} | val={len(val)} | test={len(te)}")
    save_split_manifest(
        {"train": tr, "val": val, "test": te},
        Path(cfg.data.splits) / "ravdess_splits.json",
    )

    # ─── Features ────────────────────────────────────────
    extractor = MFCCExtractor(
        sample_rate=cfg.feature.sample_rate,
        n_mfcc=cfg.feature.n_mfcc,
        n_fft=cfg.feature.n_fft,
        win_length_ms=cfg.feature.win_length_ms,
        hop_length_ms=cfg.feature.hop_length_ms,
        n_mels=cfg.feature.n_mels,
        use_deltas=cfg.feature.use_deltas,
        max_length_s=cfg.feature.max_length_s,
    )

    aug = None
    if cfg.augmentation.enabled:
        aug = Augmenter(
            sample_rate=cfg.feature.sample_rate,
            p_time_stretch=cfg.augmentation.p_time_stretch,
            p_pitch_shift=cfg.augmentation.p_pitch_shift,
            p_noise=cfg.augmentation.p_noise,
            time_stretch_range=tuple(cfg.augmentation.time_stretch_range),
            pitch_shift_semitones=tuple(cfg.augmentation.pitch_shift_semitones),
            noise_snr_db=tuple(cfg.augmentation.noise_snr_db),
            seed=cfg.training.seed,
        )

    # Feature extractor needs to support waveform= kw for augmentation in dataset
    def extract(path, augmenter=None):
        return extractor(path, augmenter=augmenter)

    train_ds = SERDataset(tr,  extract, augmenter=aug,  cache_dir=cfg.data.cache_dir)
    val_ds   = SERDataset(val, extract, augmenter=None, cache_dir=cfg.data.cache_dir)

    train_loader = DataLoader(
        train_ds, batch_size=cfg.training.batch_size, shuffle=True,
        num_workers=0, collate_fn=ser_collate, pin_memory=(device.type == "cuda"),
    )
    val_loader = DataLoader(
        val_ds, batch_size=cfg.training.batch_size, shuffle=False,
        num_workers=0, collate_fn=ser_collate, pin_memory=(device.type == "cuda"),
    )

    # ─── Model ───────────────────────────────────────────
    model = build_model_from_config(cfg)
    print(f"Model: LightCNN  |  params = {model.count_parameters():,}")

    # ─── Train ───────────────────────────────────────────
    history = train(
        model, train_loader, val_loader, device,
        num_epochs=cfg.training.num_epochs,
        learning_rate=cfg.training.learning_rate,
        weight_decay=cfg.training.weight_decay,
        scheduler_factor=cfg.training.scheduler_factor,
        scheduler_patience=cfg.training.scheduler_patience,
        early_stopping_patience=cfg.training.early_stopping_patience,
        grad_clip=cfg.training.grad_clip,
        checkpoint_dir=cfg.output.checkpoint_dir,
        log_dir=cfg.output.log_dir,
    )

    # ─── Plot ───────────────────────────────────────────
    fig_dir = Path(cfg.output.figure_dir); fig_dir.mkdir(parents=True, exist_ok=True)
    plot_history(Path(cfg.output.log_dir) / "history.json",
                 fig_dir / "training_curves.png")
    print(f"Saved training curves → {fig_dir / 'training_curves.png'}")


if __name__ == "__main__":
    main()
