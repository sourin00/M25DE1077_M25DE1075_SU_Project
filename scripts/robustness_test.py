"""CLI: robustness evaluation (noise SNR sweep + 8 kHz bandwidth).

Usage
-----
    python scripts/robustness_test.py --checkpoint results/checkpoints/best.pt
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import pandas as pd
import torch

from src.config import load_config
from src.data.dataset import actor_split, scan_ravdess
from src.device import get_device
from src.evaluation.robustness import (bandwidth_test, noise_sweep,
                                       plot_noise_curve)
from src.features.mfcc import MFCCExtractor
from src.models.cnn import build_model_from_config
from src.training.utils import set_seed


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/config.yaml")
    ap.add_argument("--checkpoint", required=True)
    args = ap.parse_args()

    cfg = load_config(args.config)
    set_seed(cfg.training.seed)
    device = get_device(cfg.device)

    samples = scan_ravdess(Path(cfg.data.ravdess_root))
    _, _, te = actor_split(
        samples, train_ratio=cfg.split.train_ratio,
        val_ratio=cfg.split.val_ratio, seed=cfg.training.seed,
    )
    print(f"Test set: {len(te)} samples")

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

    model = build_model_from_config(cfg)
    ck = torch.load(args.checkpoint, map_location=device)
    model.load_state_dict(ck["model_state"])

    print("\n=== Noise SNR sweep ===")
    rows = noise_sweep(
        te, model, extractor, device,
        snrs_db=list(cfg.robustness.noise_snrs_db),
        sr=cfg.feature.sample_rate,
        batch_size=cfg.training.batch_size,
    )
    df = pd.DataFrame(rows)
    print(df.to_string(index=False))

    if cfg.robustness.test_bandwidth_8k:
        print("\n=== Telephone bandwidth (8 kHz) test ===")
        bw = bandwidth_test(
            te, model, extractor, device,
            sr=cfg.feature.sample_rate,
            batch_size=cfg.training.batch_size,
        )
        print(bw)
        rows.append(bw)

    rep_dir = Path(cfg.output.report_dir) / "robustness"
    fig_dir = Path(cfg.output.figure_dir) / "robustness"
    rep_dir.mkdir(parents=True, exist_ok=True)
    fig_dir.mkdir(parents=True, exist_ok=True)

    pd.DataFrame(rows).to_csv(rep_dir / "robustness_results.csv", index=False)
    with open(rep_dir / "robustness_results.json", "w") as f:
        json.dump(rows, f, indent=2)
    plot_noise_curve(rows, fig_dir / "noise_sweep.png")
    print(f"\nSaved → {rep_dir / 'robustness_results.csv'}")
    print(f"Saved → {fig_dir / 'noise_sweep.png'}")


if __name__ == "__main__":
    main()
