"""CLI: cross-corpus evaluation — train on RAVDESS, test on CREMA-D.

Only evaluates on the 6 emotion classes present in both datasets.

Usage
-----
    python scripts/cross_corpus_eval.py --checkpoint results/checkpoints/best.pt
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import numpy as np
import torch
from sklearn.metrics import accuracy_score, f1_score
from torch.utils.data import DataLoader

from src.config import load_config
from src.data.dataset import (CREMAD_LABELS, EMOTION_TO_IDX, IDX_TO_EMOTION,
                              SERDataset, scan_cremad)
from src.device import get_device
from src.evaluation.metrics import plot_confusion_matrix, predict
from src.features.mfcc import MFCCExtractor
from src.models.cnn import build_model_from_config
from src.training.utils import ser_collate, set_seed


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/config.yaml")
    ap.add_argument("--checkpoint", required=True)
    args = ap.parse_args()

    cfg = load_config(args.config)
    set_seed(cfg.training.seed)
    device = get_device(cfg.device)

    cremad_root = Path(cfg.data.cremad_root)
    te = scan_cremad(cremad_root)
    if not te:
        raise FileNotFoundError(
            f"No CREMA-D samples under {cremad_root}. "
            "Run: python scripts/download_data.py --dataset crema-d"
        )
    # Keep only emotions shared with RAVDESS (which is CREMA-D's full set).
    shared = set(CREMAD_LABELS.values())
    te = [s for s in te if s.emotion in shared]
    print(f"CREMA-D samples (shared emotions): {len(te)}")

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
    ds = SERDataset(te, lambda p, augmenter=None: extractor(p, augmenter=augmenter),
                    augmenter=None, cache_dir=None)    # no cache — path collides
    loader = DataLoader(ds, batch_size=cfg.training.batch_size, shuffle=False,
                        collate_fn=ser_collate)

    model = build_model_from_config(cfg)
    ck = torch.load(args.checkpoint, map_location=device)
    model.load_state_dict(ck["model_state"])

    y_pred, y_true, metas, _ = predict(model, loader, device)

    # Restrict evaluation to CREMA-D label set (6 classes).
    shared_idx = sorted({EMOTION_TO_IDX[e] for e in shared})
    mask = np.isin(y_true, shared_idx)
    y_true_shared = y_true[mask]
    y_pred_shared = y_pred[mask]

    acc = float(accuracy_score(y_true_shared, y_pred_shared))
    f1m = float(f1_score(y_true_shared, y_pred_shared, average="macro", zero_division=0))
    print("\n=== Cross-corpus (RAVDESS → CREMA-D) ===")
    print(f"Samples  : {len(y_true_shared)}")
    print(f"Accuracy : {acc:.4f}")
    print(f"Macro F1 : {f1m:.4f}")

    class_names = [IDX_TO_EMOTION[i] for i in range(cfg.model.num_classes)]

    rep_dir = Path(cfg.output.report_dir) / "cross_corpus"
    fig_dir = Path(cfg.output.figure_dir) / "cross_corpus"
    rep_dir.mkdir(parents=True, exist_ok=True)
    fig_dir.mkdir(parents=True, exist_ok=True)

    plot_confusion_matrix(
        y_true_shared, y_pred_shared, class_names,
        fig_dir / "confusion_cremad.png",
        title="Cross-corpus Confusion Matrix (CREMA-D)",
    )
    with open(rep_dir / "cross_corpus_metrics.json", "w") as f:
        json.dump({"dataset": "CREMA-D", "n_samples": int(mask.sum()),
                   "accuracy": acc, "f1_macro": f1m,
                   "evaluated_classes": sorted(shared)}, f, indent=2)
    print(f"\nSaved → {rep_dir / 'cross_corpus_metrics.json'}")
    print(f"Saved → {fig_dir / 'confusion_cremad.png'}")


if __name__ == "__main__":
    main()
