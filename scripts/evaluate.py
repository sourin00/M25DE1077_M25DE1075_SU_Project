"""CLI: evaluate a trained model on the RAVDESS test set.

Usage
-----
    python scripts/evaluate.py --checkpoint results/checkpoints/best.pt
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import torch
from torch.utils.data import DataLoader

from src.config import load_config
from src.data.dataset import (SERDataset, actor_split, scan_ravdess,
                              IDX_TO_EMOTION)
from src.device import get_device, device_info
from src.evaluation.metrics import (core_metrics, measure_latency,
                                    plot_confusion_matrix, predict)
from src.features.mfcc import MFCCExtractor
from src.models.cnn import build_model_from_config
from src.training.utils import ser_collate, set_seed


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config",     default="configs/config.yaml")
    ap.add_argument("--checkpoint", required=True)
    args = ap.parse_args()

    cfg = load_config(args.config)
    set_seed(cfg.training.seed)
    device = get_device(cfg.device)
    print(f"Device: {device} ({device_info(device)})")

    # ─── Data ────────────────────────────────────────────
    samples = scan_ravdess(Path(cfg.data.ravdess_root))
    _, _, te = actor_split(
        samples,
        train_ratio=cfg.split.train_ratio,
        val_ratio=cfg.split.val_ratio,
        seed=cfg.training.seed,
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
    ds = SERDataset(te, lambda p, augmenter=None: extractor(p, augmenter=augmenter),
                    augmenter=None, cache_dir=cfg.data.cache_dir)
    loader = DataLoader(ds, batch_size=cfg.training.batch_size, shuffle=False,
                        collate_fn=ser_collate)

    # ─── Model ───────────────────────────────────────────
    model = build_model_from_config(cfg)
    ck = torch.load(args.checkpoint, map_location=device)
    model.load_state_dict(ck["model_state"])
    print(f"Loaded checkpoint from epoch {ck.get('epoch', '?')} "
          f"(val_acc={ck.get('val_acc', 0):.3f})")

    y_pred, y_true, metas, _probs = predict(model, loader, device)

    class_names = [IDX_TO_EMOTION[i] for i in range(cfg.model.num_classes)]
    metrics = core_metrics(y_true, y_pred, class_names)
    print("\n=== Test-set metrics ===")
    print(f"Accuracy    : {metrics['accuracy']:.4f}")
    print(f"Macro F1    : {metrics['f1_macro']:.4f}")
    print(f"Weighted F1 : {metrics['f1_weighted']:.4f}")
    print("\n" + metrics["classification_report"])

    # Latency
    lat = measure_latency(
        model, cfg.model.in_channels,
        int(cfg.feature.max_length_s * 1000 / cfg.feature.hop_length_ms),
        device,
    )
    print(f"Inference latency (single sample, {lat['device']}): "
          f"{lat['mean_latency_ms']:.2f} ms "
          f"| throughput = {lat['throughput_sps']:.1f} samples/s")

    # ─── Save outputs ──────────────────────────────────
    fig_dir = Path(cfg.output.figure_dir)
    rep_dir = Path(cfg.output.report_dir)
    rep_dir.mkdir(parents=True, exist_ok=True)
    fig_dir.mkdir(parents=True, exist_ok=True)

    plot_confusion_matrix(
        y_true, y_pred, class_names,
        fig_dir / "confusion_matrix_test.png",
        title="Confusion Matrix (RAVDESS test set)",
    )
    print(f"Saved confusion matrix → {fig_dir / 'confusion_matrix_test.png'}")

    summary = {k: v for k, v in metrics.items() if k != "classification_report"}
    summary["latency"] = lat
    with open(rep_dir / "test_metrics.json", "w") as f:
        json.dump(summary, f, indent=2)
    with open(rep_dir / "classification_report.txt", "w") as f:
        f.write(metrics["classification_report"])
    print(f"Saved metrics → {rep_dir / 'test_metrics.json'}")


if __name__ == "__main__":
    main()
