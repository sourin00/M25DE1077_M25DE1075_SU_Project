"""CLI: generate Grad-CAM visualisations for sample predictions.

Usage
-----
    python scripts/explain.py --checkpoint results/checkpoints/best.pt --n-samples 8
"""
from __future__ import annotations

import argparse
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import torch

from src.config import load_config
from src.data.dataset import (IDX_TO_EMOTION, actor_split, scan_ravdess)
from src.device import get_device
from src.explainability.gradcam import (GradCAM1D, get_last_conv,
                                        overlay_cam_on_features)
from src.features.mfcc import MFCCExtractor
from src.models.cnn import build_model_from_config
from src.training.utils import set_seed


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/config.yaml")
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--n-samples", type=int, default=8,
                    help="Number of test samples to visualise (one per class ideal).")
    args = ap.parse_args()

    cfg = load_config(args.config)
    set_seed(cfg.training.seed)
    device = get_device(cfg.device)

    samples = scan_ravdess(Path(cfg.data.ravdess_root))
    _, _, te = actor_split(
        samples, train_ratio=cfg.split.train_ratio,
        val_ratio=cfg.split.val_ratio, seed=cfg.training.seed,
    )

    # Pick one sample per emotion if possible
    by_emotion: dict[str, list] = {}
    for s in te:
        by_emotion.setdefault(s.emotion, []).append(s)
    picks = []
    for emo, lst in by_emotion.items():
        random.seed(cfg.training.seed)
        picks.append(random.choice(lst))
    picks = picks[:args.n_samples]
    print(f"Visualising {len(picks)} samples (one per emotion class).")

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

    model = build_model_from_config(cfg).to(device)
    ck = torch.load(args.checkpoint, map_location=device)
    model.load_state_dict(ck["model_state"])
    model.eval()

    cam = GradCAM1D(model, target_layer=get_last_conv(model))

    out_dir = Path(cfg.output.figure_dir) / "gradcam"
    out_dir.mkdir(parents=True, exist_ok=True)

    for s in picks:
        feat = extractor(s.path)
        x = torch.from_numpy(feat).float().unsqueeze(0).to(device)
        heat = cam(x)
        with torch.no_grad():
            pred_idx = int(model(x).argmax(dim=1).item())
        pred_name = IDX_TO_EMOTION[pred_idx]
        true_name = s.emotion
        fname = out_dir / f"gradcam_true-{true_name}_pred-{pred_name}_actor{s.actor_id:02d}.png"
        overlay_cam_on_features(
            feat, heat, fname,
            title=f"True: {true_name}  |  Predicted: {pred_name}  |  Actor {s.actor_id} ({s.gender})",
            class_name=pred_name,
        )
        print(f"  saved {fname.name}")

    cam.close()
    print(f"\nAll Grad-CAM plots → {out_dir}")


if __name__ == "__main__":
    main()
