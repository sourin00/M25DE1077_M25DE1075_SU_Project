"""CLI: fairness analysis by gender (and extendable to age).

Usage
-----
    python scripts/fairness_analysis.py --checkpoint results/checkpoints/best.pt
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
from src.data.dataset import (SERDataset, actor_split, scan_ravdess,
                              IDX_TO_EMOTION)
from src.device import get_device
from src.evaluation.fairness import (fairness_report, plot_subgroup_comparison,
                                     save_fairness_report)
from src.evaluation.metrics import predict
from src.features.mfcc import MFCCExtractor
from src.models.cnn import build_model_from_config
from src.training.utils import ser_collate, set_seed


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/config.yaml")
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--threshold", type=float, default=0.05,
                    help="Gap above which mitigation is recommended.")
    args = ap.parse_args()

    cfg = load_config(args.config)
    set_seed(cfg.training.seed)
    device = get_device(cfg.device)

    samples = scan_ravdess(Path(cfg.data.ravdess_root))
    _, _, te = actor_split(
        samples, train_ratio=cfg.split.train_ratio,
        val_ratio=cfg.split.val_ratio, seed=cfg.training.seed,
    )
    print(f"Test set: {len(te)} samples  "
          f"(male={sum(1 for s in te if s.gender=='male')}, "
          f"female={sum(1 for s in te if s.gender=='female')})")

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

    model = build_model_from_config(cfg)
    ck = torch.load(args.checkpoint, map_location=device)
    model.load_state_dict(ck["model_state"])

    y_pred, y_true, metas, _ = predict(model, loader, device)
    class_names = [IDX_TO_EMOTION[i] for i in range(cfg.model.num_classes)]

    # ─── Gender fairness ────────────────────────────────
    report = fairness_report(
        y_true, y_pred, metas, class_names,
        attribute="gender", threshold=args.threshold,
    )
    print("\n=== Gender fairness ===")
    print(report["subgroup_table"].to_string(index=False))
    print(f"\nAccuracy gap (max-min): {report['accuracy_gap']:.4f}")
    print(f"Macro-F1 gap (max-min): {report['f1_macro_gap']:.4f}")
    print(f"Demographic Parity max gap : "
          f"{report['demographic_parity']['max_gap']:.4f}")
    print(f"Equalized Odds TPR gap mean: "
          f"{report['equalized_odds']['tpr_gap_mean']:.4f}")
    print(f"Equalized Odds FPR gap mean: "
          f"{report['equalized_odds']['fpr_gap_mean']:.4f}")

    if report["mitigation_recommended"]:
        print(f"\n⚠️  Gap exceeds threshold ({args.threshold:.2f}). "
              "Consider loss re-weighting or adversarial debiasing.")
    else:
        print(f"\n✅ All subgroup gaps within ±{args.threshold:.2f}.")

    rep_dir = Path(cfg.output.report_dir) / "fairness"
    fig_dir = Path(cfg.output.figure_dir) / "fairness"
    save_fairness_report(report, rep_dir)
    plot_subgroup_comparison(report["subgroup_table"], "gender",
                             fig_dir / "subgroup_gender.png")
    print(f"\nSaved → {rep_dir}")
    print(f"Saved → {fig_dir / 'subgroup_gender.png'}")


if __name__ == "__main__":
    main()
