"""CLI: download RAVDESS and/or CREMA-D.

Usage
-----
    python scripts/download_data.py --dataset ravdess
    python scripts/download_data.py --dataset crema-d
    python scripts/download_data.py --dataset both
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.config import load_config                 # noqa: E402
from src.data.download import download_ravdess, download_cremad  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", choices=["ravdess", "crema-d", "both"], default="ravdess")
    ap.add_argument("--config",  default="configs/config.yaml")
    args = ap.parse_args()

    cfg = load_config(args.config)

    if args.dataset in ("ravdess", "both"):
        download_ravdess(Path(cfg.data.ravdess_root))
    if args.dataset in ("crema-d", "both"):
        download_cremad(Path(cfg.data.cremad_root))


if __name__ == "__main__":
    main()
