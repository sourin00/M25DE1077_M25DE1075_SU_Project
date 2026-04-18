# Speech Emotion Recognition (SER) — MFCC + Lightweight CNN

**A Bias-Aware Evaluation Study on the RAVDESS Dataset**

Speech Understanding Course Project
- Sourin Ghosh (M25DE1077)
- Pramod Behera (M25DE1075)

---

## Overview

A lightweight CNN (< 2M parameters) for 8-class speech emotion recognition on RAVDESS, with systematic **fairness** evaluation (gender / age), **robustness** testing (noise, bandwidth), **explainability** (Grad-CAM), and **cross-corpus generalisation** on CREMA-D.

## Project Structure

```
M25DE1077_M25DE1075_SU_Project/
├── configs/config.yaml          # All hyperparameters and paths
├── src/
│   ├── data/                    # Dataset classes, download, augmentation
│   ├── features/                # MFCC + Δ + ΔΔ extraction
│   ├── models/                  # Lightweight CNN architecture
│   ├── training/                # Training loop + utilities
│   ├── evaluation/              # Metrics, fairness, robustness
│   └── explainability/          # Grad-CAM visualisations
├── scripts/                     # CLI entry points
│   ├── download_data.py
│   ├── train.py
│   ├── evaluate.py
│   ├── fairness_analysis.py
│   ├── robustness_test.py
│   ├── cross_corpus_eval.py
│   └── explain.py
├── results/                     # Outputs (checkpoints, figures, reports)
├── tests/                       # Unit tests
└── notebooks/                   # Optional exploration
```

## Setup (Apple Silicon)

Python 3.10 is recommended (avoid 3.12 due to torchaudio compatibility issues).

```bash
# 1. Clone the repo
git clone https://github.com/sourin00/M25DE1077_M25DE1075_SU_Project.git
cd M25DE1077_M25DE1075_SU_Project

# 2. Create Python 3.10 venv (using pyenv or conda)
python3.10 -m venv .venv
source .venv/bin/activate

# 3. Install dependencies
pip install --upgrade pip
pip install -r requirements.txt

# 4. Verify MPS (Apple Silicon GPU) is available
python -c "import torch; print('MPS available:', torch.backends.mps.is_available())"
```


## Quick Start

```bash
# 1. Download RAVDESS (~200 MB) and optionally CREMA-D
python scripts/download_data.py --dataset ravdess
python scripts/download_data.py --dataset crema-d       # optional, for cross-corpus

# 2. Train the model (~10-15 min on M4 Max)
python scripts/train.py

# 3. Evaluate on the held-out test set
python scripts/evaluate.py --checkpoint results/checkpoints/best.pt

# 4. Fairness analysis (per-gender, per-age)
python scripts/fairness_analysis.py --checkpoint results/checkpoints/best.pt

# 5. Robustness testing (noise + bandwidth)
python scripts/robustness_test.py --checkpoint results/checkpoints/best.pt

# 6. Cross-corpus evaluation on CREMA-D
python scripts/cross_corpus_eval.py --checkpoint results/checkpoints/best.pt

# 7. Generate Grad-CAM visualisations
python scripts/explain.py --checkpoint results/checkpoints/best.pt --n-samples 8
```

All outputs (checkpoints, confusion matrices, Grad-CAM plots, fairness reports) land in `results/`.

## Configuration

All knobs live in `configs/config.yaml`. Common edits:

```yaml
training:
  batch_size: 32           # increase on M4 Max if GPU memory allows
  num_epochs: 50
  learning_rate: 0.001

feature:
  n_mfcc: 40               # MFCC coefficients
  sample_rate: 16000

data:
  ravdess_root: data/RAVDESS
```

## Expected Results

| Metric                     | Expected                   |
|----------------------------|----------------------------|
| Overall accuracy (RAVDESS) | > 82 %                     |
| Model parameters           | < 2 M                      |
| Inference latency (CPU)    | < 20 ms                    |
| Gender gap (F1)            | Report + mitigate if > 5 % |

## Dataset Licences

- **RAVDESS** — Creative Commons Attribution-NonCommercial-ShareAlike 4.0
- **CREMA-D** — Open Database Licence (ODbL)

Please comply with their respective terms when publishing derivatives.

## References

1. Livingstone & Russo, *RAVDESS*, PLOS ONE, 2018
2. Zhao et al., *Combining a Parallel 2D CNN with a Self-Attention Dilated Residual Network for SER*, Applied Sciences, 2019
3. Baevski et al., *wav2vec 2.0*, NeurIPS, 2020
4. Hsu et al., *HuBERT*, IEEE/ACM TASLP, 2021
5. Cao et al., *CREMA-D*, IEEE TAFFC, 2014

