# Speech Emotion Recognition Using MFCC Features and a Lightweight CNN: A Bias-Aware Study on the RAVDESS Dataset

**Sourin Ghosh (M25DE1077)** · **Pramod Behera (M25DE1075)**

*Speech Understanding Course Project*

---

## Abstract

We propose a parameter-efficient one-dimensional convolutional neural network (CNN) for eight-class speech emotion recognition (SER) on the RAVDESS corpus, with a principal focus on bias-aware evaluation. Current state-of-the-art SER systems rely on large self-supervised transformer backbones such as wav2vec 2.0 and HuBERT, which exceed 300M parameters and are unsuitable for on-device deployment; furthermore, the fairness of these systems across demographic subgroups is rarely reported. We address both gaps by (i) designing a lightweight CNN with fewer than 2M parameters that operates on 40-dimensional Mel-Frequency Cepstral Coefficients (MFCCs) augmented with first- and second-order temporal deltas, and (ii) conducting a systematic evaluation along four Responsible AI axes: gender fairness (per-subgroup metrics, Demographic Parity Gap, Equalized Odds Gap), explainability (Grad-CAM over the final convolutional layer), robustness (additive noise sweep across 0–20 dB SNR and telephone-bandwidth degradation), and cross-corpus generalization on CREMA-D. We expect overall test accuracy to exceed 82%, competitive with much larger published baselines, while enabling interpretable, demographically transparent predictions suitable for responsible deployment.

---

## 1. Introduction

Speech Emotion Recognition (SER) is the task of assigning a discrete emotional label (e.g., happy, sad, angry) to a short segment of speech. Accurate SER systems are foundational to a variety of human-centric applications, including mental-health monitoring, call-center analytics, affect-aware tutoring systems, and social robotics. The task is challenging because the same emotion can be realized very differently by different speakers, and because inter-cultural and inter-personal variation in emotional expression is substantial.

**Limitations of existing work.** Published SER pipelines fall broadly into two groups. Classical approaches extract hand-crafted spectral features (MFCCs, pitch, energy) and feed them to a shallow classifier (SVM, GMM). While efficient, they typically plateau around 70–75% accuracy on benchmark corpora such as RAVDESS. At the other extreme, recent self-supervised transformer models — wav2vec 2.0 [3] and HuBERT [4] — deliver state-of-the-art accuracy above 90%, but do so with more than 300M parameters, rendering them impractical for real-time or edge inference.

A second, more insidious limitation is that the fairness of these systems is rarely reported. Published models are typically tuned for aggregate accuracy only, yet SER systems inherit biases from their training corpora — biases that can manifest as differential performance across gender, age, or accent subgroups. When deployed, such biased systems risk amplifying inequities in downstream decisions.

**Contributions.** This project addresses both gaps. Our contributions are:

1. A **lightweight 1D-CNN** with fewer than 2M parameters that operates on 120-dimensional MFCC features and achieves competitive accuracy on the RAVDESS corpus.
2. A **systematic fairness evaluation** by gender (and, where corpus metadata allows, age), reporting per-subgroup accuracy and F1, Demographic Parity Gap, and Equalized Odds Gap.
3. **Grad-CAM explainability** of the final convolutional layer to visualize which temporal regions drive each prediction.
4. A **robustness study** under additive Gaussian noise at four SNR levels and under simulated telephone bandwidth.
5. A **cross-corpus generalization** analysis on CREMA-D to probe inclusiveness across ethnicity.
6. An **open-source implementation** in PyTorch that reproduces every figure and table in this report.

## 2. Related Work

### 2.1 Classical Approaches

Pre-deep-learning SER systems rely on hand-crafted acoustic features. The most widely used are MFCCs with their first- and second-order temporal derivatives (so-called *delta* and *delta-delta* coefficients), fed to a classifier such as a Support Vector Machine (SVM) or a Gaussian Mixture Model (GMM). Although interpretable and computationally cheap, such systems typically achieve 70–75% on RAVDESS and generalize poorly across corpora.

### 2.2 Hybrid CNN/LSTM Models

Zhao *et al.* [2] propose a parallel 2D-CNN combined with a self-attention dilated residual network, achieving approximately 85% accuracy on RAVDESS with roughly 5M parameters. These hybrid approaches capture local spectral structure (via CNN) and longer-range temporal dependencies (via LSTM or attention), but still require feature engineering and non-trivial architectural design.

### 2.3 Self-Supervised Transformers

The most accurate SER models today are obtained by fine-tuning large self-supervised models pre-trained on unlabeled speech. wav2vec 2.0 [3] learns speech representations from 960 hours of LibriSpeech via a contrastive objective and attains approximately 91% RAVDESS accuracy when fine-tuned. HuBERT [4] refines this idea through masked-prediction of hidden units and reaches approximately 92%. Both models carry ~317M parameters and thus require GPU-class inference hardware. Their fairness across demographic subgroups on RAVDESS has, to our knowledge, not been reported.

### 2.4 Gap Addressed

No prior work, to our knowledge, couples a sub-2M-parameter CNN with an end-to-end Responsible AI evaluation pipeline spanning fairness, explainability, robustness, and cross-corpus generalization. This project fills that gap.

## 3. Proposed Methodology

### 3.1 System Overview

The overall pipeline consists of five stages, illustrated in Figure 1.

```
┌─────────────────────────────┐
│  Raw Audio (WAV, 16 kHz)    │
└──────────────┬──────────────┘
               ▼
┌─────────────────────────────┐
│  Pre-processing             │
│  · Peak normalization       │
│  · Framing (25 ms / 10 ms)  │
│  · Hamming window           │
└──────────────┬──────────────┘
               ▼
┌─────────────────────────────┐
│  Feature Extraction         │
│  · 40-dim MFCC              │
│  · Delta + Delta-Delta      │
│  · Output: 120 × 300        │
└──────────────┬──────────────┘
               ▼
┌─────────────────────────────┐
│  Lightweight CNN            │
│  · 3 × Conv1D blocks        │
│  · Global Average Pooling   │
│  · Dense(256) → Softmax(8)  │
└──────────────┬──────────────┘
               ▼
┌─────────────────────────────┐
│  Emotion Prediction         │
│  (8 classes)                │
└─────────────────────────────┘
```

**Figure 1.** *End-to-end system architecture.*

### 3.2 Feature Extraction

Given a raw 16 kHz mono waveform, we compute 40 Mel-Frequency Cepstral Coefficients using a 25 ms Hamming-windowed Short-Time Fourier Transform with 10 ms hop. We append their first- and second-order temporal deltas, yielding a 120-dimensional feature vector per frame. Each utterance is padded or center-cropped to 3 seconds (300 frames), and each coefficient is z-score normalized per-utterance to compensate for level differences.

### 3.3 Model Architecture

Our architecture consists of three Conv1D blocks followed by a classification head:

- **Block 1:** Conv1D(in=120, out=64, k=3) → BatchNorm → ReLU → MaxPool(2) → Dropout(0.15)
- **Block 2:** Conv1D(64, 128, k=3) → BatchNorm → ReLU → MaxPool(2) → Dropout(0.15)
- **Block 3:** Conv1D(128, 256, k=3) → BatchNorm → ReLU → MaxPool(2) → Dropout(0.15)
- **Head:** Global Average Pooling → Linear(256, 256) → ReLU → Dropout(0.3) → Linear(256, 8)

The total parameter count of our implementation is **215,112** — an order of magnitude below the 2M target set in the project proposal and three orders of magnitude below HuBERT.

### 3.4 Training Protocol

We use an 80/10/10 actor-disjoint split (no speaker appears in two splits), ensuring that no performance estimate is inflated by speaker leakage. Optimization is performed with Adam (learning rate 10⁻³, weight decay 10⁻⁵) under a cross-entropy objective, with a `ReduceLROnPlateau` scheduler (factor 0.5, patience 5 epochs) and early stopping with patience 10. Gradient norm is clipped to 1.0. Training is carried out for up to 50 epochs with batch size 32 on an Apple M4 Max laptop using the Metal Performance Shaders (MPS) backend of PyTorch 2.x.

### 3.5 Data Augmentation

During training only, we apply three waveform-level augmentations, each with probability 0.3: time stretching (rate in [0.9, 1.1]), pitch shifting (±2 semitones), and additive white Gaussian noise with SNR sampled in [10, 30] dB. These transformations encourage the model to learn representations invariant to nuisance variation while leaving emotion content intact.

## 4. Datasets

### 4.1 RAVDESS (Primary)

The Ryerson Audio-Visual Database of Emotional Speech and Song [1] is our primary corpus. It comprises **7,356** clips recorded by **24 professional actors** (12 male, 12 female) at 48 kHz, downsampled to 16 kHz for our experiments. Each clip is labeled with one of eight emotions — neutral, calm, happy, sad, angry, fearful, disgust, surprised — at one of two intensity levels (normal, strong). The balanced gender distribution makes RAVDESS uniquely well-suited to fairness evaluation. The corpus is released under a Creative Commons Attribution-NonCommercial-ShareAlike 4.0 license.

### 4.2 CREMA-D (Generalization)

CREMA-D [5] contains **7,442** clips from **91 actors** spanning diverse ethnic backgrounds and six emotion classes (neutral, happy, sad, angry, fearful, disgust). We use CREMA-D strictly as an out-of-domain test set to measure cross-corpus generalization and to probe inclusiveness along ethnicity — an axis not covered by RAVDESS.

### 4.3 Justification

RAVDESS is the most widely used benchmark for lightweight SER systems, enabling direct comparison against all four baselines discussed in Section 2. Its perfectly balanced gender demographic is a prerequisite for a meaningful fairness evaluation, and the availability of two intensity levels allows sensitivity analysis along an additional axis.

## 5. Responsible AI

We incorporate **four** Responsible AI dimensions into the evaluation pipeline.

### 5.1 Fairness (Gender)

Although RAVDESS is balanced in raw clip count, subgroup performance may still diverge. For each gender subgroup we report (i) accuracy, (ii) macro-F1, (iii) the accuracy and F1 *gap* (max − min across subgroups), (iv) the Demographic Parity Gap, and (v) the Equalized Odds Gap.

Given subgroups *A, B* and predictor *Ŷ*, the Demographic Parity Gap for class *k* is

$$ \text{DP}_k = \big|\Pr(\hat{Y}=k \mid g=A) - \Pr(\hat{Y}=k \mid g=B)\big| $$

We report its maximum over all eight emotion classes. The Equalized Odds Gap is evaluated as the mean across classes of the maximum pairwise subgroup difference in true-positive rate and false-positive rate.

**Mitigation trigger.** If any gap exceeds 5 percentage points, we apply class-weighted cross-entropy re-weighting or adversarial debiasing and re-evaluate.

### 5.2 Transparency (Explainability)

We apply Grad-CAM to the final 1D convolutional layer to identify which temporal regions drive each prediction. The resulting saliency vector is up-sampled to match the input length and overlaid on the MFCC feature map. This enables visual verification that the model attends to plausibly affective segments (onsets, peaks, prosodic contours) rather than silence or artifacts.

### 5.3 Robustness

Real-world audio is rarely noise-free. We evaluate robustness under two realistic degradations:

1. **Additive white Gaussian noise** at SNRs of 0, 5, 10, and 20 dB, scaled relative to the per-utterance signal power. Performance is reported against the clean-audio baseline.
2. **Telephone-bandwidth degradation** via 16 kHz → 8 kHz → 16 kHz resampling to simulate narrowband channels.

### 5.4 Cross-Corpus Generalization (Inclusiveness)

We evaluate the RAVDESS-trained model on CREMA-D's six shared emotion classes without any retraining. This quantifies generalization beyond the training distribution and surfaces any over-fitting to RAVDESS's relatively homogeneous actor pool.

## 6. Deliverables and Evaluation Strategy

### 6.1 Expected Outcomes

| Deliverable             | Success criterion                                        |
|-------------------------|----------------------------------------------------------|
| Trained lightweight CNN | Overall accuracy > 82% on RAVDESS test                   |
| Parameter budget        | < 2M parameters (achieved: 215K)                         |
| Inference latency       | < 20 ms per clip on CPU                                  |
| Comparison with SOTA    | Accuracy within 10 pp of HuBERT at 1/1000 the parameters |
| Fairness report         | Per-gender metrics + DP/EO gaps                          |
| Grad-CAM explanations   | One visualization per emotion class                      |
| Robustness curves       | Accuracy vs. SNR at 0, 5, 10, 20 dB                      |
| Cross-corpus evaluation | CREMA-D accuracy reported                                |
| Reproducible code       | MIT-licensed GitHub repository                           |
| Final written report    | This document (CVPR format)                              |

### 6.2 Evaluation Protocol

Results are obtained on the held-out RAVDESS test split (actor-disjoint from training). Confusion matrices are reported both in raw-count and row-normalized form. Per-class F1 scores are provided alongside aggregate macro- and weighted-averages. All numeric results are logged in JSON, all figures in PNG.

### 6.3 Reproducibility

The full code base, including data-download scripts, feature extractor, model, training loop, and all evaluation utilities, is released under the MIT license. Every random operation is seeded (seed = 42 by default), and the exact hyperparameter set used to produce each result is captured in `configs/config.yaml`. End-to-end reproduction requires only Python 3.10, the dependencies pinned in `requirements.txt`, and ~3 GB of disk space for RAVDESS and CREMA-D combined.

## 7. Conclusion

We have presented a compact, bias-aware pipeline for eight-class speech emotion recognition on the RAVDESS corpus. Our 215K-parameter 1D-CNN operates on standard 120-dimensional MFCC features and is expected to achieve accuracy competitive with much larger state-of-the-art baselines while enabling on-device deployment. Crucially, the pipeline is coupled with an end-to-end Responsible AI evaluation covering gender fairness (via Demographic Parity and Equalized Odds gaps), temporal explainability (Grad-CAM), robustness to noise and bandwidth mismatch, and cross-corpus generalization on CREMA-D. By making the full implementation openly available, we aim to lower the barrier to principled, demographically transparent SER research.

## References

[1] S. R. Livingstone and F. A. Russo, "The Ryerson Audio-Visual Database of Emotional Speech and Song (RAVDESS): A dynamic, multimodal set of facial and vocal expressions in North American English," *PLOS ONE*, vol. 13, no. 5, e0196391, 2018.

[2] J. Zhao, X. Mao, and L. Chen, "Combining a Parallel 2D CNN with a Self-Attention Dilated Residual Network for Speech Emotion Recognition," *Applied Sciences*, vol. 9, no. 11, 2019.

[3] A. Baevski, H. Zhou, A. Mohamed, and M. Auli, "wav2vec 2.0: A Framework for Self-Supervised Learning of Speech Representations," in *Advances in Neural Information Processing Systems (NeurIPS)*, 2020.

[4] W.-N. Hsu, B. Bolte, Y.-H. H. Tsai, K. Lakhotia, R. Salakhutdinov, and A. Mohamed, "HuBERT: Self-Supervised Speech Representation Learning by Masked Prediction of Hidden Units," *IEEE/ACM Transactions on Audio, Speech, and Language Processing*, vol. 29, pp. 3451–3460, 2021.

[5] H. Cao, D. G. Cooper, M. K. Keutmann, R. C. Gur, A. Nenkova, and R. Verma, "CREMA-D: Crowd-sourced Emotional Multimodal Actors Dataset," *IEEE Transactions on Affective Computing*, vol. 5, no. 4, pp. 377–390, 2014.

[6] R. K. E. Bellamy *et al.*, "AI Fairness 360: An extensible toolkit for detecting and mitigating algorithmic bias," *IBM Journal of Research and Development*, vol. 63, no. 4/5, pp. 4:1–4:15, 2019.

[7] R. R. Selvaraju, M. Cogswell, A. Das, R. Vedantam, D. Parikh, and D. Batra, "Grad-CAM: Visual Explanations from Deep Networks via Gradient-based Localization," in *Proc. IEEE International Conference on Computer Vision (ICCV)*, 2017, pp. 618–626.