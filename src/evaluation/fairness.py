"""Fairness evaluation: per-gender and per-age subgroup metrics.

Metrics:
    - Per-subgroup accuracy and macro-F1
    - Accuracy gap (max-min across subgroups)
    - Demographic Parity Gap (DP Gap): max diff in positive-prediction rate across subgroups
    - Equalized Odds Gap (EO Gap): max diff in TPR / FPR across subgroups,
      averaged over classes (multiclass extension).

Flags gaps > 5 % as candidates for mitigation.
"""
from __future__ import annotations

from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score


def _group_indices(metas: list[dict], key: str) -> dict[str, list[int]]:
    out: dict[str, list[int]] = defaultdict(list)
    for i, m in enumerate(metas):
        out[str(m.get(key, "unknown"))].append(i)
    return dict(out)


def per_subgroup_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    metas: list[dict],
    attribute: str,
    class_names: list[str],
) -> pd.DataFrame:
    """Return one row per subgroup with accuracy, macro-F1, and support."""
    groups = _group_indices(metas, attribute)
    rows = []
    for g, idx in sorted(groups.items()):
        idx_arr = np.asarray(idx)
        yt, yp = y_true[idx_arr], y_pred[idx_arr]
        rows.append({
            attribute: g,
            "support": len(idx_arr),
            "accuracy": float(accuracy_score(yt, yp)),
            "f1_macro": float(f1_score(yt, yp, average="macro", zero_division=0)),
        })
    return pd.DataFrame(rows)


def demographic_parity_gap(y_pred: np.ndarray, metas: list[dict],
                           attribute: str, num_classes: int) -> dict:
    """DP Gap: for each class k, max - min P(ŷ = k | group) across groups."""
    groups = _group_indices(metas, attribute)
    gaps: dict[int, float] = {}
    for k in range(num_classes):
        rates = []
        for _, idx in groups.items():
            yp = y_pred[np.asarray(idx)]
            rates.append(float(np.mean(yp == k)))
        gaps[k] = max(rates) - min(rates) if rates else 0.0
    return {
        "per_class": gaps,
        "max_gap":   max(gaps.values()) if gaps else 0.0,
        "mean_gap":  float(np.mean(list(gaps.values()))) if gaps else 0.0,
    }


def equalized_odds_gap(y_true: np.ndarray, y_pred: np.ndarray,
                       metas: list[dict], attribute: str,
                       num_classes: int) -> dict:
    """EO Gap (multiclass): max TPR gap and max FPR gap, averaged over classes."""
    groups = _group_indices(metas, attribute)
    tpr_gaps, fpr_gaps = [], []
    for k in range(num_classes):
        tprs, fprs = [], []
        for _, idx in groups.items():
            idx_arr = np.asarray(idx)
            yt, yp  = y_true[idx_arr], y_pred[idx_arr]
            pos  = (yt == k)
            neg  = ~pos
            tpr = float(np.mean(yp[pos] == k)) if pos.any() else np.nan
            fpr = float(np.mean(yp[neg] == k)) if neg.any() else np.nan
            if not np.isnan(tpr): tprs.append(tpr)
            if not np.isnan(fpr): fprs.append(fpr)
        if len(tprs) > 1:
            tpr_gaps.append(max(tprs) - min(tprs))
        if len(fprs) > 1:
            fpr_gaps.append(max(fprs) - min(fprs))
    return {
        "tpr_gap_mean": float(np.mean(tpr_gaps)) if tpr_gaps else 0.0,
        "fpr_gap_mean": float(np.mean(fpr_gaps)) if fpr_gaps else 0.0,
        "tpr_gap_max":  float(np.max(tpr_gaps))  if tpr_gaps else 0.0,
        "fpr_gap_max":  float(np.max(fpr_gaps))  if fpr_gaps else 0.0,
    }


def fairness_report(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    metas: list[dict],
    class_names: list[str],
    attribute: str = "gender",
    threshold: float = 0.05,
) -> dict:
    """Run the full fairness analysis for a single protected attribute."""
    df = per_subgroup_metrics(y_true, y_pred, metas, attribute, class_names)
    acc_gap = float(df["accuracy"].max() - df["accuracy"].min())
    f1_gap  = float(df["f1_macro"].max() - df["f1_macro"].min())

    dp = demographic_parity_gap(y_pred, metas, attribute, len(class_names))
    eo = equalized_odds_gap(y_true, y_pred, metas, attribute, len(class_names))

    flagged = acc_gap > threshold or f1_gap > threshold \
              or eo["tpr_gap_mean"] > threshold

    return {
        "attribute": attribute,
        "subgroup_table": df,
        "accuracy_gap":   acc_gap,
        "f1_macro_gap":   f1_gap,
        "demographic_parity": dp,
        "equalized_odds":     eo,
        "mitigation_recommended": flagged,
        "threshold": threshold,
    }


def save_fairness_report(report: dict, out_dir: Path) -> None:
    """Persist fairness report as CSV + text summary."""
    import json
    out_dir = Path(out_dir); out_dir.mkdir(parents=True, exist_ok=True)
    df: pd.DataFrame = report["subgroup_table"]
    attr = report["attribute"]
    df.to_csv(out_dir / f"subgroup_{attr}.csv", index=False)

    summary = {
        "attribute":            attr,
        "accuracy_gap":         report["accuracy_gap"],
        "f1_macro_gap":         report["f1_macro_gap"],
        "demographic_parity_max_gap": report["demographic_parity"]["max_gap"],
        "equalized_odds_tpr_gap_mean": report["equalized_odds"]["tpr_gap_mean"],
        "equalized_odds_fpr_gap_mean": report["equalized_odds"]["fpr_gap_mean"],
        "mitigation_recommended": report["mitigation_recommended"],
        "threshold":              report["threshold"],
    }
    with open(out_dir / f"fairness_summary_{attr}.json", "w") as f:
        json.dump(summary, f, indent=2)


def plot_subgroup_comparison(df: pd.DataFrame, attribute: str, out_path: Path) -> None:
    """Bar chart comparing accuracy and F1 across subgroups."""
    import matplotlib.pyplot as plt

    out_path.parent.mkdir(parents=True, exist_ok=True)
    x = np.arange(len(df))
    w = 0.35
    fig, ax = plt.subplots(figsize=(max(6, 1.2 * len(df) + 3), 5))
    ax.bar(x - w/2, df["accuracy"], width=w, label="accuracy", color="#2176AE")
    ax.bar(x + w/2, df["f1_macro"], width=w, label="macro-F1", color="#17A589")
    ax.set_xticks(x)
    ax.set_xticklabels(df[attribute].tolist())
    ax.set_ylim(0, 1.0)
    ax.set_ylabel("score")
    ax.set_title(f"Subgroup performance by {attribute}")
    ax.grid(axis="y", alpha=0.3)
    ax.legend()
    for i, (a, f) in enumerate(zip(df["accuracy"], df["f1_macro"])):
        ax.text(i - w/2, a + 0.02, f"{a:.2f}", ha="center", fontsize=9)
        ax.text(i + w/2, f + 0.02, f"{f:.2f}", ha="center", fontsize=9)
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close(fig)
