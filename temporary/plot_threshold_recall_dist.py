#!/usr/bin/env python3
"""Threshold and recall distributions from a fold_probabilities.pkl.

The pickle is the one written by _save_fold_probabilities: one label array
and one score array per validation fold. This script stacks those folds the
same way the cumulative PR curve does, then writes two PNGs into the pickle's
own directory:

  threshold_distribution.png  scores of label-1 windows only
  recall_distribution.png     recall of each distinct score (one PR point)

Pass pickle paths as arguments. With no arguments, the three current
transformer horizons are used.
"""

import argparse
import pickle
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import precision_recall_curve


# Current transformer run. Each horizon has its own fold_probabilities.pkl.
DEFAULT_PICKLES = [
    Path("/home/agoyal33/timeseries_with_chronos/results_transformerclassifier/3d/fold_probabilities.pkl"),
    Path("/home/agoyal33/timeseries_with_chronos/results_transformerclassifier/5d/fold_probabilities.pkl"),
    Path("/home/agoyal33/timeseries_with_chronos/results_transformerclassifier/7d/fold_probabilities.pkl"),
]


def load_pooled(path):
    """Stack every fold's validation labels and scores into one pool.

    labels[i] and scores[i] are the same window. A score is the model's
    probability that this window is label 1.
    """
    with open(path, "rb") as handle:
        saved = pickle.load(handle)
    labels = np.concatenate([np.asarray(fold).ravel() for fold in saved["y_true_folds"]])
    scores = np.concatenate([np.asarray(fold, dtype=np.float64).ravel() for fold in saved["y_score_folds"]])
    return labels.astype(int), scores


def operating_points(labels, scores):
    """Precision, recall, and threshold for every distinct score.

    sklearn adds a final (recall=0, precision=1) point that has no threshold.
    Dropping it leaves one recall per real score, which is what the PR curve plots.
    """
    precision, recall, thresholds = precision_recall_curve(labels, scores)
    return precision[:-1], recall[:-1], thresholds


def plot_thresholds(labels, scores, out_path, title):
    """Score distribution for label-1 windows only.

    Left: how many of those windows are exactly 0.
    Right: the same scores on one axis. 0 is its own bar; every score above 0
    is a continuous histogram on a log scale.
    """
    scores = scores[labels == 1]
    n = len(scores)
    n_zero = int(np.sum(scores == 0))
    nonzero = scores[scores > 0]

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    fig.suptitle(title)

    axes[0].bar(["score = 0", "score > 0"], [n_zero, n - n_zero], color=["C3", "C0"])
    axes[0].set_ylabel("Label-1 windows")
    axes[0].set_title(f"{n_zero:,} / {n:,} label-1 windows are exactly 0 ({100 * n_zero / n:.1f}%)")

    # symlog is linear only in a narrow slot at 0, then logarithmic.
    # The zero bar fills that slot, so its count sits on the axis.
    if len(nonzero):
        linthresh = nonzero.min() / 10
        axes[1].bar(0, n_zero, width=linthresh, align="edge", color="C0")
        bins = np.logspace(np.log10(nonzero.min()), 0, 50)
        axes[1].hist(nonzero, bins=bins, color="C0", histtype="stepfilled")
        axes[1].set_xscale("symlog", linthresh=linthresh, linscale=2)
        axes[1].set_xlim(0, 1)
    axes[1].set_xlabel("Score")
    axes[1].set_ylabel("Label-1 windows")
    axes[1].set_title(f"All label-1 scores (n={n:,})")

    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def plot_recalls(labels, scores, out_path, title):
    """Left: count of distinct scores in each recall bin. Right: recall vs threshold, including 0."""
    _, recall, thresholds = operating_points(labels, scores)

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    fig.suptitle(title)

    counts, _, patches = axes[0].hist(recall, bins=np.linspace(0, 1, 21), color="C0", edgecolor="white")
    # Room above the tallest bar so the count labels are not clipped.
    axes[0].set_ylim(0, max(counts) * 1.15 if len(counts) else 1)
    for count, patch in zip(counts, patches):
        if count <= 0:
            continue
        axes[0].text(
            patch.get_x() + patch.get_width() / 2,
            count,
            f"{int(count)}",
            ha="center",
            va="bottom",
            fontsize=7,
        )
    axes[0].set_xlabel("Recall of one distinct score")
    axes[0].set_ylabel("Number of distinct scores")

    # thresholds are already one per distinct score, including the score 0.
    order = np.argsort(thresholds)
    axes[1].plot(thresholds[order], recall[order], color="C0")
    axes[1].set_xlabel("Threshold")
    axes[1].set_ylabel("Recall")
    axes[1].set_xlim(0, 1)
    axes[1].set_ylim(-0.02, 1.02)
    axes[1].set_title("Recall vs threshold")

    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def plot_one(path):
    """Write both PNGs beside this pickle."""
    labels, scores = load_pooled(path)
    parent = path.parent
    title = f"Pooled validation scores ({parent.name})"
    plot_thresholds(labels, scores, parent / "threshold_distribution.png", f"Label-1 scores ({parent.name})")
    plot_recalls(labels, scores, parent / "recall_distribution.png", title)
    print(f"{parent}: {len(scores):,} windows, {(scores == 0).sum():,} exact zeros")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pickles", nargs="*", type=Path, help="fold_probabilities.pkl paths")
    args = parser.parse_args()
    for path in (args.pickles or DEFAULT_PICKLES):
        plot_one(path)


if __name__ == "__main__":
    main()
