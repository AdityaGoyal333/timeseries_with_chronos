#!/usr/bin/env python3
"""One-layer transformer for all three death horizons (labelled only).

Each Chronos scalar is its own token:
  x_i -> Linear(1, 64) + coordinate[i] + horizon[h] -> transformer -> Linear(64, 1)
The N collapsed scalars then go through Linear(N, 1) to one logit.

N is 1536 for seasonal and fine-grained, and 3072 for concat
(seasonal vector stacked in front of one fine-grained slice).

Run from experiment_files/:
  python transformer_classifier.py --layout seasonal
  python transformer_classifier.py --layout fine_grained
  python transformer_classifier.py --layout concat

Plots and pickles go under results_transformerclassifier/<layout>/,
next to the results/ folder rather than inside it.
"""

import argparse
import os
import pickle
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedGroupKFold
from torch.utils.data import DataLoader, Dataset

from constants import (
    BINNING_FINE_GRAINED,
    BINNING_SEASONAL,
    LABELED_DIR,
    RESULTS_DIR,
    THRESHOLDS_DAYS,
)
from log_utils import tprint
from train_classifier import (
    UniformClassBatchSampler,
    _batch_loss,
    _compute_pr_curve,
    _compute_roc_curve,
    _confusion_matrix_counts,
    _focal_alpha,
    _plot_pr_curve,
    _plot_roc_curve,
    _predictions_from_probs,
    _save_confusion_matrix_plot,
    _save_cumulative_accuracy_curve,
    _save_cumulative_confusion_matrix,
    _save_cumulative_loss_curve,
    _save_cumulative_pr_added,
    _save_cumulative_roc_added,
    _save_fold_probabilities,
    _save_interval_loss_curve,
    _save_loss_curve,
    _stack_emb,
)

# One process trains one layout. Batch size stays small because every token
# attends to every other token. Epochs and folds are set here, not in the MLP.
BATCH_SIZE = 32
D_MODEL = 64
N_HEADS = 4
FFN_DIM = 512
EPOCHS = 100
LR = 0.0006
K = 5
DECISION_THRESHOLD = 0.5
# Same focal settings as the MLP: positives get alpha, negatives get 1 - alpha.
GAMMA = 2.0

EXPECTED_WIDTH = {
    'seasonal': 1536,
    'fine_grained': 1536,
    'concat': 3072,
}
LAYOUT_SUFFIX = {
    'seasonal': '',
    'fine_grained': '_fine_grained',
    'concat': '_concat',
}
METRIC_NAMES = (
    'accuracy', 'precision', 'recall', 'f1', 'auc', 'average_precision', 'prevalence',
)


class HorizonTransformer(nn.Module):
    """Scalar tokens, one pre-norm block, then a classifier on the collapsed vector."""

    def __init__(self, n_tokens):
        super().__init__()
        self.n_tokens = n_tokens
        # Shared across positions. One scalar in, one token of width D_MODEL out.
        self.scalar_lift = nn.Linear(1, D_MODEL)
        self.coordinate = nn.Embedding(n_tokens, D_MODEL)
        self.horizon = nn.Embedding(len(THRESHOLDS_DAYS), D_MODEL)
        self.norm1 = nn.LayerNorm(D_MODEL)
        self.attn = nn.MultiheadAttention(
            embed_dim=D_MODEL, num_heads=N_HEADS, dropout=0.0, batch_first=True,
        )
        self.norm2 = nn.LayerNorm(D_MODEL)
        self.ffn = nn.Sequential(
            nn.Linear(D_MODEL, FFN_DIM),
            nn.GELU(),
            nn.Linear(FFN_DIM, D_MODEL),
        )
        # Shared D_MODEL -> 1 at every position. This writes the N numbers the head reads.
        self.token_to_scalar = nn.Linear(D_MODEL, 1)
        # One weight per contextualized coordinate, then a bias. No hidden layer.
        self.classifier = nn.Linear(n_tokens, 1)

    def forward(self, x, horizon):
        """x is (batch, N) unit-normed. horizon is (batch,) with 0=3d, 1=5d, 2=7d."""
        tokens = self.scalar_lift(x.unsqueeze(-1))
        positions = torch.arange(self.n_tokens, device=x.device)
        tokens = tokens + self.coordinate(positions)
        tokens = tokens + self.horizon(horizon).unsqueeze(1)

        # Pre-norm residuals. need_weights=False skips the N x N weight matrix copy.
        normed = self.norm1(tokens)
        tokens = tokens + self.attn(normed, normed, normed, need_weights=False)[0]
        tokens = tokens + self.ffn(self.norm2(tokens))

        scalars = self.token_to_scalar(tokens).squeeze(-1)
        return self.classifier(scalars).squeeze(-1)


class HorizonRows(Dataset):
    """One item is a unit vector, its horizon index, and its 0/1 label."""

    def __init__(self, vectors, horizons, labels):
        self.vectors = torch.tensor(np.asarray(vectors), dtype=torch.float32)
        self.horizons = torch.tensor(np.asarray(horizons), dtype=torch.long)
        self.labels = torch.tensor(np.asarray(labels), dtype=torch.float32)

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        return self.vectors[idx], self.horizons[idx], self.labels[idx]


def assert_nested(labels):
    """Positive at 3 days must stay positive at 5 and at 7."""
    if np.any(np.diff(labels, axis=1) < 0):
        raise ValueError(
            'Labels must be nested: positive at one threshold implies positive at every longer one.'
        )


def split_by_baby(features, strata, baby_ids, n_splits=K):
    """Fold index pairs. Groups are baby ids, so every row of a baby stays together."""
    splitter = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=42)
    return list(splitter.split(features, strata, groups=baby_ids))


def expand_fold(idx):
    """Repeat row indexes once per horizon, after the baby split.

    Block 0 is horizon 3d, then 5d, then 7d. Order inside a block matches idx,
    so a row's three copies stay in the fold that idx came from.
    """
    idx = np.asarray(idx)
    rows = np.concatenate([idx, idx, idx])
    horizons = np.repeat(np.arange(len(THRESHOLDS_DAYS)), len(idx))
    return rows, horizons


def _roster_path():
    return LABELED_DIR / 'sampled_windows_all_thresholds.pkl'


def load_labelled(layout):
    """Join the labelled roster to one layout. Embeddings come from the first threshold."""
    from labelled.training_data import (
        prepare_concat_training_data_for_threshold,
        prepare_training_data_for_threshold,
    )

    roster = _roster_path()
    if not roster.is_file():
        raise FileNotFoundError(roster)

    embeddings = baby_ids = window_ends = None
    labels = {}
    for threshold_days in THRESHOLDS_DAYS:
        if layout == 'concat':
            emb, y, baby, window_end, _death = prepare_concat_training_data_for_threshold(
                threshold_days, roster, pickle_dir=None, write_labels=True,
            )
        else:
            mode = BINNING_SEASONAL if layout == 'seasonal' else BINNING_FINE_GRAINED
            emb, y, baby, window_end, _death = prepare_training_data_for_threshold(
                threshold_days, roster, mode, pickle_dir=None, write_labels=True,
            )
        if embeddings is None:
            embeddings, baby_ids, window_ends = emb, baby, window_end
        elif baby != baby_ids or window_end != window_ends:
            raise ValueError(f'{threshold_days}d rows do not match the {THRESHOLDS_DAYS[0]}d rows')
        labels[threshold_days] = y

    if not embeddings:
        tprint('No embeddings to train on.')
        return None

    vectors = _stack_emb(embeddings)
    expected = EXPECTED_WIDTH[layout]
    if vectors.shape[1] != expected:
        raise ValueError(f'{layout} width {vectors.shape[1]} != {expected}')
    label_matrix = np.stack(
        [np.asarray(labels[t], dtype=int) for t in THRESHOLDS_DAYS], axis=1,
    )
    assert_nested(label_matrix)
    return vectors, label_matrix, np.asarray(baby_ids)


def _metrics(labels, probs):
    """Same names as train_classifier._evaluate. Hard calls use probability >= 0.5."""
    labels = np.asarray(labels, dtype=int)
    probs = np.asarray(probs, dtype=float)
    preds = (probs >= DECISION_THRESHOLD).astype(int)
    both = len(np.unique(labels)) > 1
    return {
        'accuracy': accuracy_score(labels, preds),
        'precision': precision_score(labels, preds, zero_division=0),
        'recall': recall_score(labels, preds, zero_division=0),
        'f1': f1_score(labels, preds, zero_division=0),
        'auc': roc_auc_score(labels, probs) if both else float('nan'),
        'average_precision': average_precision_score(labels, probs) if both else float('nan'),
        'prevalence': float(labels.mean()) if len(labels) else float('nan'),
    }


def _cuda_autocast(device):
    """bfloat16 forward on CUDA. Weights stay float32.

    need_weights=False already calls scaled_dot_product_attention. In float32
    that misses the fused kernel and stores the full N x N score matrix.
    """
    return torch.autocast(
        device_type='cuda', dtype=torch.bfloat16, enabled=(device == 'cuda'),
    )


def _run_epoch(model, loader, device, optimizer=None, interval_losses=None, alpha=None, gamma=None):
    """Train when an optimizer is passed. Loss is the MLP's mean focal loss.

    alpha and gamma are the same values the MLP passes to sigmoid_focal_loss.
    During training, interval_losses records the mean loss of every 5 batches.
    """
    training = optimizer is not None
    model.train(training)
    total = 0.0
    count = 0
    interval_loss = 0.0
    with torch.set_grad_enabled(training):
        for batch_idx, (vectors, horizons, labels) in enumerate(loader, start=1):
            vectors = vectors.to(device)
            horizons = horizons.to(device)
            labels = labels.to(device)
            # Forward and loss in bfloat16. Backward stays outside so Adam sees float32 grads.
            with _cuda_autocast(device):
                logits = model(vectors, horizons)
                loss = _batch_loss(logits, labels, True, alpha, gamma)
            if training:
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
            total += loss.item() * labels.size(0)
            count += labels.size(0)
            if training and interval_losses is not None:
                interval_loss += loss.item()
                if batch_idx % 5 == 0:
                    interval_losses.append(interval_loss / 5)
                    interval_loss = 0.0
    remaining = len(loader) % 5
    if training and interval_losses is not None and remaining > 0:
        interval_losses.append(interval_loss / remaining)
    return total / max(count, 1)


def _accuracy(model, loader, device):
    """Fraction of rows with probability >= 0.5. One pass over the loader."""
    model.eval()
    correct = 0
    count = 0
    with torch.no_grad():
        for vectors, horizons, labels in loader:
            with _cuda_autocast(device):
                logits = model(vectors.to(device), horizons.to(device))
                preds = (torch.sigmoid(logits) >= DECISION_THRESHOLD).float()
            labels = labels.to(device)
            correct += (preds == labels).sum().item()
            count += labels.size(0)
    return correct / max(count, 1)


def _save_accuracy_curve(train_accs, val_accs, val_epochs, path):
    """Per-fold train (every epoch) and val (every 5 epochs) accuracy PNG.

    Same axes as fold_{n}_loss.png. Accuracy is the shared model at probability 0.5,
    pooled across the three horizons, which is what the epoch loop already records.
    """
    train_epochs = np.arange(1, len(train_accs) + 1)
    plt.figure(figsize=(8, 5))
    plt.plot(train_epochs, train_accs, label='Train (every epoch)')
    plt.plot(val_epochs, val_accs, label='Val (every 5 epochs)', marker='o', markersize=4)
    plt.xlabel('Epoch')
    plt.ylabel('Accuracy')
    plt.title('Training and validation accuracy')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.close()


def _predict(model, vectors, horizons, device):
    """Sigmoid probabilities for one horizon block, in row order."""
    model.eval()
    loader = DataLoader(
        HorizonRows(vectors, horizons, np.zeros(len(horizons))),
        batch_size=BATCH_SIZE,
    )
    probs = []
    with torch.no_grad():
        for batch_x, batch_h, _labels in loader:
            with _cuda_autocast(device):
                logits = model(batch_x.to(device), batch_h.to(device))
                # numpy has no bfloat16, so the probability is stored as float32.
                probs.append(torch.sigmoid(logits).float().cpu().numpy())
    return np.concatenate(probs) if probs else np.array([])


def train_layout(layout, output_root):
    """Three baby-grouped folds. One module per fold sees every horizon.

    Plots and pickles go under output_root/layout, with one subfolder per horizon.
    Loss and accuracy curves are shared, because one model scores every horizon.
    """
    loaded = load_labelled(layout)
    if loaded is None:
        return
    vectors, labels, baby_ids = loaded
    pooled_rate = float(labels.mean())
    positive_ratio = min(2.0 * pooled_rate, 1.0)
    # Fixed 0.95, computed once on the full label table, as in the multi-threshold MLP.
    alpha = _focal_alpha(labels)
    loss_name = f'Focal Loss (γ={GAMMA})'
    output_dir = Path(output_root) / layout
    output_dir.mkdir(parents=True, exist_ok=True)
    horizon_dirs = {}
    for threshold_days in THRESHOLDS_DAYS:
        horizon_dir = output_dir / f'{threshold_days}d'
        horizon_dir.mkdir(parents=True, exist_ok=True)
        horizon_dirs[threshold_days] = horizon_dir

    tprint(f"\n{'=' * 80}")
    tprint(f'Thresholds: {list(THRESHOLDS_DAYS)} days, one shared model ({loss_name}, alpha={alpha:.3f})')
    tprint(f'Layout: {layout} | tokens: {vectors.shape[1]}')
    tprint('=' * 80)
    tprint(
        f'Train batch positive ratio: {positive_ratio:.4f} '
        f'(2 × pooled labeled rate {pooled_rate:.4f})'
    )
    for j, threshold_days in enumerate(THRESHOLDS_DAYS):
        column = labels[:, j]
        tprint(
            f'  {threshold_days}d horizon {j}: pos rate {column.mean():.3f} '
            f'({int(column.sum())} positives)'
        )
    tprint(f'Rows: {len(vectors)} | Babies: {len(set(baby_ids.tolist()))} | Folds: {K}')
    tprint(f'Curves: {output_dir}')
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    # "high" enables TF32 for the Linear GEMMs. The default "highest" forces full float32.
    if device == 'cuda':
        torch.set_float32_matmul_precision('high')
    tprint(f'Device: {device} | matmul precision: {torch.get_float32_matmul_precision()}')
    tprint('=' * 80)

    per_horizon = {
        t: {'fold_metrics': [], 'fold_curve_data': [], 'y_true': [], 'y_probs': []}
        for t in THRESHOLDS_DAYS
    }
    folds = split_by_baby(vectors, labels.sum(axis=1), baby_ids)

    for fold, (train_idx, val_idx) in enumerate(folds, start=1):
        tprint(
            f'Fold {fold}/{K}: {len(train_idx)} train windows, {len(val_idx)} val windows, '
            f'{EPOCHS} epochs'
        )
        train_rows, train_h = expand_fold(train_idx)
        val_rows, val_h = expand_fold(val_idx)
        train_y = labels[train_rows, train_h]
        model = HorizonTransformer(vectors.shape[1]).to(device)
        optimizer = torch.optim.Adam(model.parameters(), lr=LR)
        train_loader = DataLoader(
            HorizonRows(vectors[train_rows], train_h, train_y),
            batch_sampler=UniformClassBatchSampler(train_y, BATCH_SIZE, positive_ratio),
        )
        val_loader = DataLoader(
            HorizonRows(vectors[val_rows], val_h, labels[val_rows, val_h]),
            batch_size=BATCH_SIZE,
        )
        train_losses, train_accs, interval_losses = [], [], []
        val_losses, val_accs, val_epochs = [], [], []
        for epoch in range(1, EPOCHS + 1):
            # Printed before the pass so a long epoch is visible before it finishes.
            tprint(f'  fold {fold} epoch {epoch}/{EPOCHS}')
            train_loss = _run_epoch(
                model, train_loader, device, optimizer, interval_losses, alpha, GAMMA,
            )
            train_acc = _accuracy(model, train_loader, device)
            train_losses.append(train_loss)
            train_accs.append(train_acc)
            if epoch % 5 == 0:
                val_loss = _run_epoch(model, val_loader, device, alpha=alpha, gamma=GAMMA)
                val_acc = _accuracy(model, val_loader, device)
                val_losses.append(val_loss)
                val_accs.append(val_acc)
                val_epochs.append(epoch)
                tprint(
                    f'  fold {fold} epoch {epoch}/{EPOCHS}: '
                    f'train loss={train_loss:.4f} acc={train_acc:.3f} | '
                    f'val loss={val_loss:.4f} acc={val_acc:.3f}'
                )
            else:
                tprint(
                    f'  fold {fold} epoch {epoch}/{EPOCHS}: '
                    f'train loss={train_loss:.4f} acc={train_acc:.3f}'
                )
        shared_curves = {
            'train_losses': train_losses,
            'train_accs': train_accs,
            'train_interval_losses': interval_losses,
            'val_losses': val_losses,
            'val_accs': val_accs,
            'val_epochs': val_epochs,
        }
        prefix = os.path.join(output_dir, f'fold_{fold}')
        _save_loss_curve(train_losses, val_losses, val_epochs, f'{prefix}_loss.png')
        _save_accuracy_curve(train_accs, val_accs, val_epochs, f'{prefix}_accuracy.png')
        _save_interval_loss_curve(interval_losses, f'{prefix}_interval_loss.png')
        tprint(f'  saved {prefix}_loss.png and {prefix}_accuracy.png')

        # Blocks are horizon 0, then 1, then 2, each in val_idx order.
        horizon_probs = []
        n_val = len(val_idx)
        for j, threshold_days in enumerate(THRESHOLDS_DAYS):
            sl = slice(j * n_val, (j + 1) * n_val)
            probs = _predict(model, vectors[val_rows[sl]], val_h[sl], device)
            labels_t = labels[val_idx, j]
            horizon_probs.append(probs)
            scores = _metrics(labels_t, probs)
            pr_curve = _compute_pr_curve(labels_t, probs)
            roc_curve_data = _compute_roc_curve(labels_t, probs)
            per_horizon[threshold_days]['fold_metrics'].append(scores)
            per_horizon[threshold_days]['fold_curve_data'].append({
                **shared_curves, 'pr_curve': pr_curve, 'roc_curve': roc_curve_data,
            })
            per_horizon[threshold_days]['y_true'].append(labels_t)
            per_horizon[threshold_days]['y_probs'].append(probs)
            horizon_prefix = os.path.join(horizon_dirs[threshold_days], f'fold_{fold}')
            _plot_pr_curve(pr_curve, f'{horizon_prefix}_pr.png')
            _plot_roc_curve(roc_curve_data, f'{horizon_prefix}_roc.png')
            fold_cm = _confusion_matrix_counts(labels_t, _predictions_from_probs(probs))
            _save_confusion_matrix_plot(
                fold_cm, f'{horizon_prefix}_confusion_matrix.png',
                title=(
                    f'{threshold_days}d fold {fold} validation confusion matrix '
                    f'(threshold={DECISION_THRESHOLD})'
                ),
            )
            tprint(
                f"  {threshold_days}d: F1={scores['f1']:.3f} | Recall={scores['recall']:.3f} | "
                f"AP={scores['average_precision']:.3f} | AUC={scores['auc']:.3f} "
                f"(baseline AP={scores['prevalence']:.3f}) | mean prob={float(probs.mean()):.3f}"
            )
        crossed = float(np.mean(horizon_probs[0] > horizon_probs[-1]))
        tprint(
            f'  val windows with risk({THRESHOLDS_DAYS[0]}d) > risk({THRESHOLDS_DAYS[-1]}d): '
            f'{crossed:.1%}'
        )
        del model, train_loader, val_loader, optimizer

    shared_paths = _save_cumulative_loss_curve(
        per_horizon[THRESHOLDS_DAYS[0]]['fold_curve_data'], str(output_dir), K,
    )
    shared_paths_acc = _save_cumulative_accuracy_curve(
        per_horizon[THRESHOLDS_DAYS[0]]['fold_curve_data'], str(output_dir), K,
    )
    tprint(f'\nSaved cumulative loss (train): {shared_paths["train_path"]}')
    tprint(f'Saved cumulative loss (val):   {shared_paths["val_path"]}')
    tprint(f'Saved cumulative acc (train):  {shared_paths_acc["train_path"]}')
    tprint(f'Saved cumulative acc (val):    {shared_paths_acc["val_path"]}')

    suffix = LAYOUT_SUFFIX[layout]
    for threshold_days in THRESHOLDS_DAYS:
        bundle = per_horizon[threshold_days]
        fold_metrics = bundle['fold_metrics']
        fold_curve_data = bundle['fold_curve_data']
        avg = {name: float(np.nanmean([m[name] for m in fold_metrics])) for name in METRIC_NAMES}
        std = {name: float(np.nanstd([m[name] for m in fold_metrics])) for name in METRIC_NAMES}
        horizon_dir = str(horizon_dirs[threshold_days])
        fold_probabilities, fold_probabilities_path = _save_fold_probabilities(
            bundle['y_true'], bundle['y_probs'],
            [fd['pr_curve'] for fd in fold_curve_data],
            [fd['roc_curve'] for fd in fold_curve_data],
            horizon_dir, K,
        )
        y_folds = fold_probabilities['y_true_folds']
        p_folds = fold_probabilities['y_score_folds']
        cumulative_curves = {
            'loss': shared_paths,
            'accuracy': shared_paths_acc,
            'roc': _save_cumulative_roc_added(y_folds, p_folds, horizon_dir, K),
            'pr': _save_cumulative_pr_added(y_folds, p_folds, horizon_dir, K),
        }
        cumulative_curves['confusion_matrix'] = _save_cumulative_confusion_matrix(
            y_folds, p_folds, horizon_dir, cumulative_curves['pr']['threshold'],
        )
        path = output_dir / f'results_{threshold_days}d_focal{suffix}_transformer.pkl'
        with path.open('wb') as handle:
            pickle.dump(
                {
                    'avg': avg,
                    'std': std,
                    'fold_metrics': fold_metrics,
                    'fold_curve_data': fold_curve_data,
                    'cumulative_curves': cumulative_curves,
                    'fold_probabilities': fold_probabilities,
                    'curve_output_dir': horizon_dir,
                    'loss_type': loss_name,
                    'gamma': GAMMA,
                    'layout': layout,
                    'n_tokens': int(vectors.shape[1]),
                    'thresholds': list(THRESHOLDS_DAYS),
                },
                handle,
            )
        tprint(f'\n{threshold_days}d average metrics (shared model)')
        for name in METRIC_NAMES:
            tprint(f'  {name:18s}: {avg[name]:.4f} ± {std[name]:.4f}')
        tprint(f'Saved: {path}')
        tprint(f'Saved cumulative ROC: {cumulative_curves["roc"]["path"]}')
        tprint(f'Saved cumulative PR:  {cumulative_curves["pr"]["path"]}')
        tprint(f'Saved cumulative CM:  {cumulative_curves["confusion_matrix"]["path"]}')
        tprint(f'Saved fold probs:     {fold_probabilities_path}')
    tprint(f'Saved curves: {output_dir}/')


def main():
    parser = argparse.ArgumentParser(description='One-layer multi-horizon transformer')
    parser.add_argument('--layout', required=True, choices=tuple(EXPECTED_WIDTH))
    parser.add_argument(
        '--output-dir',
        default=str(RESULTS_DIR.parent / 'results_transformerclassifier'),
        help='Parent folder for pickles and plots. The layout name is appended.',
    )
    args = parser.parse_args()
    train_layout(args.layout, args.output_dir)


if __name__ == '__main__':
    main()
