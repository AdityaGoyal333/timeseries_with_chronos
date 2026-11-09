#!/usr/bin/env python3
"""Ordinal cross-attention model on Chronos patch rows (labelled only).

One row is one fine-grained slice plus the seasonal row of the same 80-hour
window. The two sequences stay separate. Run from experiment_files/:

  python transformer_classifier.py
  python transformer_classifier.py --output-dir ../results_transformerclassifier

Plots and pickles go directly under the output directory, with 3d/, 5d/, and
7d/ subfolders. The default directory sits next to results/.
"""

import argparse
import math
import os
import pickle
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torchvision.ops import sigmoid_focal_loss
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedGroupKFold
from torch.utils.data import DataLoader, Dataset, Sampler

from constants import DOWNLOAD_DIR, LABELED_DIR, RESULTS_DIR, THRESHOLDS_DAYS
from log_utils import tprint
from train_classifier import (
    _output_bias_from_prevalence,
    _compute_pr_curve,
    _compute_roc_curve,
    _confusion_matrix_counts,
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
)

# Training batch stays 32. Eval has no backward graph, so it can take a wider batch.
BATCH_SIZE = 32
INFER_BATCH_SIZE = 128
N_PATCHES = 60
D_MODEL = 1536
N_HEADS = 4
FFN_DIM = 4 * D_MODEL
MLP_HIDDEN = 1024
EPOCHS = 100
LR = 0.0001
K = 5
DECISION_THRESHOLD = 0.5
# Same focal settings as the MLP: positives get 0.95, negatives get 0.05, gamma 2.
FOCAL_ALPHA = 0.95
FOCAL_GAMMA = 2.0
LOSS_NAME = f'Focal (alpha={FOCAL_ALPHA}, gamma={FOCAL_GAMMA})'
METRIC_NAMES = (
    'accuracy', 'precision', 'recall', 'f1', 'auc', 'average_precision', 'prevalence',
)
# clean_data.sh deletes data/download at the end of the Condor job, so the
# staging arrays are moved here and not left under data/labelled.
PATCH_DIR = DOWNLOAD_DIR / 'patch_embeddings'


def _ffn():
    """One token-wise feed-forward. Each call builds its own weights."""
    return nn.Sequential(
        nn.Linear(D_MODEL, FFN_DIM),
        nn.GELU(),
        nn.Linear(FFN_DIM, D_MODEL),
    )


class PatchOrdinalTransformer(nn.Module):
    """Fine-grained queries attend to seasonal patches, then one ordinal score."""

    def __init__(self, positive_ratio=None):
        """Build the shared score. positive_ratio is the prior for the shared bias.

        One model serves all three horizons, so the last linear bias is a single
        logit(p). The training loop passes p, the fraction of positive
        (window, threshold) pairs in that training fold. a7, a5, and a3 stay at
        zero; those cuts are what later separate 3, 5, and 7 days.
        """
        super().__init__()
        # One table for both sequences. Slot i gets the same vector on each side.
        self.position = nn.Parameter(torch.empty(N_PATCHES, D_MODEL))
        nn.init.normal_(self.position, std=0.02)
        self.ln_f = nn.LayerNorm(D_MODEL)
        self.ln_s = nn.LayerNorm(D_MODEL)
        self.cross_attn = nn.MultiheadAttention(
            embed_dim=D_MODEL, num_heads=N_HEADS, dropout=0.0, batch_first=True,
        )
        self.ln_ff1 = nn.LayerNorm(D_MODEL)
        self.ff1 = _ffn()
        self.ln_self = nn.LayerNorm(D_MODEL)
        self.self_attn = nn.MultiheadAttention(
            embed_dim=D_MODEL, num_heads=N_HEADS, dropout=0.0, batch_first=True,
        )
        self.ln_ff2 = nn.LayerNorm(D_MODEL)
        self.ff2 = _ffn()
        self.mlp = nn.Sequential(
            nn.Linear(D_MODEL, MLP_HIDDEN),
            nn.ReLU(),
            nn.Linear(MLP_HIDDEN, MLP_HIDDEN),
            nn.ReLU(),
            nn.Linear(MLP_HIDDEN, MLP_HIDDEN // 2),
            nn.ReLU(),
            nn.Linear(MLP_HIDDEN // 2, 1),
        )
        # Shared bias. Shifts eta for every horizon; it cannot set three rates.
        if positive_ratio is not None:
            with torch.no_grad():
                self.mlp[-1].bias.fill_(_output_bias_from_prevalence(positive_ratio))
        # Free scalars. softplus below forces c3 > c5 > c7.
        self.a7 = nn.Parameter(torch.zeros(()))
        self.a5 = nn.Parameter(torch.zeros(()))
        self.a3 = nn.Parameter(torch.zeros(()))

    def cutpoints(self):
        """Ordered cutpoints. A larger score means death is sooner."""
        c7 = self.a7
        c5 = c7 + nn.functional.softplus(self.a5)
        c3 = c5 + nn.functional.softplus(self.a3)
        return c3, c5, c7

    def forward(self, fine, seasonal):
        """fine and seasonal are (batch, 60, 1536). Returns the score eta, (batch,)."""
        # Added before LayerNorm so the residual stream, not only the attention
        # input, carries the slot index. The same table marks both sequences.
        fine = fine + self.position
        seasonal = seasonal + self.position

        query = self.ln_f(fine)
        key = self.ln_s(seasonal)
        attended = self.cross_attn(query, key, key, need_weights=False)[0]
        hidden = fine + attended
        hidden = hidden + self.ff1(self.ln_ff1(hidden))
        normed = self.ln_self(hidden)
        hidden = hidden + self.self_attn(normed, normed, normed, need_weights=False)[0]
        hidden = hidden + self.ff2(self.ln_ff2(hidden))
        pooled = hidden.mean(dim=1)
        return self.mlp(pooled).squeeze(-1)


def link_probabilities(eta, c3, c5, c7):
    """Threshold probabilities (batch, 3) and class probabilities (batch, 4).

    Columns of the threshold tensor are 3, 5, and 7 days. Class columns are
    Y = 0, 1, 2, 3. Each class probability is the gap between adjacent cuts,
    so the four gaps sum to 1 and the cuts keep P(y3=1) <= P(y5=1) <= P(y7=1).
    """
    died_3 = torch.sigmoid(eta - c3)
    died_5 = torch.sigmoid(eta - c5)
    died_7 = torch.sigmoid(eta - c7)
    thresholds = torch.stack((died_3, died_5, died_7), dim=1)
    classes = torch.stack((
        1.0 - died_7,
        died_7 - died_5,
        died_5 - died_3,
        died_3,
    ), dim=1)
    return thresholds, classes


def focal_bce(eta, cutpoints, bits):
    """Mean focal loss over every (window, threshold) bit in the batch.

    The logit for a threshold is eta minus that threshold's cutpoint. A batch
    of 32 windows gives 96 terms. alpha and gamma match the MLP, so an easy bit
    is down-weighted and a hard bit stays close to ordinary BCE.
    """
    c3, c5, c7 = cutpoints
    logits = torch.stack((eta - c3, eta - c5, eta - c7), dim=1)
    return sigmoid_focal_loss(
        logits, bits.float(), alpha=FOCAL_ALPHA, gamma=FOCAL_GAMMA, reduction='mean',
    )


class PatchRows(Dataset):
    """One item is one fine-grained row, its seasonal row, and three labels.

    The memmaps stay on disk. Only the two rows for this index are cast to float32.
    """

    def __init__(self, fine, seasonal, fg_rows, seasonal_rows, labels, row_ids):
        self.fine = fine
        self.seasonal = seasonal
        self.fg_rows = fg_rows
        self.seasonal_rows = seasonal_rows
        self.labels = labels
        self.row_ids = np.asarray(row_ids, dtype=np.int64)

    def __len__(self):
        return len(self.row_ids)

    def __getitem__(self, idx):
        row = int(self.row_ids[idx])
        fine = np.array(self.fine[int(self.fg_rows[row])], dtype=np.float32, copy=True)
        seasonal = np.array(self.seasonal[int(self.seasonal_rows[row])], dtype=np.float32, copy=True)
        return (
            torch.from_numpy(fine),
            torch.from_numpy(seasonal),
            torch.from_numpy(self.labels[row].copy()),
        )


class PositivePointBatchSampler(Sampler):
    """Batches of whole windows with a fixed floor of positive (window, threshold) points.

    Each window carries one bit per threshold, so a batch of batch_size windows
    is batch_size * n_thresholds points. Positive windows (any bit is 1) are
    added until their positive bits reach target_points. The rest of the batch
    is all-zero windows.

    Both pools are shuffled once per epoch and walked in order. Negatives are
    used at most once per epoch. Positives are fewer than the batches need, so
    that list is reshuffled when it runs out. No window repeats inside a batch.
    """

    def __init__(self, labels, batch_size, target_points):
        labels = np.asarray(labels)
        self.batch_size = batch_size
        self.target_points = target_points
        self.positive_counts = labels.sum(axis=1)
        self.positive_indices = np.where(self.positive_counts > 0)[0]
        self.negative_indices = np.where(self.positive_counts == 0)[0]
        self.num_batches = math.ceil(len(labels) / batch_size)

    def __len__(self):
        return self.num_batches

    def __iter__(self):
        positives = np.random.permutation(self.positive_indices)
        negatives = np.random.permutation(self.negative_indices)
        pos_pointer = 0
        neg_pointer = 0

        for _ in range(self.num_batches):
            batch = []
            points = 0
            # Stop at the target, at a full batch, or when every positive is already here.
            while (points < self.target_points and len(batch) < self.batch_size
                   and len(batch) < len(positives)):
                if pos_pointer == len(positives):
                    positives = np.random.permutation(self.positive_indices)
                    pos_pointer = 0
                window = int(positives[pos_pointer])
                pos_pointer += 1
                # Can happen only right after a reshuffle.
                if window in batch:
                    continue
                batch.append(window)
                points += int(self.positive_counts[window])

            fill = self.batch_size - len(batch)
            batch.extend(negatives[neg_pointer:neg_pointer + fill].tolist())
            neg_pointer += fill

            np.random.shuffle(batch)
            if batch:
                yield batch


def assert_nested(labels):
    """Positive at 3 days must stay positive at 5 and at 7."""
    if np.any(np.diff(np.asarray(labels), axis=1) < 0):
        raise ValueError(
            'Labels must be nested: positive at one threshold implies positive at every longer one.'
        )


def split_by_baby(features, strata, baby_ids, n_splits=K):
    """Fold index pairs. Groups are baby ids, so every row of a baby stays together."""
    splitter = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=42)
    return list(splitter.split(features, strata, groups=baby_ids))


def _open_memmap(path):
    """Read-only patch matrix. Row shape is (60, 1536) float16."""
    if not path.is_file():
        raise FileNotFoundError(path)
    array = np.load(path, mmap_mode='r')
    if array.dtype != np.float16 or array.shape[1:] != (N_PATCHES, D_MODEL):
        raise ValueError(
            f'{path} is {array.dtype} {array.shape}, expected float16 (*, {N_PATCHES}, {D_MODEL}).'
        )
    return array


def _load_index(path):
    if not path.is_file():
        raise FileNotFoundError(path)
    with path.open('rb') as handle:
        index = pickle.load(handle)
    if not isinstance(index, dict):
        raise ValueError(f'{path} is not a key-to-row dict.')
    return index


def _labels_by_window(roster):
    """(mat_file, window_start, window_end) -> {threshold day: 0/1 or None}."""
    grouped = {}
    for row in roster.itertuples(index=False):
        key = (row.mat_file, int(row.window_start), int(row.window_end))
        slot = grouped.setdefault(key, {})
        day = int(row.threshold_days)
        value = None if pd.isna(row.label) else int(row.label)
        if day in slot and slot[day] != value:
            slot[day] = None
        else:
            slot.setdefault(day, value)
    return grouped


def _window_bits(slot):
    """Three labels in THRESHOLDS_DAYS order, or None when the window cannot train."""
    bits = []
    for day in THRESHOLDS_DAYS:
        value = slot.get(day)
        if value not in (0, 1):
            return None
        bits.append(value)
    bits = np.asarray([bits], dtype=np.int64)
    try:
        assert_nested(bits)
    except ValueError:
        return None
    return bits[0]


def load_patch_rows():
    """Join the roster to patch-row numbers. One emitted row per fine-grained slice.

    Several fine-grained slices of one 80-hour window share that window's seasonal
    row number. The seasonal embedding is not copied into each slice.
    """
    from labelled.training_data import create_window_key, index_fg_keys_by_80h

    roster_path = LABELED_DIR / 'sampled_windows_all_thresholds.pkl'
    if not roster_path.is_file():
        raise FileNotFoundError(roster_path)

    fine = _open_memmap(PATCH_DIR / 'fine_grained.npy')
    seasonal = _open_memmap(PATCH_DIR / 'seasonal.npy')
    fine_index = _load_index(PATCH_DIR / 'fine_grained_index.pkl')
    seasonal_index = _load_index(PATCH_DIR / 'seasonal_index.pkl')
    fg_by_window = index_fg_keys_by_80h(fine_index)
    grouped = _labels_by_window(pd.read_pickle(roster_path))

    fg_rows = []
    seasonal_rows = []
    labels = []
    baby_ids = []
    skipped = {'seasonal': 0, 'fine': 0, 'labels': 0}
    for (mat_file, window_start, window_end), slot in grouped.items():
        seasonal_key = create_window_key(mat_file, window_start, window_end)
        seasonal_row = seasonal_index.get(seasonal_key)
        if seasonal_row is None:
            skipped['seasonal'] += 1
            continue
        fg_keys = fg_by_window.get(seasonal_key, [])
        if not fg_keys:
            skipped['fine'] += 1
            continue
        bits = _window_bits(slot)
        if bits is None:
            skipped['labels'] += 1
            continue
        seasonal_row = int(seasonal_row)
        if not 0 <= seasonal_row < len(seasonal):
            raise IndexError(f'{seasonal_key} row {seasonal_row} is outside seasonal.npy')
        baby_id = seasonal_key.rsplit('_', 2)[0]
        for fg_key in sorted(fg_keys):
            fg_row = int(fine_index[fg_key])
            if not 0 <= fg_row < len(fine):
                raise IndexError(f'{fg_key} row {fg_row} is outside fine_grained.npy')
            fg_rows.append(fg_row)
            seasonal_rows.append(seasonal_row)
            labels.append(bits)
            baby_ids.append(baby_id)

    tprint(
        'Skipped windows: '
        f"no seasonal {skipped['seasonal']}, "
        f"no fine-grained {skipped['fine']}, "
        f"missing or non-nested labels {skipped['labels']}"
    )
    if not fg_rows:
        tprint('No patch rows to train on.')
        return None

    label_matrix = np.stack(labels).astype(np.int64)
    assert_nested(label_matrix)
    return {
        'fine': fine,
        'seasonal': seasonal,
        'fg_rows': np.asarray(fg_rows, dtype=np.int64),
        'seasonal_rows': np.asarray(seasonal_rows, dtype=np.int64),
        'labels': label_matrix,
        'baby_ids': np.asarray(baby_ids),
    }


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
    """bfloat16 matmul on CUDA. Weights stay float32."""
    return torch.autocast(
        device_type='cuda', dtype=torch.bfloat16, enabled=(device == 'cuda'),
    )


def _move_batch(fine, seasonal, bits, device):
    non_blocking = device == 'cuda'
    return (
        fine.to(device, non_blocking=non_blocking),
        seasonal.to(device, non_blocking=non_blocking),
        bits.to(device, non_blocking=non_blocking),
    )


def _class_prediction(eta, cutpoints):
    """Ordinal class from the cumulative gaps. Not part of the training loss."""
    _thresholds, classes = link_probabilities(eta, *cutpoints)
    return classes.argmax(dim=1)


def _run_epoch(model, loader, device, optimizer=None, interval_losses=None):
    """Train when an optimizer is passed. Returns mean focal loss and class accuracy.

    Accuracy is computed on this pass. A second walk would reread every memmap row.
    """
    training = optimizer is not None
    model.train(training)
    total = 0.0
    correct = 0
    count = 0
    interval_loss = 0.0
    context = torch.enable_grad() if training else torch.inference_mode()
    with context:
        for batch_idx, (fine, seasonal, bits) in enumerate(loader, start=1):
            fine, seasonal, bits = _move_batch(fine, seasonal, bits, device)
            with _cuda_autocast(device):
                eta = model(fine, seasonal)
                loss = focal_bce(eta, model.cutpoints(), bits)
            with torch.no_grad():
                predicted = _class_prediction(eta.detach(), model.cutpoints())
            if training:
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()
            batch_n = bits.size(0)
            total += loss.item() * batch_n
            correct += (predicted == bits.sum(dim=1)).sum().item()
            count += batch_n
            if training and interval_losses is not None:
                interval_loss += loss.item()
                if batch_idx % 5 == 0:
                    interval_losses.append(interval_loss / 5)
                    interval_loss = 0.0
    remaining = len(loader) % 5
    if training and interval_losses is not None and remaining > 0:
        interval_losses.append(interval_loss / remaining)
    return total / max(count, 1), correct / max(count, 1)


def _save_accuracy_curve(train_accs, val_accs, val_epochs, path):
    """Per-fold train (every epoch) and val (every 5 epochs) class-accuracy PNG."""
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


def _predict_thresholds(model, dataset, device):
    """One forward per batch. Returns (n, 3) probabilities for 3, 5, and 7 days."""
    model.eval()
    loader = DataLoader(
        dataset,
        batch_size=INFER_BATCH_SIZE,
        pin_memory=(device == 'cuda'),
    )
    chunks = []
    with torch.inference_mode():
        for fine, seasonal, _bits in loader:
            fine, seasonal, _bits = _move_batch(fine, seasonal, _bits, device)
            with _cuda_autocast(device):
                _thresholds, _classes = link_probabilities(model(fine, seasonal), *model.cutpoints())
            # NumPy cannot store bfloat16.
            chunks.append(_thresholds.float().cpu())
    if not chunks:
        return np.zeros((0, len(THRESHOLDS_DAYS)), dtype=np.float32)
    return torch.cat(chunks).numpy()


def _subset(loaded, row_ids):
    return PatchRows(
        loaded['fine'], loaded['seasonal'], loaded['fg_rows'], loaded['seasonal_rows'],
        loaded['labels'], row_ids,
    )


def train(output_dir):
    """Five baby-grouped folds. One module per fold scores every threshold."""
    loaded = load_patch_rows()
    if loaded is None:
        return
    labels = loaded['labels']
    baby_ids = loaded['baby_ids']
    y_class = labels.sum(axis=1)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    horizon_dirs = {}
    for threshold_days in THRESHOLDS_DAYS:
        horizon_dir = output_dir / f'{threshold_days}d'
        horizon_dir.mkdir(parents=True, exist_ok=True)
        horizon_dirs[threshold_days] = horizon_dir

    tprint(f"\n{'=' * 80}")
    tprint(f'Thresholds: {list(THRESHOLDS_DAYS)} days, one shared model ({LOSS_NAME})')
    tprint(f'Patches: {N_PATCHES} x {D_MODEL}')
    tprint('=' * 80)
    for column, threshold_days in enumerate(THRESHOLDS_DAYS):
        values = labels[:, column]
        tprint(
            f'  {threshold_days}d: pos rate {values.mean():.3f} ({int(values.sum())} positives)'
        )
    tprint(f'Rows: {len(labels)} | Babies: {len(set(baby_ids.tolist()))} | Folds: {K}')
    tprint(f'Curves: {output_dir}')
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    # "high" enables TF32 for the Linear GEMMs. The default "highest" forces full float32.
    if device == 'cuda':
        torch.set_float32_matmul_precision('high')
    tprint(f'Device: {device} | matmul precision: {torch.get_float32_matmul_precision()}')
    tprint('=' * 80)

    per_horizon = {
        threshold_days: {'fold_metrics': [], 'fold_curve_data': [], 'y_true': [], 'y_probs': []}
        for threshold_days in THRESHOLDS_DAYS
    }
    folds = split_by_baby(np.zeros((len(labels), 1)), y_class, baby_ids)
    pin = device == 'cuda'

    for fold, (train_idx, val_idx) in enumerate(folds, start=1):
        # p is over every (window, threshold) point in the training fold.
        train_labels = labels[train_idx]
        p = float(train_labels.mean()) if len(train_idx) else 0.0
        # Batches are sampled at three times that rate. The bias starts at p itself.
        q = min(3.0 * p, 1.0)
        points_per_batch = BATCH_SIZE * train_labels.shape[1]
        target_points = int(round(q * points_per_batch))
        output_bias = _output_bias_from_prevalence(p)
        tprint(
            f'Fold {fold}/{K}: {len(train_idx)} train windows, {len(val_idx)} val windows, '
            f'{EPOCHS} epochs | p {p:.4f} | q {q:.4f} | '
            f'target {target_points} positive points per {points_per_batch} | '
            f'output bias {output_bias:.4f}'
        )
        model = PatchOrdinalTransformer(positive_ratio=p).to(device)
        optimizer = torch.optim.Adam(model.parameters(), lr=LR)
        train_loader = DataLoader(
            _subset(loaded, train_idx),
            batch_sampler=PositivePointBatchSampler(train_labels, BATCH_SIZE, target_points),
            pin_memory=pin,
        )
        val_rows = _subset(loaded, val_idx)
        val_loader = DataLoader(val_rows, batch_size=INFER_BATCH_SIZE, pin_memory=pin)
        train_losses, train_accs, interval_losses = [], [], []
        val_losses, val_accs, val_epochs = [], [], []
        for epoch in range(1, EPOCHS + 1):
            tprint(f'  fold {fold} epoch {epoch}/{EPOCHS}')
            train_loss, train_acc = _run_epoch(
                model, train_loader, device, optimizer, interval_losses,
            )
            train_losses.append(train_loss)
            train_accs.append(train_acc)
            if epoch % 5 == 0:
                val_loss, val_acc = _run_epoch(model, val_loader, device)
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

        # One pass reads both sequences and returns every threshold probability.
        threshold_probs = _predict_thresholds(model, val_rows, device)
        for column, threshold_days in enumerate(THRESHOLDS_DAYS):
            probs = threshold_probs[:, column]
            labels_t = labels[val_idx, column]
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
        crossed = float(np.mean(threshold_probs[:, 0] > threshold_probs[:, -1]))
        tprint(
            f'  val rows with P({THRESHOLDS_DAYS[0]}d) > P({THRESHOLDS_DAYS[-1]}d): '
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
        path = output_dir / f'results_{threshold_days}d_focal_transformer.pkl'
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
                    'loss_type': LOSS_NAME,
                    'alpha': FOCAL_ALPHA,
                    'gamma': FOCAL_GAMMA,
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
    parser = argparse.ArgumentParser(description='Ordinal cross-attention transformer')
    parser.add_argument(
        '--output-dir',
        default=str(RESULTS_DIR.parent / 'results_transformerclassifier'),
        help='Folder for pickles and plots. Horizon subfolders are created inside it.',
    )
    args = parser.parse_args()
    train(args.output_dir)


if __name__ == '__main__':
    main()
