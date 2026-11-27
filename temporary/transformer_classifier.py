#!/usr/bin/env python3
"""Ordinal cross-attention model on Chronos patch rows (labelled only).

One row is one fine-grained slice plus the seasonal row of the same 80-hour
window. The two sequences stay separate. Run from experiment_files/:

  python transformer_classifier.py --alpha 0.90 0.95 --gamma 5 --lr 0.0006 --l2 0.0001

Train babies are swept. The winner is refit on train plus validation, then the
held-out test babies are scored. Plots and pickles go under the output
directory, with 3d/, 5d/, and 7d/ subfolders. The W&B charts are the MLP
figures, fed one row per bit. The PNGs stay on the sampler loss and the
ordinal accuracy.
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
    _chart_step,
    _emit_holdout_figures,
    _group_metrics,
    _tally_class,
    _plot_pr_curve,
    _plot_roc_curve,
    _pooled_by_horizon,
    _predictions_from_probs,
    _save_confusion_matrix_plot,
    _save_interval_loss_curve,
    _setting_token,
    _strip_epoch,
    _wandb_close,
    _wandb_open,
    group_folds,
    iter_hparams,
    role_indices,
    select_hparams,
)

# Training batch stays 32. Eval has no backward graph, so it can take a wider batch.
BATCH_SIZE = 32
INFER_BATCH_SIZE = 128
N_PATCHES = 60
D_MODEL = 1536
N_HEADS = 4
FFN_DIM = 4 * D_MODEL
MLP_HIDDEN = 1024
# Default for split_by_baby. train() takes its fold counts from the CLI.
K = 5
DECISION_THRESHOLD = 0.5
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


def focal_bce(eta, cutpoints, bits, alpha, gamma):
    """Mean focal loss over every (window, threshold) bit in the batch.

    The logit for a threshold is eta minus that threshold's cutpoint. A batch
    of 32 windows gives 96 terms. alpha and gamma come from the sweep.
    """
    c3, c5, c7 = cutpoints
    logits = torch.stack((eta - c3, eta - c5, eta - c7), dim=1)
    return sigmoid_focal_loss(
        logits, bits.float(), alpha=alpha, gamma=gamma, reduction='mean',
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


def _run_epoch(model, loader, device, optimizer=None, interval_losses=None, *, alpha, gamma, chart=None):
    """Train when an optimizer is passed. Returns mean focal loss and ordinal accuracy.

    The returned accuracy is the ordinal class, for the PNG. chart, when passed
    on a training call, records the per-bit 0.5 call from this same forward.
    A second walk would reread every memmap row after the weights have moved.
    The returned loss is the focal mean. Adam's weight decay is not added to it.
    """
    training = optimizer is not None
    model.train(training)
    total = 0.0
    correct = 0
    count = 0
    interval_loss = 0.0
    class_n = [0, 0]
    class_loss_sum = [0.0, 0.0]
    class_correct = [0, 0]
    context = torch.enable_grad() if training else torch.inference_mode()
    with context:
        for batch_idx, (fine, seasonal, bits) in enumerate(loader, start=1):
            fine, seasonal, bits = _move_batch(fine, seasonal, bits, device)
            with _cuda_autocast(device):
                eta = model(fine, seasonal)
                cuts = model.cutpoints()
                # The chart needs each bit. The backward uses their mean, which is focal_bce.
                if chart is not None and training:
                    logits = torch.stack((eta - cuts[0], eta - cuts[1], eta - cuts[2]), dim=1)
                    bit_loss = sigmoid_focal_loss(
                        logits, bits.float(), alpha=alpha, gamma=gamma, reduction='none',
                    )
                    loss = bit_loss.mean()
                else:
                    bit_loss = None
                    loss = focal_bce(eta, cuts, bits, alpha, gamma)
            with torch.no_grad():
                predicted = _class_prediction(eta.detach(), cuts)
                if bit_loss is not None:
                    pred = (torch.sigmoid(logits.detach().float()) >= DECISION_THRESHOLD).long()
                    _tally_class(bit_loss, bits, pred, class_n, class_loss_sum, class_correct)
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
    if chart is not None and training:
        by_class, pooled = _chart_step(class_n, class_loss_sum, class_correct)
        chart['by_class'] = by_class
        chart['pooled'] = pooled
    return total / max(count, 1), correct / max(count, 1)


def _save_loss_curve(train_losses, eval_losses, eval_epochs, path, eval_name):
    """Train every epoch, and the held-out split every epoch."""
    train_epochs = np.arange(1, len(train_losses) + 1)
    plt.figure(figsize=(8, 5))
    plt.plot(train_epochs, train_losses, label='Train (every epoch)')
    plt.plot(eval_epochs, eval_losses, label=f'{eval_name} (every epoch)', marker='o', markersize=4)
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.title('Training and held-out loss')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.close()


def _save_accuracy_curve(train_accs, eval_accs, eval_epochs, path, eval_name):
    """Train every epoch, and the held-out split every epoch."""
    train_epochs = np.arange(1, len(train_accs) + 1)
    plt.figure(figsize=(8, 5))
    plt.plot(train_epochs, train_accs, label='Train (every epoch)')
    plt.plot(eval_epochs, eval_accs, label=f'{eval_name} (every epoch)', marker='o', markersize=4)
    plt.xlabel('Epoch')
    plt.ylabel('Accuracy')
    plt.title('Training and held-out accuracy')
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


def _flat_bits(matrix):
    """(n, 3) columns are 3, 5, and 7 days. Index 0, 1, 2 stays on its column.

    None as the horizon index would collapse the three ROC charts into one.
    """
    matrix = np.asarray(matrix)
    n_windows, n_horizons = matrix.shape
    horizon = np.tile(np.arange(n_horizons, dtype=np.int64), n_windows)
    return matrix.reshape(-1), horizon


def _bit_chart_rows(model, rows, device, alpha, gamma):
    """One forward per held-out window. Each of the three bits is one chart row.

    Predictions are the 0.5 call on each bit. The ordinal class would make the
    class charts wrong. select_hparams does not read this pass.
    """
    model.eval()
    loader = DataLoader(
        rows, batch_size=INFER_BATCH_SIZE, pin_memory=(device == 'cuda'),
    )
    losses, probs, labels = [], [], []
    with torch.inference_mode():
        for fine, seasonal, bits in loader:
            fine, seasonal, bits = _move_batch(fine, seasonal, bits, device)
            with _cuda_autocast(device):
                eta = model(fine, seasonal)
                c3, c5, c7 = model.cutpoints()
                logits = torch.stack((eta - c3, eta - c5, eta - c7), dim=1)
                bit_loss = sigmoid_focal_loss(
                    logits, bits.float(), alpha=alpha, gamma=gamma, reduction='none',
                )
                thresholds, _classes = link_probabilities(eta, c3, c5, c7)
            # NumPy cannot store bfloat16.
            losses.append(bit_loss.float().cpu())
            probs.append(thresholds.float().cpu())
            labels.append(bits.cpu())
    if not losses:
        empty = np.zeros(0, dtype=np.float32)
        horizon = np.zeros(0, dtype=np.int64)
        return {
            'losses': empty,
            'preds': empty.astype(np.int64),
            'labels': empty.astype(np.int64),
            'probs': empty,
            'horizon': horizon,
        }
    loss_m = torch.cat(losses).numpy()
    prob_m = torch.cat(probs).numpy()
    label_m = torch.cat(labels).numpy()
    flat_loss, horizon = _flat_bits(loss_m)
    flat_prob, _ = _flat_bits(prob_m)
    flat_label, _ = _flat_bits(label_m)
    return {
        'losses': flat_loss,
        'preds': (flat_prob >= DECISION_THRESHOLD).astype(np.int64),
        'labels': flat_label.astype(np.int64),
        'probs': flat_prob,
        'horizon': horizon,
    }


def _append_chart_epoch(history, pooled, rows):
    """Scalars for the epoch curve. The per-row losses stay out of the history."""
    by_day = _group_metrics(
        rows['losses'], rows['preds'], rows['labels'], rows['horizon'], THRESHOLDS_DAYS,
    )
    history.append(_strip_epoch(by_day))
    pooled.append(_pooled_by_horizon(
        rows['losses'], rows['preds'], rows['labels'], rows['horizon'], THRESHOLDS_DAYS,
    ))
    return by_day


def _sampler_target(train_labels):
    """Positive-bit target for this stage's own rows. Copies are not in p."""
    p = float(train_labels.mean()) if len(train_labels) else 0.0
    q = min(3.0 * p, 1.0)
    points_per_batch = BATCH_SIZE * int(train_labels.shape[1])
    target_points = int(round(q * points_per_batch))
    return p, target_points


def _save_stage_curves(curves, prefix, eval_name):
    _save_loss_curve(
        curves['train_losses'], curves['eval_losses'], curves['eval_epochs'],
        f'{prefix}_loss.png', eval_name,
    )
    _save_accuracy_curve(
        curves['train_accs'], curves['eval_accs'], curves['eval_epochs'],
        f'{prefix}_accuracy.png', eval_name,
    )
    _save_interval_loss_curve(curves['train_interval_losses'], f'{prefix}_interval_loss.png')
    tprint(f'  saved {prefix}_loss.png and {prefix}_accuracy.png')


def _fit_stage(loaded, train_ids, eval_ids, epochs, alpha, gamma, lr, l2, device, pin, stage_name):
    """New model on train_ids. Score eval_ids every epoch, with no weight update.

    The last _run_epoch eval loss is the number a sweep compares. The train chart
    comes from that training forward. The eval chart is a second forward and is
    not that number. Test ids must not be passed here until the winner is chosen.
    """
    labels = loaded['labels']
    train_labels = labels[train_ids]
    p, target_points = _sampler_target(train_labels)
    tprint(
        f'{stage_name}: {len(train_ids)} train windows, {len(eval_ids)} eval windows, '
        f'{epochs} epochs | p {p:.4f} | target {target_points} positive points | '
        f'output bias {_output_bias_from_prevalence(p):.4f} | '
        f'alpha {alpha} gamma {gamma} lr {lr} l2 {l2}'
    )
    # New weights each stage. The refit does not continue the sweep model.
    model = PatchOrdinalTransformer(positive_ratio=p).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=l2)
    train_loader = DataLoader(
        _subset(loaded, train_ids),
        batch_sampler=PositivePointBatchSampler(train_labels, BATCH_SIZE, target_points),
        pin_memory=pin,
    )
    eval_rows = _subset(loaded, eval_ids)
    eval_loader = DataLoader(eval_rows, batch_size=INFER_BATCH_SIZE, pin_memory=pin)
    train_losses, train_accs, interval_losses = [], [], []
    eval_losses, eval_accs, eval_epochs = [], [], []
    train_history, eval_history = [], []
    pooled_train, pooled_eval = [], []
    cdf_by_day = None
    last_eval = None
    for epoch in range(1, epochs + 1):
        chart = {}
        train_loss, train_acc = _run_epoch(
            model, train_loader, device, optimizer, interval_losses,
            alpha=alpha, gamma=gamma, chart=chart,
        )
        # Eval rows are scored once. The sampler is not used on them.
        eval_loss, eval_acc = _run_epoch(
            model, eval_loader, device, alpha=alpha, gamma=gamma,
        )
        train_losses.append(train_loss)
        train_accs.append(train_acc)
        eval_losses.append(eval_loss)
        eval_accs.append(eval_acc)
        eval_epochs.append(epoch)
        # Held-out rows were not in the training step. ROC and the CDF need them.
        raw_eval = _bit_chart_rows(model, eval_rows, device, alpha, gamma)
        train_history.append(chart['by_class'])
        pooled_train.append(chart['pooled'])
        eval_by_day = _append_chart_epoch(eval_history, pooled_eval, raw_eval)
        if epoch == epochs:
            # Ranking charts and the CDF use the rows. Earlier epochs keep the scalars.
            cdf_by_day = eval_by_day
            last_eval = {
                'labels': raw_eval['labels'],
                'probs': raw_eval['probs'],
                'horizon': raw_eval['horizon'],
                'threshold_days': THRESHOLDS_DAYS,
            }
        tprint(
            f'  {stage_name} epoch {epoch}/{epochs}: '
            f'train loss={train_loss:.4f} acc={train_acc:.3f} | '
            f'eval loss={eval_loss:.4f} acc={eval_acc:.3f}'
        )
    curves = {
        'train_losses': train_losses,
        'train_accs': train_accs,
        'train_interval_losses': interval_losses,
        'eval_losses': eval_losses,
        'eval_accs': eval_accs,
        'eval_epochs': eval_epochs,
    }
    charts = {
        'train_history': train_history,
        'eval_history': eval_history,
        'pooled_train': pooled_train,
        'pooled_eval': pooled_eval,
        'cdf_by_day': cdf_by_day,
        'last_eval': last_eval,
    }
    return model, eval_rows, float(eval_losses[-1]), curves, charts


def _write_horizon_plots(model, eval_rows, eval_idx, labels, horizon_dirs, tag, device):
    """ROC, PR, and the 0.5 confusion matrix for each horizon of this split."""
    threshold_probs = _predict_thresholds(model, eval_rows, device)
    metrics = {}
    for column, threshold_days in enumerate(THRESHOLDS_DAYS):
        probs = threshold_probs[:, column]
        labels_t = labels[eval_idx, column]
        scores = _metrics(labels_t, probs)
        metrics[threshold_days] = scores
        pr_curve = _compute_pr_curve(labels_t, probs)
        roc_curve_data = _compute_roc_curve(labels_t, probs)
        horizon_prefix = os.path.join(horizon_dirs[threshold_days], tag)
        _plot_pr_curve(pr_curve, f'{horizon_prefix}_pr.png')
        _plot_roc_curve(roc_curve_data, f'{horizon_prefix}_roc.png')
        matrix = _confusion_matrix_counts(labels_t, _predictions_from_probs(probs))
        _save_confusion_matrix_plot(
            matrix, f'{horizon_prefix}_confusion_matrix.png',
            title=(
                f'{threshold_days}d {tag} confusion matrix '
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
        f'  rows with P({THRESHOLDS_DAYS[0]}d) > P({THRESHOLDS_DAYS[-1]}d): {crossed:.1%}'
    )
    return metrics


def train(
    output_dir, alphas, gammas, lrs, l2s, n_folds, n_train_folds, n_val_folds,
    hp_epochs, train_epochs,
):
    """Sweep on train babies, refit the winner on train plus validation, score test."""
    if hp_epochs < 1 or train_epochs < 1:
        raise ValueError('hp-epochs and train-epochs must be at least 1')
    loaded = load_patch_rows()
    if loaded is None:
        return
    labels = loaded['labels']
    baby_ids = loaded['baby_ids']
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    horizon_dirs = {}
    for threshold_days in THRESHOLDS_DAYS:
        horizon_dir = output_dir / f'{threshold_days}d'
        horizon_dir.mkdir(parents=True, exist_ok=True)
        horizon_dirs[threshold_days] = horizon_dir

    # Same baby split as the MLP: first folds train, next validate, the rest are test.
    folds = group_folds(baby_ids, labels.sum(axis=1), n_folds)
    train_idx, val_idx, test_idx = role_indices(folds, n_train_folds, n_val_folds)
    tprint(f"\n{'=' * 80}")
    tprint(f'Thresholds: {list(THRESHOLDS_DAYS)} days, one shared model')
    tprint(f'Patches: {N_PATCHES} x {D_MODEL}')
    tprint(
        f'Holdout babies: folds={n_folds} train_folds={n_train_folds} '
        f'val_folds={n_val_folds} test_folds={n_folds - n_train_folds - n_val_folds} | '
        f'rows train={len(train_idx)} val={len(val_idx)} test={len(test_idx)}'
    )
    for column, threshold_days in enumerate(THRESHOLDS_DAYS):
        values = labels[:, column]
        tprint(
            f'  {threshold_days}d: pos rate {values.mean():.3f} ({int(values.sum())} positives)'
        )
    tprint(f'Rows: {len(labels)} | Babies: {len(set(baby_ids.tolist()))}')
    tprint(f'Curves: {output_dir}')
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    # "high" enables TF32 for the Linear GEMMs. The default "highest" forces full float32.
    if device == 'cuda':
        torch.set_float32_matmul_precision('high')
    tprint(f'Device: {device} | matmul precision: {torch.get_float32_matmul_precision()}')
    tprint('=' * 80)
    pin = device == 'cuda'

    def _logged_stage(kind, job_type, name, alpha, gamma, lr, l2, train_ids, eval_ids, epochs):
        # Failed init raises. Close in finally or the next candidate collides with this run.
        _wandb_open(str(output_dir), job_type, name, {
            'alpha': alpha,
            'gamma': gamma,
            'lr': lr,
            'l2': l2,
            'hp_epochs': hp_epochs,
            'train_epochs': train_epochs,
        })
        try:
            model, eval_rows, eval_loss, curves, charts = _fit_stage(
                loaded, train_ids, eval_ids, epochs, alpha, gamma, lr, l2, device, pin, name,
            )
            _save_stage_curves(curves, os.path.join(output_dir, name), kind)
            _emit_holdout_figures(
                kind,
                charts['eval_history'],
                charts['train_history'],
                charts['pooled_train'],
                charts['pooled_eval'],
                charts['cdf_by_day'],
                charts['last_eval'],
            )
            return model, eval_rows, eval_loss
        finally:
            _wandb_close()

    def score(alpha, gamma, lr, l2):
        token = _setting_token(True, alpha, gamma, lr, l2)
        model, _eval_rows, val_loss = _logged_stage(
            'val', 'sweep', token, alpha, gamma, lr, l2, train_idx, val_idx, hp_epochs,
        )
        # The refit starts over. These weights must not be kept.
        del model
        return val_loss

    winner, tried = select_hparams(
        iter_hparams(alphas, gammas, lrs, l2s, True), score,
    )
    tprint(
        f"Winner alpha={winner['alpha']} gamma={winner['gamma']} lr={winner['lr']} "
        f"l2={winner['l2']} val_loss={winner['val_loss']}"
    )
    fit_idx = np.concatenate([train_idx, val_idx])
    refit_token = 'refit_' + _setting_token(
        True, winner['alpha'], winner['gamma'], winner['lr'], winner['l2'],
    )
    model, test_rows, _test_loss = _logged_stage(
        'test', 'refit', refit_token,
        winner['alpha'], winner['gamma'], winner['lr'], winner['l2'],
        fit_idx, test_idx, train_epochs,
    )
    test_metrics = _write_horizon_plots(
        model, test_rows, test_idx, labels, horizon_dirs, refit_token, device,
    )
    del model

    loss_name = f"Focal (alpha={winner['alpha']}, gamma={winner['gamma']})"
    for threshold_days, scores in test_metrics.items():
        path = output_dir / f'results_{threshold_days}d_focal_transformer.pkl'
        with path.open('wb') as handle:
            pickle.dump(
                {
                    'selection': tried,
                    'winner': winner,
                    'test_metrics': scores,
                    'hp_epochs': hp_epochs,
                    'train_epochs': train_epochs,
                    'loss_type': loss_name,
                    'alpha': winner['alpha'],
                    'gamma': winner['gamma'],
                    'lr': winner['lr'],
                    'l2': winner['l2'],
                    'thresholds': list(THRESHOLDS_DAYS),
                    'curve_output_dir': str(horizon_dirs[threshold_days]),
                },
                handle,
            )
        tprint(f'\n{threshold_days}d test metrics')
        for name in METRIC_NAMES:
            tprint(f'  {name:18s}: {scores[name]:.4f}')
        tprint(f'Saved: {path}')
    tprint(f'Saved curves: {output_dir}/')


def main():
    parser = argparse.ArgumentParser(description='Ordinal cross-attention transformer')
    parser.add_argument(
        '--output-dir',
        default=str(RESULTS_DIR.parent / 'results_transformerclassifier'),
        help='Folder for pickles and plots. Horizon subfolders are created inside it.',
    )
    parser.add_argument('--alpha', type=float, nargs='+', required=True, help='Focal alpha values to try')
    parser.add_argument('--gamma', type=float, nargs='+', required=True, help='Focal gamma values to try')
    parser.add_argument('--lr', type=float, nargs='+', required=True, help='Learning rates to try')
    parser.add_argument(
        '--l2', type=float, nargs='+', required=True,
        help='Adam weight decay on every parameter.',
    )
    parser.add_argument('--folds', type=int, default=5, help='Baby groups. The rest after train and val are test')
    parser.add_argument('--train-folds', type=int, default=3)
    parser.add_argument('--val-folds', type=int, default=1)
    parser.add_argument('--hp-epochs', type=int, default=10, help='Epochs for each hyperparameter candidate')
    parser.add_argument('--train-epochs', type=int, default=50, help='Epochs for the refit on train+val')
    args = parser.parse_args()
    train(
        args.output_dir, args.alpha, args.gamma, args.lr, args.l2,
        args.folds, args.train_folds, args.val_folds, args.hp_epochs, args.train_epochs,
    )


if __name__ == '__main__':
    main()
