"""Step 5: MLP on Chronos embeddings (no Chronos in this module).

Pipeline role
-------------
Takes labeled (and optional unlabeled) embeddings from Step 4. Eval is
always labeled. Unlabeled died-file NaNs are gapped per epoch / batch fill.

Labelled runs (no unlabeled sites) select on train/val babies, refit on
train+val, and score test babies once. The gap path stays k-fold.

Called from main.classify via train_and_save_results. Artifact suffix
comes from classify (seasonal='', FG=_fine_grained, concat=_concat, mix).

classify --multi-threshold calls train_and_save_results_multi_threshold:
ONE model, one window, three ordered logits. Labelled only. The horizon
is not an input.

Outputs
-------
  results/training_curves_{N}d_{focal|ce}[suffix]/
  results/results_{N}d_{focal|ce}[suffix].pkl
  results/training_curves_{focal|ce}[suffix]_multi/{N}d/   (--multi-threshold)
  results/results_{N}d_{focal|ce}[suffix]_multi.pkl        (--multi-threshold)
  {curve_dir}/{N}d/class_curves/                           (labelled holdout only)
"""

import itertools
import os
import pickle as pl
import time
import traceback

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import (
    accuracy_score,
    auc,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import StratifiedGroupKFold
from torch.utils.data import DataLoader, Dataset
from torchvision.ops import sigmoid_focal_loss

import math
from torch.utils.data import Sampler

from log_utils import tprint

def _load_env_file():
    """Read the repo-root .env. The CHTC image has no python-dotenv, so load_dotenv never set the key."""
    if os.environ.get('WANDB_API_KEY'):
        return
    candidates = [
        os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), '.env'),
        os.path.join(os.getcwd(), '.env'),
    ]
    path = next((item for item in candidates if os.path.isfile(item)), None)
    if path is None:
        tprint('wandb off: .env not found next to the repo or in the job directory')
        return
    with open(path) as handle:
        for raw in handle:
            line = raw.strip()
            if not line or line.startswith('#') or '=' not in line:
                continue
            key, value = line.split('=', 1)
            key = key.strip()
            if key.startswith('export '):
                key = key[len('export '):].strip()
            if not key or key in os.environ:
                continue
            os.environ[key] = value.strip().strip('"').strip("'")
    if os.environ.get('WANDB_API_KEY'):
        tprint(f'wandb: read WANDB_API_KEY from {path}')
    else:
        tprint(f'wandb off: {path} has no WANDB_API_KEY')


_load_env_file()

from constants import (
    BINNING_FINE_GRAINED,
    DEATH_GAP_PATH,
    FINE_GRAINED_OUTPUT_SUFFIX,
    RESULTS_DIR,
    UNLABELED_BATCH_POSITIVE_RATIO,
    US_PER_SECOND,
)
from unlabelled.gap_labels import apply_gap_labels, get_gap_sampler


class EmbeddingDataset(Dataset):
    """Indexable (embedding, label) pairs for DataLoader."""

    def __init__(self, embedding_matrix, labels):
        """Store N×D embeddings and N labels as float tensors."""
        self.embeddings = torch.FloatTensor(embedding_matrix)
        self.labels = torch.FloatTensor(labels)

    def __len__(self):
        """Number of windows in this split."""
        return len(self.labels)

    def __getitem__(self, idx):
        """Return (embedding, label) for one window."""
        return self.embeddings[idx], self.labels[idx]


def _output_bias_from_prevalence(positive_ratio, eps=1e-6):
    """Initialize output bias as log(p / (1 - p)), p = positives / total."""
    p = float(np.clip(positive_ratio, eps, 1.0 - eps))
    return math.log(p / (1.0 - p))


def _twice_capped(positive_rate):
    """Batch target min(2p, 1). p is this fold's training labels, not the full table."""
    return min(2.0 * float(positive_rate), 1.0)


class Classifier(nn.Module):
    """MLP head: embedding dim → hidden widths → 1 logit, or 3 ordered logits.

    Site and k-fold jobs do not take --hidden, so they keep 1024, 1024, 512.
    Multi-threshold sets n_outputs=3. Those three numbers stay in horizon order.
    """

    def __init__(self, dim, hidden_sizes=(1024, 1024, 512), positive_ratio=None, n_outputs=1):
        """Build the MLP. hidden_sizes is one architecture, for example (2056, 1290, 34)."""
        super().__init__()
        if n_outputs not in (1, 3):
            raise ValueError('n_outputs must be 1 or 3')
        widths = [int(width) for width in hidden_sizes]
        if not widths or any(width < 1 for width in widths):
            raise ValueError(f'hidden widths must be positive integers, got {hidden_sizes}')
        layers = []
        in_dim = dim
        for width in widths:
            layers.append(nn.Linear(in_dim, width))
            layers.append(nn.ReLU())
            in_dim = width
        # The last layer has no ReLU. The loss reads the logit.
        layers.append(nn.Linear(in_dim, n_outputs))
        self.net = nn.Sequential(*layers)
        self.n_outputs = n_outputs
        # Bias init matches train-fold prevalence so the first logit is not ~0.5.
        # For three horizons only z3 is shifted. z5 and z7 stay 0, so the gaps
        # start at ln 2 and 2 ln 2.
        if positive_ratio is not None:
            with torch.no_grad():
                bias = _output_bias_from_prevalence(positive_ratio)
                if n_outputs == 1:
                    self.net[-1].bias.fill_(bias)
                else:
                    self.net[-1].bias.zero_()
                    self.net[-1].bias[0] = bias

    def forward(self, x):
        """One logit (batch,) or three ordered logits (batch, 3)."""
        raw = self.net(x.view(x.size(0), -1))
        if self.n_outputs == 1:
            # squeeze(-1) keeps dim when batch_size == 1.
            return raw.squeeze(-1)
        # s3 < s5 < s7 because softplus is positive. A baby can still change
        # rank across horizons, since each baby has its own gaps.
        s3 = raw[:, 0]
        s5 = s3 + nn.functional.softplus(raw[:, 1])
        s7 = s5 + nn.functional.softplus(raw[:, 2])
        return torch.stack((s3, s5, s7), dim=1)



class UniformClassBatchSampler(Sampler):
    """One epoch is a fixed multiset: k copies of every positive, every negative once.

    k is `positive_copies`. The batch positive ratio is not chosen separately.
    It is the positive share of that multiset, so both arrays run out together.
    Shuffling changes order only. A partial redraw would make epoch losses
    incomparable, so the fractional part of k is chosen once per sampler.
    """

    def __init__(self, labels, batch_size, positive_copies=2, seat_share=None):
        """Index each class once. The extra positives for a fractional k stay frozen.

        seat_share is the multi-threshold path. Labels are then (windows, 3).
        Each window is taken once, and a label-1 window has any bit equal to 1.
        """
        if batch_size < 1:
            raise ValueError('batch_size must be positive')
        if positive_copies < 0:
            raise ValueError('positive_copies must be >= 0')
        self.labels = np.asarray(labels)
        self.batch_size = int(batch_size)
        self.seat_share = None if seat_share is None else float(seat_share)
        if self.labels.ndim == 2:
            if self.seat_share is None:
                raise ValueError('bit labels need seat_share')
            self.positive_copies = 1.0
            self.positive_indices = np.where(self.labels.sum(axis=1) > 0)[0]
            self.negative_indices = np.where(self.labels.sum(axis=1) == 0)[0]
            self.extra_positive_indices = np.array([], dtype=np.int64)
            return
        self.positive_copies = float(positive_copies)
        self.positive_indices = np.where(self.labels == 1)[0]
        self.negative_indices = np.where(self.labels == 0)[0]
        self.extra_positive_indices = self._frozen_fraction()

    def _frozen_fraction(self):
        """The non-integer part of k, chosen once so every epoch keeps those rows."""
        whole = int(math.floor(self.positive_copies))
        frac = self.positive_copies - whole
        n_pos = len(self.positive_indices)
        extra_n = int(round(frac * n_pos))
        if extra_n == 0 or n_pos == 0:
            return np.array([], dtype=np.int64)
        # Same indices every epoch. np.where order is stable for this fold.
        picked = np.random.RandomState(0).choice(
            self.positive_indices, size=extra_n, replace=False,
        )
        return np.asarray(picked, dtype=np.int64)

    def _positive_multiset(self):
        """k copies of every positive, plus the frozen fractional rows."""
        if len(self.positive_indices) == 0 or self.positive_copies == 0:
            return np.array([], dtype=np.int64)
        whole = int(math.floor(self.positive_copies))
        parts = []
        if whole:
            parts.append(np.tile(self.positive_indices, whole))
        if len(self.extra_positive_indices):
            parts.append(self.extra_positive_indices)
        if not parts:
            return np.array([], dtype=np.int64)
        return np.concatenate(parts)

    @property
    def batch_positive_ratio(self):
        """Positive share of the epoch multiset. Full batches are filled to this."""
        total = len(self._positive_multiset()) + len(self.negative_indices)
        if total == 0:
            return 0.0
        return len(self._positive_multiset()) / total

    def _quotas(self, n_pos_copies, n_neg):
        """Seats per full batch. Keep both classes present when the batch can hold them.

        seat_share replaces the list ratio. It is min(2p, 1), where p is the
        training split's positive-bit ratio. A share that rounds to 0 or to
        the whole batch falls through to one plain pass.
        """
        if n_pos_copies == 0 or n_neg == 0 or self.batch_size == 1:
            return None
        if self.seat_share is None:
            ratio = n_pos_copies / (n_pos_copies + n_neg)
            n_pos_seats = int(round(ratio * self.batch_size))
            n_pos_seats = min(max(n_pos_seats, 1), self.batch_size - 1)
            return n_pos_seats, self.batch_size - n_pos_seats
        n_pos_seats = int(round(self.seat_share * self.batch_size))
        if n_pos_seats <= 0 or n_pos_seats >= self.batch_size:
            return None
        return n_pos_seats, self.batch_size - n_pos_seats

    def _epoch_batches(self):
        """Shuffle order, then walk each array once. No row is dropped or redrawn."""
        positives = self._positive_multiset().copy()
        negatives = self.negative_indices.copy()
        np.random.shuffle(positives)
        np.random.shuffle(negatives)
        n_pos_copies = len(positives)
        n_neg = len(negatives)
        if n_pos_copies + n_neg == 0:
            return []

        quotas = self._quotas(n_pos_copies, n_neg)
        if quotas is None:
            # One class, or a batch of 1: still emit every row in the multiset.
            if n_pos_copies and n_neg:
                rows = np.concatenate([positives, negatives])
                np.random.shuffle(rows)
            else:
                rows = positives if n_pos_copies else negatives
            return [
                rows[start:start + self.batch_size].tolist()
                for start in range(0, len(rows), self.batch_size)
            ]

        n_pos_seats, n_neg_seats = quotas
        batches = []
        pos_at = 0
        neg_at = 0
        # Stop at the first array that cannot fill another full batch.
        while pos_at + n_pos_seats <= n_pos_copies and neg_at + n_neg_seats <= n_neg:
            batch = (
                positives[pos_at:pos_at + n_pos_seats].tolist()
                + negatives[neg_at:neg_at + n_neg_seats].tolist()
            )
            pos_at += n_pos_seats
            neg_at += n_neg_seats
            np.random.shuffle(batch)
            batches.append(batch)

        # Rounding leaves a tail. Keep it, in batch-sized pieces, so the epoch set stays exact.
        rest = positives[pos_at:].tolist() + negatives[neg_at:].tolist()
        for start in range(0, len(rest), self.batch_size):
            chunk = rest[start:start + self.batch_size]
            np.random.shuffle(chunk)
            batches.append(chunk)
        return batches

    def __iter__(self):
        """Yield this epoch's batches. The next call is a new order of the same rows."""
        yield from self._epoch_batches()

    def __len__(self):
        """Batch count for this multiset. Order does not change it."""
        n_pos_copies = len(self._positive_multiset())
        n_neg = len(self.negative_indices)
        if n_pos_copies + n_neg == 0:
            return 0
        quotas = self._quotas(n_pos_copies, n_neg)
        if quotas is None:
            return math.ceil((n_pos_copies + n_neg) / self.batch_size)
        n_pos_seats, n_neg_seats = quotas
        n_full = min(n_pos_copies // n_pos_seats, n_neg // n_neg_seats)
        n_rest = (n_pos_copies - n_full * n_pos_seats) + (n_neg - n_full * n_neg_seats)
        if n_rest == 0:
            return n_full
        return n_full + math.ceil(n_rest / self.batch_size)





    
    
# Cap re-gaps on a short fill so a missing class cannot hang an epoch.
_MAX_FILL_REGAPS = 32


class GapEpochLoader:
    """Train loader: first-pass gap for P-chunks, then a new gap before each fill."""

    def __init__(
        self,
        embedding_matrix,
        realized_labels,
        unknown_mask,
        window_end,
        death_time,
        threshold_us,
        batch_size,
        positive_ratio,
        gap_sampler,
        log_dir=None,
        fold=None,
    ):
        self.emb = np.asarray(embedding_matrix, dtype=np.float32)
        self.realized = np.asarray(realized_labels, dtype=np.float64)
        self.unknown_mask = np.asarray(unknown_mask, dtype=bool)
        self.window_end = np.asarray(window_end, dtype=np.float64)
        self.death_time = np.asarray(death_time, dtype=np.float64)
        self.threshold_us = threshold_us
        self.batch_size = batch_size
        self.n = len(self.realized)
        self.num_batches = math.ceil(self.n / batch_size) if self.n else 0
        self.T = min(int(round(positive_ratio * batch_size)), batch_size)
        self.rng = gap_sampler
        self.log_dir = log_dir
        self.fold = fold
        self._epoch = 0
        self.log_diagnostics = True

    def __len__(self):
        return self.num_batches

    def _impute(self, gap_out=None):
        return apply_gap_labels(
            self.realized, self.unknown_mask, self.window_end,
            self.death_time, self.threshold_us, self.rng, gap_out=gap_out,
        )

    def first_pass_positive_rate(self):
        """MLP bias: this train set after one gap pass (unknown rows included)."""
        y = self._impute()
        return float(y.mean()) if len(y) else 0.0

    def _extra_ones(self, need, in_batch, fill_y, realized_ones):
        if need <= 0:
            return []
        imputed_ones = np.where(self.unknown_mask & (fill_y == 1))[0]
        pool = [int(i) for i in np.concatenate([realized_ones, imputed_ones]) if int(i) not in in_batch]
        if not pool:
            return []
        extra = np.random.choice(pool, size=need, replace=need > len(pool))
        return [int(i) for i in extra]

    def _fill_zeros(self, batch, fill_y):
        in_batch = {i for i, _ in batch}
        zeros = np.where(fill_y == 0)[0]
        np.random.shuffle(zeros)
        for i in zeros:
            if len(batch) >= self.batch_size:
                break
            i = int(i)
            if i not in in_batch:
                batch.append((i, 0))
                in_batch.add(i)

    def _log_batch_ones(self, batch_i, idx, y):
        """How many batch 1s came from labeled vs unlabeled (gap) rows."""
        idx = np.asarray(idx, dtype=int)
        y = np.asarray(y)
        ones = idx[y == 1]
        n_lab_1 = int((~self.unknown_mask[ones]).sum()) if ones.size else 0
        n_unlab_1 = int(self.unknown_mask[ones].sum()) if ones.size else 0
        tprint(
            f"  batch {batch_i}: size={len(idx)} ones={int((y == 1).sum())} "
            f"(lab_1={n_lab_1} unlab_1={n_unlab_1}) T={self.T}"
        )
        return n_lab_1, n_unlab_1

    def _log_epoch_gaps(self, gap_chunks):
        """Percentiles + histogram of all gaps drawn this epoch (hours)."""
        if not gap_chunks:
            tprint(f"  epoch {self._epoch} gaps: none")
            return
        hours = np.concatenate(gap_chunks) / US_PER_SECOND / 3600.0
        _wandb_log_gap(self.fold if self.fold is not None else 0, self._epoch, hours)
        qs = np.percentile(hours, [0, 25, 50, 75, 100])
        tprint(
            f"  epoch {self._epoch} gaps (hours): n={hours.size} "
            f"min={qs[0]:.2f} p25={qs[1]:.2f} med={qs[2]:.2f} "
            f"p75={qs[3]:.2f} max={qs[4]:.2f} mean={hours.mean():.2f}"
        )
        if not self.log_dir:
            return
        fold = self.fold if self.fold is not None else 0
        path = os.path.join(self.log_dir, f'gap_dist_fold{fold}_epoch{self._epoch}.png')
        plt.figure(figsize=(8, 4))
        plt.hist(hours, bins=40, range=(0, 7 * 24))
        plt.xlabel('Gap (hours)')
        plt.ylabel('Count')
        plt.title(f'Gap distribution fold {fold} epoch {self._epoch}')
        plt.tight_layout()
        plt.savefig(path, dpi=120)
        plt.close()
        tprint(f"  epoch {self._epoch} gap hist: {path}")

    def __iter__(self):
        if self.n == 0 or self.num_batches == 0:
            return
        if self.log_diagnostics:
            self._epoch += 1
        gap_chunks = []
        y0 = self._impute(gap_out=gap_chunks if self.log_diagnostics else None)
        positives = np.where(y0 == 1)[0]
        np.random.shuffle(positives)
        chunks = list(np.array_split(positives, self.num_batches))
        np.random.shuffle(chunks)
        realized_ones = np.where((~self.unknown_mask) & (self.realized == 1))[0]

        batch_i = 0
        lab_1_sum = 0
        unlab_1_sum = 0
        n_logged = 0
        for chunk in chunks:
            batch = [(int(i), 1) for i in np.asarray(chunk)]
            if len(batch) > self.T:
                np.random.shuffle(batch)
                batch = batch[:self.T]

            for attempt in range(_MAX_FILL_REGAPS + 1):
                fill_y = self._impute(gap_out=gap_chunks if self.log_diagnostics else None)
                in_batch = {i for i, _ in batch}
                n_pos = sum(y for _, y in batch)
                if n_pos < self.T:
                    extras = self._extra_ones(self.T - n_pos, in_batch, fill_y, realized_ones)
                    batch.extend((i, 1) for i in extras)
                if len(batch) < self.batch_size:
                    self._fill_zeros(batch, fill_y)
                n_pos = sum(y for _, y in batch)
                if n_pos >= self.T and len(batch) >= self.batch_size:
                    break
                if attempt == _MAX_FILL_REGAPS:
                    break

            if not batch:
                continue
            np.random.shuffle(batch)
            idx, y = zip(*batch)
            batch_i += 1
            if self.log_diagnostics:
                n_lab_1, n_unlab_1 = self._log_batch_ones(batch_i, idx, y)
                lab_1_sum += n_lab_1
                unlab_1_sum += n_unlab_1
                n_logged += 1
            yield torch.FloatTensor(self.emb[list(idx)]), torch.FloatTensor(y)

        if self.log_diagnostics:
            if n_logged:
                tprint(
                    f"  epoch {self._epoch} ones/batch mean: "
                    f"lab_1={lab_1_sum / n_logged:.1f} unlab_1={unlab_1_sum / n_logged:.1f} "
                    f"(target T={self.T})"
                )
            self._log_epoch_gaps(gap_chunks)




def _require_focal_alpha(alpha):
    """Focal alpha is a CLI value. A hidden 0.95 would not be one of the swept numbers."""
    if alpha is None:
        raise ValueError('focal loss needs alpha from --alpha')
    return float(alpha)


def _batch_loss(logits, labels, use_focal_loss, alpha, gamma, reduction='mean'):
    """Focal or BCE-with-logits. reduction='none' keeps one value per row.

    The class curves need that row value. The training loss stays the mean.
    """
    if use_focal_loss:
        return sigmoid_focal_loss(
            logits, labels, alpha=alpha, gamma=gamma, reduction=reduction
        )
    return nn.functional.binary_cross_entropy_with_logits(logits, labels, reduction=reduction)


def _chart_step(class_n, class_loss_sum, class_correct):
    """Scalars for one train-chart epoch. The rows themselves are not kept.

    The day key is 0 on purpose. These sums already mix every horizon the
    training batch contained, and the train chart draws one line across horizons.
    """
    by_class = {}
    total_n = 0
    total_loss = 0.0
    total_correct = 0
    for class_id in (0, 1):
        n = int(class_n[class_id])
        total_n += n
        total_loss += float(class_loss_sum[class_id])
        total_correct += int(class_correct[class_id])
        if n == 0:
            by_class[class_id] = {'n': 0, 'loss': None, 'accuracy': None}
        else:
            by_class[class_id] = {
                'n': n,
                'loss': float(class_loss_sum[class_id]) / n,
                'accuracy': int(class_correct[class_id]) / n,
            }
    if total_n == 0:
        pooled = {'n': 0, 'loss': None, 'accuracy': None}
    else:
        pooled = {
            'n': total_n,
            'loss': total_loss / total_n,
            'accuracy': total_correct / total_n,
        }
    # Same shape as _strip_epoch and one entry of _pooled_by_horizon.
    return {0: by_class}, {0: pooled}


def _tally_class(per_row, labels, pred, class_n, class_loss_sum, class_correct):
    """Add one training batch into the class sums. Nothing is appended."""
    per_row = per_row.detach().reshape(-1).float()
    labels = labels.detach().reshape(-1).long()
    pred = pred.detach().reshape(-1).long()
    for class_id in (0, 1):
        mask = labels == class_id
        n = int(mask.sum().item())
        class_n[class_id] += n
        if n == 0:
            continue
        class_loss_sum[class_id] += float(per_row[mask].sum().item())
        class_correct[class_id] += int((pred[mask] == class_id).sum().item())


def _run_epoch(
    model,
    loader,
    device,
    optimizer=None,
    use_focal_loss=False,
    alpha=None,
    gamma=None,
    interval_losses=None,
    chart=None,
):
    """Train if optimizer is given, else evaluate loss only.

    chart, when passed on a training call, receives this forward's class sums.
    A second pass would score the raw rows after the weights have moved, and
    would drop the copies the sampler actually trained on.
    """
    training = optimizer is not None
    model.train() if training else model.eval()

    total_loss = 0.0
    total_samples = 0

    interval_loss = 0.0
    class_n = [0, 0]
    class_loss_sum = [0.0, 0.0]
    class_correct = [0, 0]

    with torch.set_grad_enabled(training):
        for batch_idx, (embs, labels) in enumerate(loader, start=1):
            embs, labels = embs.to(device), labels.to(device)
            batch_size = labels.size(0)
            logits = model(embs)
            # One reduction. The chart reads these terms; backward reads their mean.
            if chart is not None and training:
                per_row = _batch_loss(
                    logits, labels, use_focal_loss, alpha, gamma, reduction='none',
                )
                loss = per_row.mean()
                pred = (torch.sigmoid(logits.detach()) >= 0.5).long()
                _tally_class(per_row, labels, pred, class_n, class_loss_sum, class_correct)
            else:
                loss = _batch_loss(logits, labels, use_focal_loss, alpha, gamma)

            if training:
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()

            # batch loss is mean over samples; multiply back to sum, then divide by total samples
            total_loss += loss.item() * batch_size
            total_samples += batch_size

            if training and interval_losses is not None:
                interval_loss += loss.item()

                if batch_idx % 5 == 0:
                    interval_losses.append(interval_loss / 5)
                    interval_loss = 0.0

    remaining_batches = len(loader) % 5

    if training and interval_losses is not None and remaining_batches > 0:
        interval_losses.append(interval_loss / remaining_batches)

    if chart is not None and training:
        by_class, pooled = _chart_step(class_n, class_loss_sum, class_correct)
        chart['by_class'] = by_class
        chart['pooled'] = pooled

    return total_loss / max(total_samples, 1)


def _evaluate(model, loader, device):
    """Return scalar metrics plus raw labels/probs for curve plotting."""
    model.eval()
    labels_all, probs_all = [], []

    with torch.no_grad():
        for embs, labels in loader:
            embs = embs.to(device)
            logits = model(embs)
            probs = torch.sigmoid(logits).cpu().numpy().ravel()
            labels_all.extend(labels.numpy().ravel())
            probs_all.extend(probs)

    labels_all = np.asarray(labels_all, dtype=int)
    probs_all = np.asarray(probs_all, dtype=float)
    preds = (probs_all >= 0.5).astype(int)

    has_both_classes = len(np.unique(labels_all)) > 1
    return {
        'accuracy': accuracy_score(labels_all, preds),
        'precision': precision_score(labels_all, preds, zero_division=0),
        'recall': recall_score(labels_all, preds, zero_division=0),
        'f1': f1_score(labels_all, preds, zero_division=0),
        'auc': roc_auc_score(labels_all, probs_all) if has_both_classes else float('nan'),
        'average_precision': average_precision_score(labels_all, probs_all) if has_both_classes else float('nan'),
        'prevalence': labels_all.mean(),
        'labels': labels_all,
        'probs': probs_all,
    }


def _save_loss_curve(train_losses, val_losses, val_epochs, path):
    """Per-fold train (every epoch) and val (every 5 epochs) loss PNG."""
    train_epochs = np.arange(1, len(train_losses) + 1)
    plt.figure(figsize=(8, 5))
    plt.plot(train_epochs, train_losses, label='Train (every epoch)')
    plt.plot(val_epochs, val_losses, label='Val (every 5 epochs)', marker='o', markersize=4)
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.title('Training and validation loss')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.close()


def _save_interval_loss_curve(interval_losses, path):
    """Per-fold mean loss over successive 5-batch windows."""
    intervals = np.arange(1, len(interval_losses) + 1)
    plt.figure(figsize=(8, 5))
    plt.plot(intervals, interval_losses)
    plt.xlabel('5-batch interval')
    plt.ylabel('Average loss')
    plt.title('Training loss averaged every 5 batches')
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.close()


def _save_cumulative_loss_curve(fold_curve_data, output_dir, k):
    """Per-fold curves (faint) + mean ± std (bold), on separate train and val plots."""
    
    train_by_fold = np.array([fd['train_losses'] for fd in fold_curve_data], dtype=float)
    val_by_fold = np.array([fd['val_losses'] for fd in fold_curve_data], dtype=float)
    val_epochs = np.asarray(fold_curve_data[0]['val_epochs'], dtype=int)

    n_epochs = train_by_fold.shape[1]
    for fd in fold_curve_data:
        if len(fd['train_losses']) != n_epochs:
            raise ValueError('All folds must have the same number of train loss points.')
        if list(fd['val_epochs']) != list(val_epochs):
            raise ValueError('All folds must use the same val epoch schedule.')

    train_epochs = np.arange(1, n_epochs + 1)
    mean_train = train_by_fold.mean(axis=0)
    std_train = train_by_fold.std(axis=0)
    mean_val = val_by_fold.mean(axis=0)
    std_val = val_by_fold.std(axis=0)

    n_folds = train_by_fold.shape[0]
    cmap = plt.cm.tab10 if n_folds <= 10 else plt.cm.tab20
    fold_colors = [cmap(i % cmap.N) for i in range(n_folds)]
    fold_alpha = 0.65
    mean_color = 'black'

    def _legend_kwargs():
        return {'fontsize': 8, 'ncol': 2, 'loc': 'upper right'}

    # --- Train ---
    plt.figure(figsize=(9, 5))
    for i in range(n_folds):
        plt.plot(train_epochs, train_by_fold[i], color=fold_colors[i], alpha=fold_alpha, linewidth=1.2, label=f'Fold {i + 1}')
    plt.fill_between(train_epochs, mean_train - std_train, mean_train + std_train, color=mean_color, alpha=0.15, zorder=5)
    plt.plot(train_epochs, mean_train, color=mean_color, linewidth=2.5, zorder=6, label='Mean ± std')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.title(f'Cumulative train loss ({k}-fold CV)')
    plt.legend(**_legend_kwargs())
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    train_path = os.path.join(output_dir, 'Loss curve train.png')
    plt.savefig(train_path, dpi=150)
    plt.close()

    # --- Val (every 5 epochs) ---
    plt.figure(figsize=(9, 5))
    for i in range(n_folds):
        plt.plot(val_epochs, val_by_fold[i], color=fold_colors[i], alpha=fold_alpha, linewidth=1.2, marker='o', markersize=3, label=f'Fold {i + 1}')
    plt.fill_between(val_epochs, mean_val - std_val, mean_val + std_val, color=mean_color, alpha=0.15, zorder=5)
    plt.plot(val_epochs, mean_val, color=mean_color, linewidth=2.5, marker='o', markersize=5, zorder=6, label='Mean ± std')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.title(f'Cumulative val loss ({k}-fold CV, every 5 epochs)')
    plt.legend(**_legend_kwargs())
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    val_path = os.path.join(output_dir, 'Loss curve val.png')
    plt.savefig(val_path, dpi=150)
    plt.close()

    return {
        'train_path': train_path, 
        'val_path': val_path
    }


def _save_cumulative_accuracy_curve(fold_curve_data, output_dir, k):
    """Same layout as loss: per-fold faint + mean ± std. Y is accuracy at 0.5."""
    train_by_fold = np.array([fd['train_accs'] for fd in fold_curve_data], dtype=float)
    val_by_fold = np.array([fd['val_accs'] for fd in fold_curve_data], dtype=float)
    val_epochs = np.asarray(fold_curve_data[0]['val_epochs'], dtype=int)

    n_epochs = train_by_fold.shape[1]
    for fd in fold_curve_data:
        if len(fd['train_accs']) != n_epochs:
            raise ValueError('All folds must have the same number of train accuracy points.')
        if list(fd['val_epochs']) != list(val_epochs):
            raise ValueError('All folds must use the same val epoch schedule.')

    train_epochs = np.arange(1, n_epochs + 1)
    mean_train = train_by_fold.mean(axis=0)
    std_train = train_by_fold.std(axis=0)
    mean_val = val_by_fold.mean(axis=0)
    std_val = val_by_fold.std(axis=0)

    n_folds = train_by_fold.shape[0]
    cmap = plt.cm.tab10 if n_folds <= 10 else plt.cm.tab20
    fold_colors = [cmap(i % cmap.N) for i in range(n_folds)]
    fold_alpha = 0.65
    mean_color = 'black'

    def _legend_kwargs():
        return {'fontsize': 8, 'ncol': 2, 'loc': 'upper right'}

    # --- Train ---
    plt.figure(figsize=(9, 5))
    for i in range(n_folds):
        plt.plot(train_epochs, train_by_fold[i], color=fold_colors[i], alpha=fold_alpha, linewidth=1.2, label=f'Fold {i + 1}')
    plt.fill_between(train_epochs, mean_train - std_train, mean_train + std_train, color=mean_color, alpha=0.15, zorder=5)
    plt.plot(train_epochs, mean_train, color=mean_color, linewidth=2.5, zorder=6, label='Mean ± std')
    plt.xlabel('Epoch')
    plt.ylabel('Accuracy')
    plt.title(f'Cumulative train accuracy ({k}-fold CV)')
    plt.legend(**_legend_kwargs())
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    train_path = os.path.join(output_dir, 'Accuracy curve train.png')
    plt.savefig(train_path, dpi=150)
    plt.close()

    # --- Val (every 5 epochs) ---
    plt.figure(figsize=(9, 5))
    for i in range(n_folds):
        plt.plot(val_epochs, val_by_fold[i], color=fold_colors[i], alpha=fold_alpha, linewidth=1.2, marker='o', markersize=3, label=f'Fold {i + 1}')
    plt.fill_between(val_epochs, mean_val - std_val, mean_val + std_val, color=mean_color, alpha=0.15, zorder=5)
    plt.plot(val_epochs, mean_val, color=mean_color, linewidth=2.5, marker='o', markersize=5, zorder=6, label='Mean ± std')
    plt.xlabel('Epoch')
    plt.ylabel('Accuracy')
    plt.title(f'Cumulative val accuracy ({k}-fold CV, every 5 epochs)')
    plt.legend(**_legend_kwargs())
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    val_path = os.path.join(output_dir, 'Accuracy curve val.png')
    plt.savefig(val_path, dpi=150)
    plt.close()

    return {
        'train_path': train_path,
        'val_path': val_path
    }


def _compute_pr_curve(labels, probs):
    """Return precision/recall arrays and AP for one validation fold."""
    labels = np.asarray(labels, dtype=int)
    probs = np.asarray(probs, dtype=float)
    prevalence = float(labels.mean())

    if len(np.unique(labels)) < 2:
        return {
            'precision': np.array([prevalence, prevalence]),
            'recall': np.array([0.0, 1.0]),
            'average_precision': prevalence,
            'prevalence': prevalence,
        }

    precision, recall, thresholds = precision_recall_curve(labels, probs)
    return {
        'precision': precision[:-1],
        'recall': recall[:-1],
        'average_precision': float(average_precision_score(labels, probs)),
        'prevalence': prevalence,
        'length': len(labels),
        'thresholds': thresholds
    }


def _plot_pr_curve(pr_data, path):
    """Save a per-fold PR curve PNG from precomputed curve data."""
    precision, recall = pr_data['precision'], pr_data['recall']
    ap, prevalence = pr_data['average_precision'], pr_data['prevalence']

    plt.figure(figsize=(6, 5))
    plt.plot(recall, precision, label=f'Model (AP = {ap:.3f})')
    plt.axhline(prevalence, color='gray', linestyle='--', label=f'Baseline(prevalence) ({prevalence:.3f})')
    plt.xlim(0, 1)
    plt.ylim(0, 1.05)
    plt.xlabel('Recall')
    plt.ylabel('Precision')
    plt.title('Precision–Recall curve')
    plt.legend(loc='upper right')
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.close()


def _compute_roc_curve(labels, probs):
    """Return FPR/TPR arrays and AUC for one validation fold."""
    labels = np.asarray(labels, dtype=int)
    probs = np.asarray(probs, dtype=float)

    if len(np.unique(labels)) < 2:
        return {'fpr': np.array([]), 'tpr': np.array([]), 'auc': float('nan')}

    fpr, tpr, _ = roc_curve(labels, probs)
    return {
        'fpr': fpr, 
        'tpr': tpr, 
        'auc': float(auc(fpr, tpr))
    }


def _plot_roc_curve(roc_data, path):
    """Save a per-fold ROC curve PNG from precomputed curve data."""
    fpr, tpr = roc_data['fpr'], roc_data['tpr']
    roc_auc = roc_data['auc']

    plt.figure(figsize=(6, 5))
    if len(fpr) == 0:
        plt.text(0.5, 0.5, 'ROC undefined\n(only one class in val fold)', ha='center', va='center')
        plt.xlim(0, 1)
        plt.ylim(0, 1)
        plt.savefig(path, dpi=150)
        plt.close()
        return

    plt.plot(fpr, tpr, label=f'Model (AUC = {roc_auc:.3f})')
    plt.plot([0, 1], [0, 1], linestyle='--', color='gray', label='Baseline (0.5)')
    plt.xlim(0, 1)
    plt.ylim(0, 1.05)
    plt.xlabel('False positive rate')
    plt.ylabel('True positive rate')
    plt.title('ROC curve')
    plt.legend(loc='lower right')
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.close()


# Same threshold as _evaluate() uses for accuracy, precision, recall, and F1.
DECISION_THRESHOLD = 0.5


def _predictions_from_probs(probs, threshold=DECISION_THRESHOLD):
    """Turn model probabilities into hard 0/1 predictions."""
    probs = np.asarray(probs, dtype=float)
    return (probs >= threshold).astype(int)


def _confusion_matrix_counts(y_true, y_pred):
    """2x2 counts: rows = true class, columns = predicted class (labels 0 then 1).

    Layout:
        [[TN, FP],
         [FN, TP]]
    """
    y_true = np.asarray(y_true, dtype=int)
    y_pred = np.asarray(y_pred, dtype=int)
    return confusion_matrix(y_true, y_pred, labels=[0, 1])


def _save_confusion_matrix_plot(counts, path, title):
    """Save a heatmap PNG for one confusion matrix (integer counts in each cell)."""
    counts = np.asarray(counts, dtype=int)
    class_names = ['0 (negative)', '1 (positive)']

    plt.figure(figsize=(6, 5))
    plt.imshow(counts, cmap='Blues')
    plt.colorbar(label='Count')

    # Write the count inside each cell.
    for row in range(2):
        for col in range(2):
            plt.text(col, row, str(counts[row, col]), ha='center', va='center', color='black' if counts[row, col] < counts.max() / 2 else 'white', fontsize=14)

    plt.xticks([0, 1], class_names, rotation=15, ha='right')
    plt.yticks([0, 1], class_names)
    plt.xlabel('Predicted label')
    plt.ylabel('True label')
    plt.title(title)
    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.close()


def _save_cumulative_confusion_matrix(labels, probs, output_dir, threshold):
    """Pool all-fold labels/probs, then one CM at the given probability threshold."""
    labels_cumulative = np.array([])
    probs_cumulative = np.array([])
    
    for fold_label in labels:
        labels_cumulative = np.append(labels_cumulative,fold_label)
        
    for prob in probs:    
        probs_cumulative = np.append(probs_cumulative,prob)
        
    predicted_labels = (probs_cumulative >=threshold).astype(int)
    
    fold_cm = _confusion_matrix_counts(labels_cumulative, predicted_labels)
    path = os.path.join(output_dir, "confusion_matrix.png")
    _save_confusion_matrix_plot(fold_cm, path, title=f'Cumulative confusion matrix (threshold={threshold})')
    
    return {
        "path": path,
        "counts": fold_cm
    }
    
    
def _save_cumulative_roc_added(labels, probs, output_dir, k):
    """ROC from all fold (fpr, tpr) points concatenated and sorted by FPR."""

    labels_cumulative = np.array([])
    probs_cumulative = np.array([])
    
    for fold_label in labels:
        labels_cumulative = np.append(labels_cumulative,fold_label)
        
    for prob in probs:    
        probs_cumulative = np.append(probs_cumulative,prob)
    
    result = _compute_roc_curve(labels_cumulative, probs_cumulative)
    fpr = result['fpr']
    tpr = result['tpr']
    auc = result['auc']

    plt.figure(figsize=(6, 6))
    plt.plot(fpr, tpr, label=f"ROC Curve (AUC = {auc:.3f})")
    plt.plot([0, 1], [0, 1], linestyle="--", color="k", alpha=0.5, linewidth=1)
    plt.xlabel("False Positive Rate", fontsize=12)
    plt.ylabel("True Positive Rate", fontsize=12)
    plt.title(f"ROC Curve ({k}-fold CV)", fontsize=13)
    plt.legend(fontsize=11)
    plt.xlim(0, 1)
    plt.ylim(0, 1)
    plt.tick_params(axis="both", which="major", labelsize=12)
    plt.tight_layout()

    path = os.path.join(output_dir, "ROC curve cumulative probability.png")
    plt.savefig(path, dpi=300, bbox_inches="tight")
    
    return {
        "result": result,
        "path": path
    }
    
    

def _save_cumulative_pr_added(labels, probs, output_dir, k):
    """Pooled-fold PR curve, with precision at 70%, 75%, and 80% recall.

    The returned threshold is the score cutoff nearest 80% recall. The
    cumulative confusion matrix uses that cutoff and ignores 70% and 75%.
    """
    # Recall targets marked on the plot. 80% is also the confusion-matrix cutoff.
    recall_targets = (0.70, 0.75, 0.80)
    marker_colors = ("C0", "C1", "C3")

    labels_cumulative = np.array([])
    probs_cumulative = np.array([])

    for fold_label in labels:
        labels_cumulative = np.append(labels_cumulative, fold_label)

    for prob in probs:
        probs_cumulative = np.append(probs_cumulative, prob)

    result = _compute_pr_curve(labels_cumulative, probs_cumulative)
    precision = result['precision']
    recall = result['recall']
    prevalence = result['prevalence']
    average_precision = result['average_precision']
    thresholds = result['thresholds']

    plt.figure(figsize=(6, 6))
    plt.plot(recall, precision, alpha=0.4, label=f"PR Curve (AUPRC = {average_precision :.3f})")

    # Nearest curve point to each target. Recall will be close to the target, not exact.
    precision_at_recall = {}
    prob_threshold_80 = None
    for target, color in zip(recall_targets, marker_colors):
        i = int(np.argmin(np.abs(recall - target)))
        prec = float(precision[i])
        precision_at_recall[f"{target:.2f}"] = prec
        plt.axvline(target, color=color, linestyle=':', linewidth=1.5, alpha=0.85)
        plt.plot(
            recall[i], prec, 'o', color=color, markersize=8,
            label=f'Precision @ ~{target:.0%} recall = {prec:.3f}',
        )
        if target == 0.80:
            prob_threshold_80 = thresholds[i]

    plt.xlabel("Recall", fontsize=12)
    plt.ylabel("Precision", fontsize=12)
    plt.title(f"Precision/Recall Curve ({k}-fold CV)", fontsize=13)
    plt.axhline(prevalence, color='gray', linestyle='--', label=f'Baseline(prevalence) ({prevalence:.3f})')
    plt.legend(fontsize=11)
    plt.xlim(0, 1)
    plt.ylim(0, 1)
    plt.tick_params(axis="both", which="major", labelsize=12)
    plt.tight_layout()

    path = os.path.join(output_dir, "PR curve cumulative probability.png")
    plt.savefig(path, dpi=300, bbox_inches="tight")

    return {
        "result": result,
        "threshold": prob_threshold_80,
        "precision_at_recall": precision_at_recall,
        "path": path,
    }
    
    

    
def _save_fold_probabilities(y_true_folds, y_score_folds, fold_pr_curves, fold_roc_curves, output_dir, k):
    """Persist per-fold validation outputs and precomputed curve arrays."""
    fold_probabilities = {
        'y_true_folds': [np.asarray(y, dtype=int) for y in y_true_folds],
        'y_score_folds': [np.asarray(s, dtype=float) for s in y_score_folds],
        'pr_curves': fold_pr_curves,
        'roc_curves': fold_roc_curves,
        'k': k,
    }
    path = os.path.join(output_dir, 'fold_probabilities.pkl')
    with open(path, 'wb') as f:
        pl.dump(fold_probabilities, f)
    return fold_probabilities, path


def _stack_emb(embeddings):
    """N×D float32 matrix; each row L2-normalized so labeled/unlabeled share scale."""
    mat = np.stack([np.asarray(e, dtype=np.float32).flatten() for e in embeddings])
    row_l2 = np.linalg.norm(mat, axis=1)
    return mat / np.clip(row_l2[:, None], 1e-8, None)


def _pack_unlabeled(unlabeled, dim):
    """Stack unlabeled train arrays, or None if that pool is empty."""
    if not unlabeled or not unlabeled.get('embeddings'):
        return None
    mat = _stack_emb(unlabeled['embeddings'])
    if mat.shape[1] != dim:
        raise ValueError(f"Labeled embedding dim {dim} != unlabeled dim {mat.shape[1]}")
    y = np.asarray(unlabeled['labels'], dtype=float)
    return {
        'mat': mat,
        'y': y,
        'we': np.asarray(unlabeled['window_end'], dtype=float),
        'dt': np.asarray(unlabeled['death_time'], dtype=float),
        'unknown': np.isnan(y),
    }


def _append_unlabeled(lab_mat_train, lab_y_train, un):
    """Train fold = labeled train rows + all unlabeled (gap arrays aligned)."""
    n_lab = len(lab_y_train)
    train_mat = np.concatenate([lab_mat_train, un['mat']], axis=0)
    gap_spec = (
        np.concatenate([lab_y_train.astype(float), un['y']]),
        np.concatenate([np.zeros(n_lab, dtype=bool), un['unknown']]),
        np.concatenate([np.full(n_lab, np.nan), un['we']]),
        np.concatenate([np.full(n_lab, np.nan), un['dt']]),
    )
    return train_mat, gap_spec


def k_fold_cv(
    embeddings,
    labels,
    baby_ids,
    k=5,
    epochs=50,
    batch_size=32,
    lr=0.001,
    device='cpu',
    use_focal_loss=True,
    alpha=None,
    gamma=2.0,
    output_dir=None,
    batch_positive_ratio=None,
    positive_copies=2,
    unlabeled=None,
    include_labeled=True,
    threshold_us=None,
    l2=0.0,
):
    """Grouped k-fold MLP. Split is labeled babies only; unlabeled never in val.

    Labelled epochs use `positive_copies` of each positive row and every negative
    once. `batch_positive_ratio` is only the gap-loader target.
    """
    has_unlab = unlabeled is not None and len(unlabeled.get('embeddings') or []) > 0
    if include_labeled and len(embeddings) == 0:
        tprint('No embeddings to train on!')
        return None, None, None, None, None, None
    if not include_labeled and not has_unlab:
        tprint('No embeddings to train on!')
        return None, None, None, None, None, None
    if len(embeddings) == 0:
        tprint('No labeled embeddings to evaluate on!')
        return None, None, None, None, None, None

    if output_dir:
        os.makedirs(output_dir, exist_ok=True)

    lab_y = np.asarray(labels, dtype=int)
    lab_mat = _stack_emb(embeddings)
    lab_baby = np.asarray(baby_ids)
    dim = lab_mat.shape[1]
    un = _pack_unlabeled(unlabeled, dim) if has_unlab else None
    has_unlab = un is not None
    gap_sampler = None
    if has_unlab:
        gap_sampler = get_gap_sampler()
        tprint(f'Gap sampler: {DEATH_GAP_PATH}')

    if use_focal_loss:
        alpha = _require_focal_alpha(alpha)

    loss_name = f'Focal (alpha={alpha:.3f}, gamma={gamma})' if use_focal_loss else 'BCE'
    pos_rate = lab_y.mean()
    n_babies = len(set(lab_baby.tolist()))
    if include_labeled:
        split_name = (
            'StratifiedGroupKFold (labeled baby_id; unlabeled all-in-train)'
            if has_unlab else 'StratifiedGroupKFold (by baby_id)'
        )
    else:
        split_name = 'Unlabeled train / full labeled eval'
        k = 1
    tprint(f"\n{'=' * 80}")
    tprint(f'K-fold CV | {loss_name} | {split_name}')
    tprint(f'Labeled samples: {len(lab_y)} | Pos rate: {pos_rate:.3f} ({lab_y.sum()} positives)')
    if has_unlab:
        tprint(f'Unlabeled train rows: {len(un["y"])} | unknown (NaN): {int(un["unknown"].sum())}')
    tprint(f'Babies: {n_babies} | Folds: {k}')
    tprint(f'Embedding dim: {dim}')
    if output_dir:
        tprint(f'Curves: {output_dir}')
    tprint('=' * 80)

    if include_labeled:
        splitter = StratifiedGroupKFold(n_splits=k, shuffle=True, random_state=42)
        split_iter = list(splitter.split(lab_mat, lab_y, groups=lab_baby))
    else:
        split_iter = [(None, None)]

    fold_metrics, fold_curve_data = [], []
    fold_y_true, fold_y_probs = [], []

    _wandb_open(
        output_dir or 'kfold', 'kfold', _setting_token(use_focal_loss, alpha, gamma, lr, l2),
        _wandb_config(alpha, gamma, lr, l2, use_focal_loss, None, positive_copies, train_epochs=epochs),
        n_folds=k,
    )
    try:
        # One model per fold; val metrics use the last epoch's weights.
        for fold, (train_idx, val_idx) in enumerate(split_iter):
            if include_labeled:
                train_babies = set(lab_baby[train_idx])
                val_babies = set(lab_baby[val_idx])
                overlap = train_babies & val_babies
                assert not overlap, f"Fold {fold + 1}: {len(overlap)} babies in both train and val"
                val_mat, val_y = lab_mat[val_idx], lab_y[val_idx]
                if has_unlab:
                    train_mat, gap_spec = _append_unlabeled(lab_mat[train_idx], lab_y[train_idx], un)
                    train_y = None
                else:
                    train_mat = lab_mat[train_idx]
                    train_y = lab_y[train_idx]
                    gap_spec = None
            else:
                train_mat = un['mat']
                train_y = None
                gap_spec = (un['y'], un['unknown'], un['we'], un['dt'])
                val_mat, val_y = lab_mat, lab_y

            if gap_spec is None:
                # Ratio is the positive share of this fixed multiset, not a separate target.
                batch_sampler = UniformClassBatchSampler(
                    labels=train_y,
                    batch_size=batch_size,
                    positive_copies=positive_copies,
                )
                tprint(
                    f"Fold {fold + 1}/{k}: positive copies {positive_copies:g} | "
                    f"batch positive ratio {batch_sampler.batch_positive_ratio:.4f}"
                )
                train_loader = DataLoader(
                    EmbeddingDataset(train_mat, train_y),
                    batch_sampler=batch_sampler,
                )
                train_pos_rate = train_y.mean()
            else:
                # Gap labels change every epoch, so that loader keeps its own ratio.
                if include_labeled and batch_positive_ratio is None:
                    fold_rate = float(np.mean(lab_y[train_idx]))
                    fold_ratio = _twice_capped(fold_rate)
                    tprint(
                        f"Fold {fold + 1}/{k}: train positive rate {fold_rate:.4f} | "
                        f"batch target {fold_ratio:.4f}"
                    )
                else:
                    fold_ratio = batch_positive_ratio
                    tprint(f'Fold {fold + 1}/{k}...')
                realized, unknown, we, dt = gap_spec
                train_loader = GapEpochLoader(
                    train_mat, realized, unknown, we, dt,
                    threshold_us, batch_size, fold_ratio, gap_sampler,
                    log_dir=output_dir, fold=fold + 1,
                )
                train_pos_rate = train_loader.first_pass_positive_rate()

            val_loader = DataLoader(
                EmbeddingDataset(val_mat, val_y), batch_size=batch_size
            )
            model = Classifier(dim, positive_ratio=train_pos_rate).to(device)
            # weight_decay adds λw to the gradient: L2 on every parameter.
            optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=l2)

            train_losses, val_losses, val_epochs = [], [], []
            train_accs, val_accs = [], []
            train_interval_losses = []
            interval_seen = 0

            # Val loss is sampled every 5 epochs to keep the inner loop cheap.
            for epoch in range(1, epochs + 1):
                if isinstance(train_loader, GapEpochLoader):
                    train_loader.log_diagnostics = True
                    train_loss = _run_epoch(
                        model, train_loader, device, optimizer, use_focal_loss, alpha, gamma, train_interval_losses,
                    )
                    train_loader.log_diagnostics = False
                    # Gap labels are redrawn on each pass; that loader is unchanged.
                    train_eval = _evaluate(model, train_loader, device)
                else:
                    # One sampler pass. A second pass would reshuffle and score different rows.
                    epoch_batches = list(train_loader)
                    train_loss = _run_epoch(
                        model, epoch_batches, device, optimizer, use_focal_loss, alpha, gamma, train_interval_losses,
                    )
                    train_eval = _evaluate(model, epoch_batches, device)
                train_losses.append(train_loss)
                train_accs.append(train_eval['accuracy'])
                # Fold number is in the key so later folds do not reuse this fold's epoch step.
                _wandb_log_intervals(
                    f'fold_{fold + 1}/train/interval_loss', train_interval_losses[interval_seen:],
                )
                interval_seen = len(train_interval_losses)
                _wandb_log({
                    'epoch': epoch,
                    f'fold_{fold + 1}/train/loss': train_loss,
                    f'fold_{fold + 1}/train/accuracy': train_eval['accuracy'],
                }, step=epoch)

                if epoch % 5 == 0:
                    val_loss = _run_epoch(model, val_loader, device, None, use_focal_loss, alpha, gamma)
                    val_eval = _evaluate(model, val_loader, device)
                    val_losses.append(val_loss)
                    val_accs.append(val_eval['accuracy'])
                    val_epochs.append(epoch)
                    _wandb_log({
                        'epoch': epoch,
                        f'fold_{fold + 1}/val/loss': val_loss,
                        f'fold_{fold + 1}/val/accuracy': val_eval['accuracy'],
                    }, step=epoch)

            # One full val pass after training (final epoch weights). Same labels/probs as metrics.
            val_result = _evaluate(model, val_loader, device)
            fold_y_true.append(val_result['labels'])
            fold_y_probs.append(val_result['probs'])
            metrics = {name: val_result[name] for name in ('accuracy', 'precision', 'recall', 'f1', 'auc', 'average_precision', 'prevalence')}
            fold_metrics.append(metrics)

            val_preds = _predictions_from_probs(val_result['probs'])
            fold_cm = _confusion_matrix_counts(val_result['labels'], val_preds)

            pr_curve = _compute_pr_curve(val_result['labels'], val_result['probs'])
            roc_curve_data = _compute_roc_curve(val_result['labels'], val_result['probs'])

            curve_data = {
                'train_losses': train_losses,
                'train_accs': train_accs,
                'train_interval_losses': train_interval_losses,
                'val_losses': val_losses,
                'val_accs': val_accs,
                'val_epochs': val_epochs,
                'pr_curve': pr_curve,
                'roc_curve': roc_curve_data,
            }


            if output_dir:
                prefix = os.path.join(output_dir, f'fold_{fold + 1}')
                _save_loss_curve(train_losses, val_losses, val_epochs, f'{prefix}_loss.png')
                _save_interval_loss_curve(train_interval_losses, f'{prefix}_interval_loss.png')
                _plot_pr_curve(pr_curve, f'{prefix}_pr.png')
                _plot_roc_curve(roc_curve_data, f'{prefix}_roc.png')
                _save_confusion_matrix_plot(fold_cm, f'{prefix}_confusion_matrix.png', title=f'Fold {fold + 1} validation confusion matrix (threshold={DECISION_THRESHOLD})')

            fold_curve_data.append(curve_data)
            _wandb_log_ranking(f'fold_{fold + 1}', val_result['labels'], val_result['probs'])

            tprint(
                f"F1={metrics['f1']:.3f} | Recall={metrics['recall']:.3f} | "
                f"AP={metrics['average_precision']:.3f} | AUC={metrics['auc']:.3f} "
                f"(baseline AP={metrics['prevalence']:.3f})"
            )

        avg = {key: float(np.nanmean([f[key] for f in fold_metrics])) for key in fold_metrics[0]}
        std = {key: float(np.nanstd([f[key] for f in fold_metrics])) for key in fold_metrics[0]}

        cumulative_curves = {}
        fold_probabilities = None
        fold_probabilities_path = None

        if output_dir and fold_curve_data:
            # Pooled-probability plots; CM uses the PR-derived ~80% recall threshold.
            fold_pr_curves = [fd['pr_curve'] for fd in fold_curve_data]
            fold_roc_curves = [fd['roc_curve'] for fd in fold_curve_data]
        
            fold_probabilities, fold_probabilities_path = _save_fold_probabilities(
                fold_y_true, fold_y_probs, fold_pr_curves, fold_roc_curves, output_dir, k
            )

            cumulative_curves['roc'] = _save_cumulative_roc_added(fold_probabilities['y_true_folds'],fold_probabilities['y_score_folds'], output_dir, k)
            cumulative_curves['pr'] = _save_cumulative_pr_added(fold_probabilities['y_true_folds'],fold_probabilities['y_score_folds'], output_dir, k)
            cumulative_curves['confusion_matrix'] = _save_cumulative_confusion_matrix(fold_probabilities['y_true_folds'], fold_probabilities['y_score_folds'], output_dir, cumulative_curves['pr']['threshold'])
            cumulative_curves['loss'] = _save_cumulative_loss_curve(fold_curve_data, output_dir, k)
            cumulative_curves['accuracy'] = _save_cumulative_accuracy_curve(fold_curve_data, output_dir, k)

            tprint(f'\nSaved cumulative ROC: {cumulative_curves["roc"]["path"]}')
            tprint(f'Saved cumulative PR:  {cumulative_curves["pr"]["path"]}')
            tprint(f'Saved cumulative CM:  {cumulative_curves["confusion_matrix"]["path"]}')
            tprint(f'Saved cumulative loss (train): {cumulative_curves["loss"]["train_path"]}')
            tprint(f'Saved cumulative loss (val):   {cumulative_curves["loss"]["val_path"]}')
            tprint(f'Saved cumulative acc (train):  {cumulative_curves["accuracy"]["train_path"]}')
            tprint(f'Saved cumulative acc (val):    {cumulative_curves["accuracy"]["val_path"]}')
            tprint(f'Saved fold probs:     {fold_probabilities_path}')
            _wandb_log_kfold_cumulative(
            fold_curve_data, fold_probabilities, cumulative_curves['pr']['threshold'],
        )

        tprint(f"\n{'=' * 80}")
        tprint('Average metrics')
        for key in avg:
            tprint(f'  {key:18s}: {avg[key]:.4f} ± {std[key]:.4f}')
        tprint('=' * 80)

        return avg, std, fold_metrics, fold_curve_data, cumulative_curves, fold_probabilities
    finally:
        _wandb_close()


def group_folds(baby_ids, strata, n_folds, seed=42):
    """One array of window indices per fold. A baby is entirely inside one fold.

    Fold i is the held-out piece of split i. Callers slice this list into
    train, val, and test. A later multi-fold sweep reuses the same list.
    """
    if n_folds < 2:
        raise ValueError(f'folds must be at least 2, got {n_folds}')
    baby_ids = np.asarray(baby_ids)
    strata = np.asarray(strata)
    splitter = StratifiedGroupKFold(n_splits=n_folds, shuffle=True, random_state=seed)
    folds = []
    for _, held_out in splitter.split(np.zeros((len(baby_ids), 1)), strata, groups=baby_ids):
        folds.append(np.asarray(held_out))
    return folds


def role_indices(folds, n_train_folds, n_val_folds):
    """First folds train, next folds val, whatever remains is test."""
    n_test_folds = len(folds) - n_train_folds - n_val_folds
    if n_train_folds < 1 or n_val_folds < 1 or n_test_folds < 1:
        raise ValueError(
            f'need at least one train, val, and test fold; '
            f'got train={n_train_folds} val={n_val_folds} test={n_test_folds} of {len(folds)}'
        )
    train_idx = np.concatenate(folds[:n_train_folds])
    val_idx = np.concatenate(folds[n_train_folds:n_train_folds + n_val_folds])
    test_idx = np.concatenate(folds[n_train_folds + n_val_folds:])
    return train_idx, val_idx, test_idx


def iter_hparams(alphas, gammas, lrs, l2s, use_focal_loss, hiddens=None):
    """Each yielded point is one sweep candidate. Cross-entropy has no alpha or gamma.

    hiddens is a list of architectures. Each one is a tuple of hidden widths.
    Omit it and the yield stays (alpha, gamma, lr, l2), which the transformer uses.
    """
    lrs = [float(lr) for lr in (lrs or [])]
    l2s = [float(value) for value in (l2s or [])]
    if not lrs:
        raise ValueError('pass at least one --lr')
    if not l2s:
        raise ValueError('pass at least one --l2')
    if any(value < 0 for value in l2s):
        raise ValueError('--l2 must be >= 0')
    specs = None
    if hiddens is not None:
        specs = []
        for item in hiddens:
            widths = tuple(int(width) for width in item)
            if not widths or any(width < 1 for width in widths):
                raise ValueError(f'hidden architecture {item} needs positive widths')
            specs.append(widths)
        if not specs:
            raise ValueError('pass at least one --hidden architecture')
    if not use_focal_loss:
        if specs is None:
            for lr, l2 in itertools.product(lrs, l2s):
                yield None, None, lr, l2
            return
        for lr, l2, hidden in itertools.product(lrs, l2s, specs):
            yield None, None, lr, l2, hidden
        return
    alphas = [float(alpha) for alpha in (alphas or [])]
    gammas = [float(gamma) for gamma in (gammas or [])]
    if not alphas:
        raise ValueError('focal loss needs --alpha; there is no default')
    if not gammas:
        raise ValueError('focal loss needs --gamma')
    if specs is None:
        yield from itertools.product(alphas, gammas, lrs, l2s)
        return
    for alpha, gamma, lr, l2, hidden in itertools.product(alphas, gammas, lrs, l2s, specs):
        yield alpha, gamma, lr, l2, hidden


def _one_gap_triple(alphas, gammas, lrs, l2s, use_focal_loss):
    """Gap training is not swept. One alpha, one gamma, one lr, and one l2, or stop."""
    triples = list(iter_hparams(alphas, gammas, lrs, l2s, use_focal_loss))
    if len(triples) != 1:
        raise ValueError('unlabeled training takes one alpha, one gamma, one lr, and one l2')
    return triples[0]


def _split_candidate(candidate):
    """(alpha, gamma, lr, l2), plus hidden widths when this sweep varies the MLP."""
    alpha, gamma, lr, l2 = candidate[:4]
    hidden = candidate[4] if len(candidate) > 4 else None
    return alpha, gamma, lr, l2, hidden


def _candidate_row(alpha, gamma, lr, l2, hidden, val_loss):
    row = {'alpha': alpha, 'gamma': gamma, 'lr': lr, 'l2': l2, 'val_loss': val_loss}
    if hidden is not None:
        row['hidden'] = tuple(hidden)
    return row


def select_hparams(candidates, score_fn):
    """Pick the lowest validation loss. Ties keep the earlier candidate.

    One candidate is not scored. Validation cannot change the choice, so the
    train-versus-val fit is skipped and no sweep run is opened. The caller
    still refits on train plus val. score_fn must not receive test rows.
    """
    candidates = list(candidates)
    if len(candidates) == 1:
        alpha, gamma, lr, l2, hidden = _split_candidate(candidates[0])
        hidden_text = '' if hidden is None else f' hidden={list(hidden)}'
        tprint(
            f'  one setting alpha={alpha} gamma={gamma} lr={lr} l2={l2}{hidden_text}; skip train/val'
        )
        return _candidate_row(alpha, gamma, lr, l2, hidden, None), [
            _candidate_row(alpha, gamma, lr, l2, hidden, None)
        ]
    best = None
    tried = []
    for candidate in candidates:
        alpha, gamma, lr, l2, hidden = _split_candidate(candidate)
        if hidden is None:
            val_loss = float(score_fn(alpha, gamma, lr, l2))
        else:
            val_loss = float(score_fn(alpha, gamma, lr, l2, hidden))
        row = _candidate_row(alpha, gamma, lr, l2, hidden, val_loss)
        tried.append(row)
        hidden_text = '' if hidden is None else f' hidden={list(hidden)}'
        tprint(
            f'  candidate alpha={alpha} gamma={gamma} lr={lr} l2={l2}{hidden_text} '
            f'val_loss={val_loss:.6f}'
        )
        if best is None or val_loss < best['val_loss']:
            best = row
    return best, tried


def _score_rows(model, features, labels, batch_size, device, use_focal_loss, alpha, gamma):
    """One eval pass. Each row is kept once; the training sampler is not used."""
    if len(labels) == 0:
        raise ValueError('eval set is empty')
    loader = DataLoader(EmbeddingDataset(features, labels), batch_size=batch_size)
    model.eval()
    losses, preds, ys, probs = [], [], [], []
    with torch.no_grad():
        for embs, batch_y in loader:
            embs, batch_y = embs.to(device), batch_y.to(device)
            logits = model(embs)
            per_row = _batch_loss(
                logits, batch_y, use_focal_loss, alpha, gamma, reduction='none',
            )
            losses.append(per_row.detach().cpu().numpy().ravel())
            prob = torch.sigmoid(logits).detach().cpu().numpy().ravel()
            probs.append(prob)
            preds.append((prob >= DECISION_THRESHOLD).astype(int))
            ys.append(batch_y.cpu().numpy().ravel().astype(int))
    return (
        np.concatenate(losses), np.concatenate(preds), np.concatenate(ys), np.concatenate(probs),
    )


def _class_points(losses, preds, labels):
    """Mean loss and class accuracy inside label 0 and label 1.

    These means are not the pooled loss. The pooled loss weights every row
    equally, so the two class means do not average back to it.
    """
    losses = np.asarray(losses, dtype=float).ravel()
    preds = np.asarray(preds).astype(int).ravel()
    labels = np.asarray(labels).astype(int).ravel()
    points = {}
    for class_id in (0, 1):
        mask = labels == class_id
        n = int(mask.sum())
        if n == 0:
            points[class_id] = {
                'n': 0, 'loss': None, 'accuracy': None, 'losses': np.array([], dtype=float),
            }
            continue
        points[class_id] = {
            'n': n,
            'loss': float(losses[mask].mean()),
            'accuracy': float(np.mean(preds[mask] == class_id)),
            'losses': np.asarray(losses[mask], dtype=float),
        }
    return points


def _horizon_masks(n_rows, horizon_index, threshold_days):
    """One boolean mask per horizon. A single day uses every row."""
    if horizon_index is None:
        return [(int(threshold_days), np.ones(n_rows, dtype=bool))]
    horizon_index = np.asarray(horizon_index)
    return [(int(day), horizon_index == index) for index, day in enumerate(threshold_days)]


def _group_metrics(losses, preds, labels, horizon_index, threshold_days):
    """Split rows by horizon, then by class. One horizon passes its day as an int."""
    return {
        day: _class_points(losses[mask], preds[mask], labels[mask])
        for day, mask in _horizon_masks(len(labels), horizon_index, threshold_days)
    }


def _pooled_by_horizon(losses, preds, labels, horizon_index, threshold_days):
    """One loss and one accuracy per horizon. Both classes stay in the same mean."""
    losses = np.asarray(losses, dtype=float).ravel()
    preds = np.asarray(preds).astype(int).ravel()
    labels = np.asarray(labels).astype(int).ravel()
    pooled = {}
    for day, mask in _horizon_masks(len(labels), horizon_index, threshold_days):
        n = int(mask.sum())
        if n == 0:
            pooled[day] = {'n': 0, 'loss': None, 'accuracy': None}
            continue
        pooled[day] = {
            'n': n,
            'loss': float(losses[mask].mean()),
            'accuracy': float(np.mean(preds[mask] == labels[mask])),
        }
    return pooled


def _strip_epoch(by_day):
    """Drop the per-row loss vector. Epoch curves keep the two scalars."""
    return {
        day: {
            class_id: {'n': point['n'], 'loss': point['loss'], 'accuracy': point['accuracy']}
            for class_id, point in classes.items()
        }
        for day, classes in by_day.items()
    }


def _empirical_cdf(losses):
    """Sorted losses and y = 1/n ... n/n."""
    ordered = np.sort(np.asarray(losses, dtype=float))
    return ordered, np.arange(1, len(ordered) + 1) / len(ordered)


# A chart logged on a run keeps the first 10,000 rows. Past that, the rest is dropped.
_CHART_POINTS = 10000
# Class 0 and class 1 share one CDF table, so each class gets half of that budget.
_CDF_POINTS_PER_CLASS = 5000
_PR_RECALL_MARKS = (0.70, 0.75, 0.80)


def _spaced_indices(n, cap, force=()):
    """Indices from the first point through the last, at most cap of them.

    A run chart stores rows in the order given and drops everything after 10,000.
    Spacing the points keeps both ends of the curve instead of only the first rows.
    """
    n = int(n)
    cap = int(cap)
    if n <= 0 or cap <= 0:
        return np.array([], dtype=int)
    if n <= cap:
        idx = np.arange(n)
    else:
        idx = np.unique(np.round(np.linspace(0, n - 1, num=cap)).astype(int))
    forced = [int(i) for i in force if 0 <= int(i) < n]
    if forced:
        idx = np.unique(np.concatenate([idx, np.asarray(forced, dtype=int)]))
    if len(idx) <= cap:
        return idx
    keep = {0, n - 1, *forced}
    extras = [int(i) for i in idx if int(i) not in keep]
    room = cap - len(keep)
    if room > 0 and extras:
        chosen = np.round(np.linspace(0, len(extras) - 1, num=min(room, len(extras)))).astype(int)
        keep.update(extras[int(j)] for j in chosen)
    return np.array(sorted(i for i in keep if 0 <= i < n), dtype=int)


def _setting_token(use_focal_loss, alpha, gamma, lr, l2, hidden=None):
    """File token. .6g keeps 0.0003 and 0.0006, and 0.001 and 0.005, distinct.

    The widths are in the name so two architectures with the same other
    settings do not write the same file or the same wandb run.
    """
    lr_token = f'{float(lr):.6g}'
    l2_token = f'{float(l2):.6g}'
    if not use_focal_loss:
        token = f'ce_lr{lr_token}_l2{l2_token}'
    else:
        token = f'a{float(alpha):.6g}_g{float(gamma):.6g}_lr{lr_token}_l2{l2_token}'
    if hidden:
        token += '_h' + '-'.join(str(int(width)) for width in hidden)
    return token


def _rows_weighted(points, value_key):
    """Mean of the rows behind these horizon points.

    Each horizon already stores its own mean. Weighting by that horizon's row
    count is the mean of the concatenated rows. Averaging the horizon means
    would treat a small horizon as equal to a large one.
    """
    total_n = 0
    total = 0.0
    for point in points:
        n = int(point['n'])
        if n == 0 or point[value_key] is None:
            continue
        total_n += n
        total += n * float(point[value_key])
    if total_n == 0:
        return 0, None
    return total_n, total / total_n


def _class_series(history, class_id, value_key):
    """One value per epoch for this class, using rows from every horizon."""
    values = []
    n_total = 0
    for step in history:
        n_total, value = _rows_weighted(
            (classes[class_id] for classes in step.values()), value_key,
        )
        if value is None:
            return 0, []
        values.append(value)
    return n_total, values


def _class_losses_all_horizons(cdf_by_day, class_id):
    """Last-epoch per-row losses for one class, concatenated across horizons."""
    parts = []
    for classes in cdf_by_day.values():
        losses = np.asarray(classes[class_id]['losses'], dtype=float).ravel()
        if len(losses):
            parts.append(losses)
    if not parts:
        return np.array([], dtype=float)
    return np.concatenate(parts)


def _two_class_lines(history, value_key):
    """Epoch axis plus one line per class that has rows. Both classes share that axis."""
    if not history:
        return [], [], []
    epochs = list(range(1, len(history) + 1))
    ys, keys = [], []
    for class_id in (0, 1):
        n_total, values = _class_series(history, class_id, value_key)
        if n_total == 0:
            continue
        ys.append([float(value) for value in values])
        keys.append(f'class {class_id}')
    return epochs, ys, keys


def _cdf_lines(cdf_by_day):
    """One CDF line per class. x is the fraction, y is the loss, horizons are concatenated."""
    if not cdf_by_day:
        return [], [], []
    xs, ys, keys = [], [], []
    for class_id in (0, 1):
        raw = _class_losses_all_horizons(cdf_by_day, class_id)
        if len(raw) == 0:
            continue
        ordered, cdf_y = _empirical_cdf(raw)
        # Each class is thinned on its own, so class 0 cannot fill the table and drop class 1.
        picked = _spaced_indices(len(ordered), _CDF_POINTS_PER_CLASS)
        xs.append([float(cdf_y[i]) for i in picked])
        ys.append([float(ordered[i]) for i in picked])
        keys.append(f'class {class_id}')
    return xs, ys, keys


def _precision_at_recall(curve, target):
    """Precision at the score whose recall is nearest the target.

    This is the confusion-matrix rule. The target is a recall, and the value
    read off the curve is the precision at that score.
    """
    thresholds = curve.get('thresholds')
    if thresholds is None or len(thresholds) == 0:
        return None
    recall = np.asarray(curve['recall'], dtype=float)
    precision = np.asarray(curve['precision'], dtype=float)
    thresholds = np.asarray(thresholds, dtype=float)
    index = int(np.argmin(np.abs(recall - target)))
    if index >= len(thresholds):
        return None
    return {
        'precision': float(precision[index]),
        'recall': float(recall[index]),
        'threshold': float(thresholds[index]),
    }


def _recall_cutoff(labels, probs, target=0.80):
    """Score cutoff nearest the target recall. Label 1 is the positive class.

    This is the old cumulative confusion-matrix rule, not the 0.5 accuracy cutoff.
    """
    hit = _precision_at_recall(_compute_pr_curve(labels, probs), target)
    if hit is None:
        return None
    return hit['threshold']


def _pooled_series(steps, value_key):
    """One value per epoch. Every class and every horizon stays in the same mean."""
    values = []
    n_total = 0
    for step in steps:
        n_total, value = _rows_weighted(step.values(), value_key)
        if value is None:
            return 0, []
        values.append(value)
    return n_total, values


def _line_chart(xs, ys, keys, title, xname):
    """One hoverable chart. A shared x is one list; a CDF passes one x list per line."""
    if not ys:
        return None
    return _wandb.plot.line_series(xs, ys, keys=keys, title=title, xname=xname)


def _curve_points(x, y, cap, force=()):
    """Points spaced along a curve that is already in chart order."""
    x = np.asarray(x, dtype=float).ravel()
    y = np.asarray(y, dtype=float).ravel()
    picked = _spaced_indices(len(x), cap, force)
    return x[picked], y[picked]


def _threshold_curve(x, y, x_column, y_column, x_title, y_title, title, marks=None):
    """Label-1 curve. Marks are extra points, such as precision at a fixed recall."""
    if len(x) == 0:
        return None
    rows = [[float(xv), float(yv), 'label 1'] for xv, yv in zip(x, y)]
    for mark in marks or []:
        rows.append([float(mark['x']), float(mark['y']), mark['name']])
    table = _wandb.Table(
        data=rows,
        columns=[x_column, y_column, 'class'],
    )
    return _wandb.plot.plot_table(
        vega_spec_name='wandb/area-under-curve/v0',
        data_table=table,
        fields={'x': x_column, 'y': y_column, 'class': 'class'},
        string_fields={'title': title, 'x-axis-title': x_title, 'y-axis-title': y_title},
        split_table=False,
    )


def _put_chart(charts, key, build):
    """One chart failure is printed and skipped. The rest of the run still logs."""
    try:
        chart = build()
    except Exception:
        tprint(f'wandb skip {key}:\n' + traceback.format_exc())
        return
    if chart is not None:
        charts[key] = chart


def _add_class_charts(charts, key_name, title_name, history, cdf_by_day):
    """Loss and accuracy are one chart each, with class 0 and class 1 on it."""
    for value_key, noun in (('loss', 'loss'), ('accuracy', 'accuracy')):
        epochs, ys, keys = _two_class_lines(history, value_key)
        _put_chart(
            charts, f'{key_name}/{noun}',
            lambda epochs=epochs, ys=ys, keys=keys, noun=noun: _line_chart(
                epochs, ys, keys, f'{title_name} {noun}, all horizons', 'epoch',
            ),
        )
    if cdf_by_day is None:
        return
    xs, ys, keys = _cdf_lines(cdf_by_day)
    _put_chart(
        charts, f'{key_name}/loss_cdf',
        lambda xs=xs, ys=ys, keys=keys: _line_chart(
            xs, ys, keys, f'{title_name} loss CDF, all horizons', 'CDF',
        ),
    )


def _add_pooled_charts(charts, kind, pooled_train, pooled_eval):
    """One line. Every class and every horizon is already inside the mean."""
    epochs = list(range(1, len(pooled_train) + 1)) if pooled_train else []
    series = (
        ('cumulative_train_loss', 'cumulative train loss', _pooled_series(pooled_train, 'loss')),
        ('cumulative_loss', f'cumulative {kind} loss', _pooled_series(pooled_eval, 'loss')),
        ('cumulative_train_accuracy', 'cumulative train accuracy', _pooled_series(pooled_train, 'accuracy')),
        ('cumulative_accuracy', f'cumulative {kind} accuracy', _pooled_series(pooled_eval, 'accuracy')),
    )
    for key, title, (n_rows, values) in series:
        if n_rows == 0:
            continue
        values = [float(value) for value in values]
        _put_chart(
            charts, f'{kind}/{key}',
            lambda epochs=epochs, values=values, title=title: _line_chart(
                epochs, [values], ['all rows'], f'{title}, all horizons', 'epoch',
            ),
        )


def _add_ranking_charts(charts, kind, last_eval):
    """Label 1 only, one horizon at a time. The matrix uses the 80% recall cutoff."""
    if not last_eval:
        return
    labels = np.asarray(last_eval['labels']).astype(int).ravel()
    probs = np.asarray(last_eval['probs'], dtype=float).ravel()
    for day, mask in _horizon_masks(len(labels), last_eval['horizon'], last_eval['threshold_days']):
        day_labels = labels[mask]
        day_probs = probs[mask]
        if len(day_labels) == 0 or len(np.unique(day_labels)) < 2:
            tprint(f'skip {kind} {int(day)}d ROC/PR/CM: one class')
            continue
        roc = _compute_roc_curve(day_labels, day_probs)
        pr = _compute_pr_curve(day_labels, day_probs)
        roc_x, roc_y = _curve_points(roc['fpr'], roc['tpr'], _CHART_POINTS)
        # Measured on the full curve, then kept inside the logged points.
        marks = []
        for target in _PR_RECALL_MARKS:
            hit = _precision_at_recall(pr, target)
            if hit is not None:
                marks.append({
                    'x': hit['recall'],
                    'y': hit['precision'],
                    'name': f'recall {target:.2f}',
                    'precision': hit['precision'],
                    'target': target,
                })
        recall = np.asarray(pr['recall'], dtype=float)
        precision = np.asarray(pr['precision'], dtype=float)
        order = np.argsort(recall, kind='mergesort')
        recall, precision = recall[order], precision[order]
        force = [int(np.argmin(np.abs(recall - mark['x']))) for mark in marks]
        pr_x, pr_y = _curve_points(recall, precision, _CHART_POINTS - len(marks), force)
        mark_text = ', '.join(
            f"P@R{int(round(mark['target'] * 100))}={mark['precision']:.3f}" for mark in marks
        )
        # Added after force. A shared name draws the horizontal baseline; force would
        # snap these endpoints onto the model curve.
        prevalence = float(pr['prevalence'])
        marks = marks + [
            {'x': 0.0, 'y': prevalence, 'name': f'prevalence {prevalence:.3f}'},
            {'x': 1.0, 'y': prevalence, 'name': f'prevalence {prevalence:.3f}'},
        ]
        pr_title = (
            f'{kind} {int(day)}d precision-recall, label 1, '
            f'AP={pr["average_precision"]:.3f}, prevalence={prevalence:.3f}'
        )
        if mark_text:
            pr_title = f'{pr_title}, {mark_text}'
        _put_chart(
            charts, f'{kind}/{int(day)}d/roc',
            lambda roc_x=roc_x, roc_y=roc_y, roc=roc, day=day: _threshold_curve(
                roc_x, roc_y, 'fpr', 'tpr',
                'False positive rate', 'True positive rate',
                f'{kind} {int(day)}d ROC, label 1, AUC={roc["auc"]:.3f}',
            ),
        )
        _put_chart(
            charts, f'{kind}/{int(day)}d/pr',
            lambda pr_x=pr_x, pr_y=pr_y, marks=marks, pr_title=pr_title: _threshold_curve(
                pr_x, pr_y, 'recall', 'precision',
                'Recall', 'Precision',
                pr_title,
                marks,
            ),
        )
        cutoff = _recall_cutoff(day_labels, day_probs)
        if cutoff is None:
            tprint(f'skip {kind} {int(day)}d confusion matrix: no recall cutoff')
            continue
        preds = [int(value) for value in _predictions_from_probs(day_probs, cutoff)]
        truth = [int(value) for value in day_labels]
        _put_chart(
            charts, f'{kind}/{int(day)}d/confusion_matrix',
            lambda preds=preds, truth=truth, day=day, cutoff=cutoff: _wandb.plot.confusion_matrix(
                preds=preds, y_true=truth, class_names=['0', '1'],
                title=f'{kind} {int(day)}d confusion matrix (recall 0.80 cutoff={cutoff:.4f})',
            ),
        )


def _emit_holdout_figures(
    kind, eval_history, train_history, pooled_train, pooled_eval, cdf_by_day, last_eval,
):
    """Log the sweep or refit charts once. No PNG is written for these charts."""
    if not _wandb_open_flag:
        return
    charts = {}
    _add_class_charts(charts, f'{kind}_train', 'train', train_history, None)
    _add_class_charts(charts, kind, kind, eval_history, cdf_by_day)
    _add_pooled_charts(charts, kind, pooled_train, pooled_eval)
    _add_ranking_charts(charts, kind, last_eval)
    if not charts:
        return
    # val/* and test/* are bound to epoch. This log has no epoch, so those keys would be dropped.
    _wandb.log({f'figures/{key}': chart for key, chart in charts.items()})


def _history_record(alpha, gamma, lr, history, cdf_by_day=None):
    """Scalars for every epoch. The raw loss vector is kept only for the test CDF."""
    by_threshold = {}
    for day in history[0]:
        by_threshold[day] = {}
        for class_id in (0, 1):
            n = history[0][day][class_id]['n']
            entry = {
                'n': n,
                'loss': [step[day][class_id]['loss'] for step in history] if n else [],
                'accuracy': [step[day][class_id]['accuracy'] for step in history] if n else [],
            }
            if cdf_by_day is not None:
                entry['cdf_loss'] = np.asarray(cdf_by_day[day][class_id]['losses'], dtype=float)
            by_threshold[day][class_id] = entry
    return {
        'alpha': alpha,
        'gamma': gamma,
        'lr': lr,
        'epochs': list(range(1, len(history) + 1)),
        'by_threshold': by_threshold,
    }


# Set only when a run is open. Import happens inside _wandb_enabled so a missing
# package does not break training that has no WANDB_API_KEY.
_wandb = None
_wandb_open_flag = False
_wandb_interval = 0
_wandb_failure_printed = False
# One id for this process. Every candidate and the refit share it, so they sit
# in one folder. The next submit is a new process and gets a new folder.
# WANDB_RUN_GROUP overrides the timestamp when a submit file wants a fixed name.
_WANDB_LAUNCH = os.environ.get('WANDB_RUN_GROUP') or time.strftime('%Y%m%d-%H%M%S')


def _wandb_report_failure(message):
    """One line per job. A sweep would otherwise repeat this for every candidate."""
    global _wandb_failure_printed
    if _wandb_failure_printed:
        return
    _wandb_failure_printed = True
    tprint(message)


def _wandb_enabled():
    """On only when the key is set and the package imports. Otherwise the job is unchanged."""
    if not os.environ.get('WANDB_API_KEY'):
        _wandb_report_failure('wandb off: WANDB_API_KEY is not set')
        return False
    global _wandb
    if _wandb is not None:
        return True
    try:
        import wandb
    except ImportError as exc:
        _wandb_report_failure(f'wandb failed: {exc}')
        return False
    _wandb = wandb
    return True


def _wandb_group_name(group):
    """Folder name: the curve directory, plus this process's launch id."""
    folder = os.path.basename(os.path.normpath(group or 'holdout')) or 'holdout'
    return f'{folder}-{_WANDB_LAUNCH}'


def _wandb_open(group, job_type, name, config, n_folds=None):
    """One run per config. Every run in this process uses the same group."""
    global _wandb_open_flag, _wandb_interval
    if not _wandb_enabled():
        return
    _wandb_interval = 0
    project = os.environ.get('WANDB_PROJECT', 'nicu-mortality')
    run_group = _wandb_group_name(group)
    try:
        _wandb.init(
            project=project,
            group=run_group,
            job_type=job_type,
            name=name,
            config=config,
            reinit=True,
        )
    except Exception:
        tprint('wandb failed:\n' + traceback.format_exc())
        raise
    _wandb_open_flag = True
    tprint(f'wandb on: project={project} group={run_group} name={name}')
    _wandb.define_metric('epoch')
    _wandb.define_metric('interval')
    for key in (
        'train/loss', 'train/accuracy', 'val/loss', 'val/accuracy', 'test/loss', 'test/accuracy',
    ):
        _wandb.define_metric(key, step_metric='epoch')
    _wandb.define_metric('train/interval_loss', step_metric='interval')
    _wandb.define_metric('val/*', step_metric='epoch')
    _wandb.define_metric('test/*', step_metric='epoch')
    _wandb.define_metric('cumulative/*', step_metric='epoch')
    # The interval key is named on its own. A fold glob would also bind it to epoch.
    for fold_n in range(1, int(n_folds or 0) + 1):
        fold_key = f'fold_{fold_n}'
        for name in ('train/loss', 'train/accuracy', 'val/loss', 'val/accuracy', 'gap_hours'):
            _wandb.define_metric(f'{fold_key}/{name}', step_metric='epoch')
        _wandb.define_metric(f'{fold_key}/train/interval_loss', step_metric='interval')


def _wandb_log(payload, step):
    if not _wandb_open_flag:
        return
    _wandb.log(payload, step=step)


def _wandb_close():
    global _wandb_open_flag
    if not _wandb_open_flag:
        return
    _wandb_open_flag = False
    _wandb.finish()


def _wandb_log_intervals(key, values):
    """5-batch means use their own step. They are not one point per epoch."""
    global _wandb_interval
    for value in values:
        _wandb_interval += 1
        _wandb_log({key: float(value), 'interval': _wandb_interval}, step=_wandb_interval)


def _wandb_log_classes(prefix, by_day, epoch, pooled_loss, pooled_accuracy):
    """Class means are logged in the loop. The PNG is written only after the run."""
    payload = {
        'epoch': epoch,
        f'{prefix}/loss': pooled_loss,
        f'{prefix}/accuracy': pooled_accuracy,
    }
    for day, classes in by_day.items():
        for class_id, point in classes.items():
            if point['n'] == 0:
                continue
            payload[f'{prefix}/{int(day)}d/class_{class_id}/loss'] = point['loss']
            payload[f'{prefix}/{int(day)}d/class_{class_id}/accuracy'] = point['accuracy']
    _wandb_log(payload, step=epoch)


def _binary_proba(probs):
    p = np.asarray(probs, dtype=float).ravel()
    return np.column_stack([1.0 - p, p])


def _wandb_log_ranking(key, labels, probs, threshold=DECISION_THRESHOLD):
    """ROC and PR need both classes. A one-class slice still tries the confusion matrix."""
    if not _wandb_open_flag:
        return
    labels = np.asarray(labels).astype(int).ravel()
    probs = np.asarray(probs, dtype=float).ravel()
    if len(labels) == 0:
        return
    if len(np.unique(labels)) < 2:
        tprint(f'wandb skip {key} ROC/PR: one class')
    else:
        try:
            proba = _binary_proba(probs)
            _wandb.log({
                f'{key}/roc': _wandb.plot.roc_curve(labels, proba, labels=['0', '1']),
                f'{key}/pr': _wandb.plot.pr_curve(labels, proba, labels=['0', '1']),
            })
        except Exception:
            tprint(f'wandb skip {key} ROC/PR:\n' + traceback.format_exc())
    try:
        preds = _predictions_from_probs(probs, threshold)
        _wandb.log({
            f'{key}/confusion_matrix': _wandb.plot.confusion_matrix(
                preds=preds, y_true=labels, class_names=['0', '1'],
            ),
        })
    except Exception:
        tprint(f'wandb skip {key} confusion matrix:\n' + traceback.format_exc())


def _wandb_log_split_ranking(prefix, last_eval):
    if not _wandb_open_flag or not last_eval:
        return
    labels = last_eval['labels']
    probs = last_eval['probs']
    horizon = last_eval['horizon']
    if horizon is None:
        _wandb_log_ranking(f'{prefix}/{int(last_eval["threshold_days"])}d', labels, probs)
        return
    days = [int(day) for day in last_eval['threshold_days']]
    horizon = np.asarray(horizon)
    for index, day in enumerate(days):
        mask = horizon == index
        _wandb_log_ranking(f'{prefix}/{day}d', labels[mask], probs[mask])


def _wandb_log_gap(fold, epoch, hours):
    """Unlabeled path only. The labelled holdout never draws death gaps."""
    if not _wandb_open_flag:
        return
    _wandb_log({
        'epoch': int(epoch),
        f'fold_{int(fold)}/gap_hours': _wandb.Histogram(np.asarray(hours, dtype=float)),
    }, step=int(epoch))


def _wandb_log_kfold_cumulative(fold_curve_data, fold_probabilities, cm_threshold):
    """Mean and std are the bold lines on the cumulative PNGs. One series, not one line per fold."""
    if not _wandb_open_flag or not fold_curve_data:
        return
    train_loss = np.array([fd['train_losses'] for fd in fold_curve_data], dtype=float)
    train_acc = np.array([fd['train_accs'] for fd in fold_curve_data], dtype=float)
    for epoch, loss_m, loss_s, acc_m, acc_s in zip(
        range(1, train_loss.shape[1] + 1),
        train_loss.mean(0), train_loss.std(0), train_acc.mean(0), train_acc.std(0),
    ):
        _wandb_log({
            'epoch': epoch,
            'cumulative/train/loss': float(loss_m),
            'cumulative/train/loss_std': float(loss_s),
            'cumulative/train/accuracy': float(acc_m),
            'cumulative/train/accuracy_std': float(acc_s),
        }, step=epoch)
    val_epochs = np.asarray(fold_curve_data[0]['val_epochs'], dtype=int)
    val_loss = np.array([fd['val_losses'] for fd in fold_curve_data], dtype=float)
    val_acc = np.array([fd['val_accs'] for fd in fold_curve_data], dtype=float)
    for epoch, loss_m, loss_s, acc_m, acc_s in zip(
        val_epochs, val_loss.mean(0), val_loss.std(0), val_acc.mean(0), val_acc.std(0),
    ):
        _wandb_log({
            'epoch': int(epoch),
            'cumulative/val/loss': float(loss_m),
            'cumulative/val/loss_std': float(loss_s),
            'cumulative/val/accuracy': float(acc_m),
            'cumulative/val/accuracy_std': float(acc_s),
        }, step=int(epoch))
    if not fold_probabilities:
        return
    labels = np.concatenate([np.asarray(y).ravel() for y in fold_probabilities['y_true_folds']])
    probs = np.concatenate([np.asarray(p).ravel() for p in fold_probabilities['y_score_folds']])
    # Same cutoff as the cumulative confusion-matrix PNG: nearest 80% recall, not 0.5.
    _wandb_log_ranking('cumulative', labels, probs, threshold=cm_threshold)


def _wandb_log_cdfs(cdf_by_day):
    """The CDF is one chart at the last refit epoch, not a histogram."""
    if not _wandb_open_flag or not cdf_by_day:
        return
    for day, classes in cdf_by_day.items():
        for class_id, point in classes.items():
            if point['n'] == 0:
                continue
            ordered, cdf_y = _empirical_cdf(point['losses'])
            table = _wandb.Table(
                data=[[float(x), float(y)] for x, y in zip(ordered, cdf_y)],
                columns=['loss', 'cdf'],
            )
            _wandb.log({
                f'test/{int(day)}d/class_{class_id}/loss_cdf': _wandb.plot.line(
                    table, 'loss', 'cdf', title=f'{int(day)}d class {class_id} loss CDF',
                ),
            })


def _wandb_config(
    alpha, gamma, lr, l2, use_focal_loss, threshold_days, positive_copies,
    hp_epochs=None, train_epochs=None, n_folds=None, n_train_folds=None, n_val_folds=None,
    hidden=None,
):
    config = {
        'alpha': alpha,
        'gamma': gamma,
        'lr': lr,
        'l2': l2,
        'use_focal_loss': use_focal_loss,
        'threshold_days': threshold_days,
        'positive_copies': positive_copies,
    }
    if hidden is not None:
        config['hidden'] = [int(width) for width in hidden]
    for key, value in (
        ('hp_epochs', hp_epochs), ('train_epochs', train_epochs),
        ('n_folds', n_folds), ('n_train_folds', n_train_folds), ('n_val_folds', n_val_folds),
    ):
        if value is not None:
            config[key] = value
    return config


def _fit_mlp(
    train_x, train_y, epochs, batch_size, lr, device,
    use_focal_loss, alpha, gamma, positive_copies, val_x=None, val_y=None,
    eval_horizon=None, threshold_days=None, keep_cdf=False, log_prefix='val',
    weight_decay=0.0, hidden_sizes=None,
):
    """Train on train_x. The returned loss is the pooled eval mean at the last epoch.

    That mean is the sweep score. Train curves come from the training batches.
    Eval curves come from one pass over val_x or the test matrix.
    """
    if use_focal_loss:
        alpha = _require_focal_alpha(alpha)
    if val_x is not None and threshold_days is None:
        raise ValueError('threshold_days is required to score an eval set')
    ordered = np.asarray(train_y).ndim == 2
    if not hidden_sizes:
        raise ValueError('hidden_sizes is required')
    if ordered:
        # p is this split's bits only. Full batches reserve min(2p, 1) label-1 seats.
        bit_p = float(np.mean(train_y))
        seat_share = min(2.0 * bit_p, 1.0)
        tprint(
            f'Bit ratio {bit_p:.4f} | full-batch label-1 share {seat_share:.4f} | each window once'
        )
        sampler = UniformClassBatchSampler(train_y, batch_size, seat_share=seat_share)
        model = Classifier(
            train_x.shape[1], hidden_sizes=hidden_sizes, positive_ratio=bit_p, n_outputs=3,
        ).to(device)
        if val_y is not None:
            eval_horizon = np.tile(np.arange(val_y.shape[1], dtype=np.int64), len(val_y))
    else:
        sampler = UniformClassBatchSampler(train_y, batch_size, positive_copies=positive_copies)
        model = Classifier(
            train_x.shape[1], hidden_sizes=hidden_sizes, positive_ratio=float(np.mean(train_y)),
        ).to(device)
    train_loader = DataLoader(EmbeddingDataset(train_x, train_y), batch_sampler=sampler)
    # weight_decay adds λw to the gradient: L2 on every parameter, including bias.
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    history, train_history = [], []
    pooled_train, pooled_eval = [], []
    cdf_by_day = None
    pooled = None
    last_eval = None
    for epoch_i in range(epochs):
        # None when there is no eval chart. The training call still takes its step.
        chart = {} if val_x is not None else None
        _run_epoch(
            model, train_loader, device, optimizer, use_focal_loss, alpha, gamma, chart=chart,
        )
        if val_x is None:
            continue
        losses, preds, ys, probs = _score_rows(
            model, val_x, val_y, batch_size, device, use_focal_loss, alpha, gamma,
        )
        by_day = _group_metrics(losses, preds, ys, eval_horizon, threshold_days)
        pooled = float(np.mean(losses))
        history.append(_strip_epoch(by_day))
        train_history.append(chart['by_class'])
        pooled_train.append(chart['pooled'])
        pooled_eval.append(_pooled_by_horizon(losses, preds, ys, eval_horizon, threshold_days))
        if epoch_i == epochs - 1:
            cdf_by_day = by_day
            last_eval = {
                'labels': ys, 'probs': probs, 'horizon': eval_horizon, 'threshold_days': threshold_days,
            }
    return model, pooled, history, cdf_by_day, last_eval, train_history, pooled_train, pooled_eval


def _metric_scalars(result):
    names = ('accuracy', 'precision', 'recall', 'f1', 'auc', 'average_precision', 'prevalence')
    return {name: float(result[name]) for name in names}


def _metrics_from_scores(labels, probs):
    """Same scalars as _evaluate, from one horizon's bits."""
    labels = np.asarray(labels, dtype=int)
    probs = np.asarray(probs, dtype=float)
    preds = (probs >= DECISION_THRESHOLD).astype(int)
    has_both = len(np.unique(labels)) > 1
    return {
        'accuracy': float(accuracy_score(labels, preds)),
        'precision': float(precision_score(labels, preds, zero_division=0)),
        'recall': float(recall_score(labels, preds, zero_division=0)),
        'f1': float(f1_score(labels, preds, zero_division=0)),
        'auc': float(roc_auc_score(labels, probs) if has_both else float('nan')),
        'average_precision': float(average_precision_score(labels, probs) if has_both else float('nan')),
        'prevalence': float(labels.mean()) if len(labels) else float('nan'),
    }


def _holdout_roles(baby_ids, strata, n_folds, n_train_folds, n_val_folds):
    folds = group_folds(baby_ids, strata, n_folds)
    train_idx, val_idx, test_idx = role_indices(folds, n_train_folds, n_val_folds)
    tprint(
        f'Holdout babies: folds={n_folds} train_folds={n_train_folds} '
        f'val_folds={n_val_folds} test_folds={n_folds - n_train_folds - n_val_folds} | '
        f'rows train={len(train_idx)} val={len(val_idx)} test={len(test_idx)}'
    )
    return train_idx, val_idx, test_idx


def holdout_labelled(
    mat, labels, baby_ids, alphas, gammas, lrs, l2s,
    n_folds, n_train_folds, n_val_folds, hp_epochs, train_epochs,
    batch_size, device, use_focal_loss, positive_copies,
    output_dir=None, threshold_days=None, hiddens=None,
):
    """Sweep on train/val, refit on train+val, score test once."""
    if not hiddens:
        raise ValueError('labelled sweep needs --hidden, for example --hidden 1024,1024,512')
    y = np.asarray(labels, dtype=int)
    train_idx, val_idx, test_idx = _holdout_roles(baby_ids, y, n_folds, n_train_folds, n_val_folds)
    val_curves = []

    def score(alpha, gamma, lr, l2, hidden):
        token = _setting_token(use_focal_loss, alpha, gamma, lr, l2, hidden)
        _wandb_open(
            output_dir, 'sweep', token,
            _wandb_config(
                alpha, gamma, lr, l2, use_focal_loss, threshold_days, positive_copies,
                hp_epochs, train_epochs, n_folds, n_train_folds, n_val_folds, hidden,
            ),
        )
        try:
            _, val_loss, history, cdf_by_day, last_eval, train_history, pooled_train, pooled_eval = _fit_mlp(
                mat[train_idx], y[train_idx], hp_epochs, batch_size, lr, device,
                use_focal_loss, alpha, gamma, positive_copies, mat[val_idx], y[val_idx],
                threshold_days=threshold_days, log_prefix='val', weight_decay=l2,
                hidden_sizes=hidden,
            )
            val_curves.append(_history_record(alpha, gamma, lr, history))
            _emit_holdout_figures(
                'val', history, train_history, pooled_train, pooled_eval, cdf_by_day, last_eval,
            )
            return val_loss
        finally:
            _wandb_close()

    winner, tried = select_hparams(
        iter_hparams(alphas, gammas, lrs, l2s, use_focal_loss, hiddens), score,
    )
    tprint(
        f"Winner alpha={winner['alpha']} gamma={winner['gamma']} lr={winner['lr']} "
        f"l2={winner['l2']} hidden={list(winner['hidden'])} val_loss={winner['val_loss']}"
    )
    fit_idx = np.concatenate([train_idx, val_idx])
    # Test curves start here, after the winner is fixed. They do not choose it.
    refit_token = 'refit_' + _setting_token(
        use_focal_loss, winner['alpha'], winner['gamma'], winner['lr'], winner['l2'], winner['hidden'],
    )
    _wandb_open(
        output_dir, 'refit', refit_token,
        _wandb_config(
            winner['alpha'], winner['gamma'], winner['lr'], winner['l2'], use_focal_loss, threshold_days,
            positive_copies, hp_epochs, train_epochs, n_folds, n_train_folds, n_val_folds,
            winner['hidden'],
        ),
    )
    try:
        model, _, test_history, cdf_by_day, last_eval, train_history, pooled_train, pooled_eval = _fit_mlp(
            mat[fit_idx], y[fit_idx], train_epochs, batch_size, winner['lr'], device,
            use_focal_loss, winner['alpha'], winner['gamma'], positive_copies,
            mat[test_idx], y[test_idx], threshold_days=threshold_days, keep_cdf=True, log_prefix='test',
            weight_decay=winner['l2'], hidden_sizes=winner['hidden'],
        )
        _emit_holdout_figures(
            'test', test_history, train_history, pooled_train, pooled_eval, cdf_by_day, last_eval,
        )
    finally:
        _wandb_close()
    test_eval = _evaluate(
        model, DataLoader(EmbeddingDataset(mat[test_idx], y[test_idx]), batch_size=batch_size), device,
    )
    test_metrics = _metric_scalars(test_eval)
    for name, value in test_metrics.items():
        tprint(f'  test {name:18s}: {value:.4f}')
    return {
        'selection': tried,
        'winner': winner,
        'test_metrics': test_metrics,
        'class_curves': {
            'val': val_curves,
            'test': _history_record(winner['alpha'], winner['gamma'], winner['lr'], test_history, cdf_by_day),
        },
        'hp_epochs': hp_epochs,
        'train_epochs': train_epochs,
        'n_folds': n_folds,
        'n_train_folds': n_train_folds,
        'n_val_folds': n_val_folds,
    }


def holdout_multi(
    emb, labels_by_threshold, baby_ids, alphas, gammas, lrs, l2s,
    n_folds, n_train_folds, n_val_folds, hp_epochs, train_epochs,
    batch_size, device, use_focal_loss, positive_copies, output_dir=None,
    hiddens=None,
):
    """Same holdout as one horizon. The val loss pools every horizon's rows."""
    if not hiddens:
        raise ValueError('labelled sweep needs --hidden, for example --hidden 1024,1024,512')
    thresholds = sorted(labels_by_threshold)
    Y = np.stack([np.asarray(labels_by_threshold[t], dtype=int) for t in thresholds], axis=1)
    if np.any(np.diff(Y, axis=1) < 0):
        raise ValueError('Labels must be nested: positive at one threshold implies positive at every longer one.')
    # Stratify on how many horizons are positive, same rule as the old multi split.
    train_idx, val_idx, test_idx = _holdout_roles(
        baby_ids, Y.sum(axis=1), n_folds, n_train_folds, n_val_folds,
    )

    def matrices(idx):
        # One row per window. Columns of Y are 3, 5, and 7 days. No horizon code.
        return emb[idx], Y[idx]

    val_curves = []

    def score(alpha, gamma, lr, l2, hidden):
        # _ord marks the ordered three-logit head, so the display name is not the old one-hot run.
        token = _setting_token(use_focal_loss, alpha, gamma, lr, l2, hidden) + '_ord'
        _wandb_open(
            output_dir, 'sweep', token,
            _wandb_config(
                alpha, gamma, lr, l2, use_focal_loss, thresholds, positive_copies,
                hp_epochs, train_epochs, n_folds, n_train_folds, n_val_folds, hidden,
            ),
        )
        try:
            train_x, train_y = matrices(train_idx)
            val_x, val_y = matrices(val_idx)
            _, val_loss, history, cdf_by_day, last_eval, train_history, pooled_train, pooled_eval = _fit_mlp(
                train_x, train_y, hp_epochs, batch_size, lr, device,
                use_focal_loss, alpha, gamma, positive_copies, val_x, val_y,
                threshold_days=thresholds, log_prefix='val',
                weight_decay=l2, hidden_sizes=hidden,
            )
            val_curves.append(_history_record(alpha, gamma, lr, history))
            _emit_holdout_figures(
                'val', history, train_history, pooled_train, pooled_eval, cdf_by_day, last_eval,
            )
            return val_loss
        finally:
            _wandb_close()

    winner, tried = select_hparams(
        iter_hparams(alphas, gammas, lrs, l2s, use_focal_loss, hiddens), score,
    )
    tprint(
        f"Winner alpha={winner['alpha']} gamma={winner['gamma']} lr={winner['lr']} "
        f"l2={winner['l2']} hidden={list(winner['hidden'])} val_loss={winner['val_loss']}"
    )
    fit_idx = np.concatenate([train_idx, val_idx])
    fit_x, fit_y = matrices(fit_idx)
    test_x, test_y = matrices(test_idx)
    # Test curves start here, after the winner is fixed. They do not choose it.
    refit_token = 'refit_' + _setting_token(
        use_focal_loss, winner['alpha'], winner['gamma'], winner['lr'], winner['l2'], winner['hidden'],
    ) + '_ord'
    _wandb_open(
        output_dir, 'refit', refit_token,
        _wandb_config(
            winner['alpha'], winner['gamma'], winner['lr'], winner['l2'], use_focal_loss, thresholds,
            positive_copies, hp_epochs, train_epochs, n_folds, n_train_folds, n_val_folds,
            winner['hidden'],
        ),
    )
    try:
        _model, _, test_history, cdf_by_day, last_eval, train_history, pooled_train, pooled_eval = _fit_mlp(
            fit_x, fit_y, train_epochs, batch_size, winner['lr'], device,
            use_focal_loss, winner['alpha'], winner['gamma'], positive_copies,
            test_x, test_y, threshold_days=thresholds,
            keep_cdf=True, log_prefix='test', weight_decay=winner['l2'],
            hidden_sizes=winner['hidden'],
        )
        _emit_holdout_figures(
            'test', test_history, train_history, pooled_train, pooled_eval, cdf_by_day, last_eval,
        )
    finally:
        _wandb_close()
    per_threshold = {}
    for column, threshold_days in enumerate(thresholds):
        mask = last_eval['horizon'] == column
        per_threshold[threshold_days] = _metrics_from_scores(
            last_eval['labels'][mask], last_eval['probs'][mask],
        )
        tprint(f'  test {threshold_days}d average_precision={per_threshold[threshold_days]["average_precision"]:.4f}')
    return {
        'selection': tried,
        'winner': winner,
        'test_metrics': per_threshold,
        'class_curves': {
            'val': val_curves,
            'test': _history_record(
                winner['alpha'], winner['gamma'], winner['lr'], test_history, cdf_by_day,
            ),
        },
        'thresholds': thresholds,
        'hp_epochs': hp_epochs,
        'train_epochs': train_epochs,
        'n_folds': n_folds,
        'n_train_folds': n_train_folds,
        'n_val_folds': n_val_folds,
    }


def train_and_save_results(
    threshold_days,
    embeddings,
    labels,
    baby_ids=None,
    use_focal_loss=True,
    loss_name='Focal Loss',
    k=5,
    batch_size=400,
    batch_positive_ratio=None,
    positive_copies=2,
    binning_mode='seasonal',
    output_suffix='',
    unlabeled=None,
    include_labeled=True,
    alphas=None,
    gammas=None,
    lrs=None,
    l2s=None,
    n_folds=5,
    n_train_folds=3,
    n_val_folds=1,
    hp_epochs=10,
    train_epochs=50,
    hiddens=None,
):
    """Train one threshold and write results/curves using the classify suffix.

    If output_suffix is set (preferred), it names artifacts. Else fall back
    to fine-grained-from-binning_mode so older call sites stay valid.
    unlabeled is {embeddings, labels, window_end, death_time} or None.
    """
    tprint(f"\n{'=' * 80}\nThreshold: {threshold_days} days ({loss_name})\n{'=' * 80}")

    # Each labelled fold sets its own target from its training rows.
    # Site-only training has no labelled fold, so it keeps the fixed config rate.
    if batch_positive_ratio is None and not include_labeled:
        batch_positive_ratio = UNLABELED_BATCH_POSITIVE_RATIO
    if include_labeled and batch_positive_ratio is None:
        tprint(
            f"Labelled epochs: {positive_copies:g} copies of each positive training row, "
            "every negative row once"
        )
    else:
        source = "caller" if include_labeled else "UNLABELED_BATCH_POSITIVE_RATIO"
        tprint(f"Train batch positive ratio: {batch_positive_ratio:.4f} ({source})")

    loss_suffix = 'focal' if use_focal_loss else 'ce'
    # Explicit suffix from main (incl. _concat / mix) overrides mode-only naming.
    if output_suffix:
        bin_suffix = output_suffix
    else:
        bin_suffix = FINE_GRAINED_OUTPUT_SUFFIX if binning_mode == BINNING_FINE_GRAINED else ''
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    output_dir = str(RESULTS_DIR / f'training_curves_{threshold_days}d_{loss_suffix}{bin_suffix}')

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Device: {device}")

    has_unlab = unlabeled is not None and len(unlabeled.get('embeddings') or []) > 0
    if include_labeled and not has_unlab:
        # Test babies never enter the sweep. The gap loader is a separate path below.
        result = holdout_labelled(
            _stack_emb(embeddings), labels, baby_ids, alphas, gammas, lrs, l2s,
            n_folds, n_train_folds, n_val_folds, hp_epochs, train_epochs,
            batch_size, device, use_focal_loss, positive_copies,
            output_dir=output_dir, threshold_days=threshold_days, hiddens=hiddens,
        )
        filename = str(RESULTS_DIR / f'results_{threshold_days}d_{loss_suffix}{bin_suffix}.pkl')
        with open(filename, 'wb') as f:
            pl.dump({**result, 'loss_type': loss_name, 'curve_output_dir': output_dir}, f)
        tprint(f'\nSaved: {filename}')
        return result

    alpha, gamma, lr, l2 = _one_gap_triple(alphas, gammas, lrs, l2s, use_focal_loss)
    avg, std, fold_metrics, fold_curve_data, cumulative_curves, fold_probabilities = k_fold_cv(
        embeddings,
        labels,
        baby_ids,
        k=k if include_labeled else 1,
        epochs=train_epochs,
        batch_size=batch_size,
        lr=lr,
        device=device,
        use_focal_loss=use_focal_loss,
        alpha=alpha,
        gamma=gamma,
        output_dir=output_dir,
        batch_positive_ratio=batch_positive_ratio,
        positive_copies=positive_copies,
        unlabeled=unlabeled,
        include_labeled=include_labeled,
        l2=l2,
        threshold_us=threshold_days * 86400 * US_PER_SECOND,
    )

    filename = str(RESULTS_DIR / f'results_{threshold_days}d_{loss_suffix}{bin_suffix}.pkl')
    with open(filename, 'wb') as f:
        pl.dump(
            {
                'avg': avg,
                'std': std,
                'fold_metrics': fold_metrics,
                'fold_curve_data': fold_curve_data,
                'cumulative_curves': cumulative_curves,
                'fold_probabilities': fold_probabilities,
                'curve_output_dir': output_dir,
                'loss_type': loss_name,
                'gamma': gamma if use_focal_loss else None,
                'l2': l2,
            },
            f,
        )
    tprint(f'\nSaved: {filename}')
    tprint(f'Saved curves: {output_dir}/')

    return avg, std, fold_metrics


# =============================================================================
# One model for all thresholds (classify --multi-threshold, labelled only)
# =============================================================================

# Added to artifact names so multi-threshold runs never overwrite per-threshold ones.
MULTI_THRESHOLD_SUFFIX = '_multi'


def train_and_save_results_multi_threshold(
    embeddings,
    labels_by_threshold,
    baby_ids,
    use_focal_loss=True,
    loss_name='Focal Loss',
    batch_size=400,
    output_suffix='',
    positive_copies=2,
    alphas=None,
    gammas=None,
    lrs=None,
    l2s=None,
    n_folds=5,
    n_train_folds=3,
    n_val_folds=1,
    hp_epochs=10,
    train_epochs=50,
    hiddens=None,
):
    """Train ONE model for all thresholds and write one results pickle per threshold.

    Pickles are named results_{N}d_{focal|ce}{suffix}_multi.pkl.
    """
    thresholds = sorted(labels_by_threshold)
    tprint(f"\n{'=' * 80}\nThresholds: {thresholds} days, one shared model ({loss_name})\n{'=' * 80}")

    # Each window once. Full batches take min(2p, 1) label-1 seats, p from that split's bits.
    tprint('Labelled epochs: each window once, batch seats at twice the training-split bit ratio')

    loss_suffix = 'focal' if use_focal_loss else 'ce'
    suffix = output_suffix + MULTI_THRESHOLD_SUFFIX
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    output_dir = str(RESULTS_DIR / f'training_curves_{loss_suffix}{suffix}')

    device = "cuda" if torch.cuda.is_available() else "cpu"
    tprint(f"Device: {device}")

    result = holdout_multi(
        _stack_emb(embeddings), labels_by_threshold, baby_ids, alphas, gammas, lrs, l2s,
        n_folds, n_train_folds, n_val_folds, hp_epochs, train_epochs,
        batch_size, device, use_focal_loss, positive_copies, output_dir=output_dir,
        hiddens=hiddens,
    )
    for threshold_days, metrics in result['test_metrics'].items():
        filename = str(RESULTS_DIR / f'results_{threshold_days}d_{loss_suffix}{suffix}.pkl')
        with open(filename, 'wb') as f:
            pl.dump(
                {
                    'selection': result['selection'],
                    'winner': result['winner'],
                    'test_metrics': metrics,
                    'thresholds': result['thresholds'],
                    'hp_epochs': hp_epochs,
                    'train_epochs': train_epochs,
                    'loss_type': loss_name,
                    'curve_output_dir': output_dir,
                    'class_curves': result['class_curves'],
                },
                f,
            )
        tprint(f'Saved: {filename}')

    return result