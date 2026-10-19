"""Shape and split checks for the one-layer transformer. No caches and no Chronos.

Run from experiment_files/:
  python labelled/test_transformer_forward.py
"""

import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from transformer_classifier import (  # noqa: E402
    D_MODEL,
    HorizonTransformer,
    assert_nested,
    expand_fold,
    split_by_baby,
)


def test_forward_shapes():
    """Lift is 1->D_MODEL, collapse is D_MODEL->1, and the head is Linear(N, 1)."""
    n_tokens = 16
    model = HorizonTransformer(n_tokens)
    logits = model(torch.zeros(2, n_tokens), torch.zeros(2, dtype=torch.long))
    assert logits.shape == (2,)
    assert model.scalar_lift.in_features == 1
    assert model.scalar_lift.out_features == D_MODEL
    assert model.token_to_scalar.in_features == D_MODEL
    assert model.token_to_scalar.out_features == 1
    assert isinstance(model.classifier, nn.Linear)
    assert model.classifier.in_features == n_tokens
    assert model.classifier.out_features == 1
    # No layer reads all N values before the head. The lift reads one scalar.
    wide = [
        name for name, mod in model.named_modules()
        if name != 'classifier'
        and isinstance(mod, nn.Linear)
        and mod.in_features == n_tokens
    ]
    assert wide == []


def test_horizon_changes_the_logit():
    """The horizon embedding is an input. Two indexes must not score the same."""
    torch.manual_seed(0)
    model = HorizonTransformer(16).eval()
    vectors = torch.randn(4, 16)
    three_day = model(vectors, torch.zeros(4, dtype=torch.long))
    five_day = model(vectors, torch.ones(4, dtype=torch.long))
    assert not torch.allclose(three_day, five_day)


def test_baby_rows_stay_together_before_copies():
    """Two rows of one baby are on the same side of the split, before horizon copies."""
    babies = np.array([0, 0, 1, 1, 2, 2, 3, 3])
    strata = np.array([0, 1, 0, 1, 0, 1, 0, 1])
    features = np.zeros((len(babies), 2))
    for train_idx, val_idx in split_by_baby(features, strata, babies, n_splits=2):
        side = {}
        for idx, name in ((train_idx, 'train'), (val_idx, 'val')):
            for row in idx:
                side[int(row)] = name
        baby0 = [row for row, baby in enumerate(babies) if baby == 0]
        assert side[baby0[0]] == side[baby0[1]]
        # Copies are made from that index list, so both rows are repeated together.
        rows, horizons = expand_fold(train_idx if side[baby0[0]] == 'train' else val_idx)
        assert list(horizons[:len(rows) // 3]) == [0] * (len(rows) // 3)
        assert (rows == baby0[0]).sum() == 3
        assert (rows == baby0[1]).sum() == 3


def test_nested_labels():
    """A 3-day positive with a 5-day negative is rejected."""
    assert_nested(np.array([[0, 1, 1], [1, 1, 1]]))
    try:
        assert_nested(np.array([[1, 0, 0]]))
    except ValueError:
        return
    raise AssertionError('non-nested labels were accepted')


if __name__ == '__main__':
    test_forward_shapes()
    test_horizon_changes_the_logit()
    test_baby_rows_stay_together_before_copies()
    test_nested_labels()
    print('ok')
