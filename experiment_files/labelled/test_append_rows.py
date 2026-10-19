"""Append rules for train. No Chronos, .mat, or parquet files.

Run from experiment_files/:
  python labelled/test_append_rows.py
"""

import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from labelled.sampling import (  # noqa: E402
    LABEL_KEY_COLUMNS,
    WINDOW_KEY_COLUMNS,
    append_missing_rows,
    sample_and_label_all_thresholds,
)


def _window(baby, start, end, baby_type='NON_NICU'):
    return {
        'mat_file': baby,
        'baby_id': baby,
        'window_start': start,
        'window_end': end,
        'baby_type': baby_type,
        'death_time': None,
        'birth_time': 0,
    }


def test_stored_row_is_kept():
    existing = pd.DataFrame([_window('a', 0, 10)])
    new = pd.DataFrame([_window('a', 0, 10, baby_type='NICU')])
    out = append_missing_rows(existing, new, WINDOW_KEY_COLUMNS)
    assert len(out) == 1
    assert out.iloc[0]['baby_type'] == 'NON_NICU'


def test_new_key_is_appended():
    existing = pd.DataFrame([_window('a', 0, 10)])
    new = pd.DataFrame([_window('a', 10, 20)])
    out = append_missing_rows(existing, new, WINDOW_KEY_COLUMNS)
    assert len(out) == 2
    assert list(out['window_start']) == [0, 10]


def test_label_key_includes_threshold():
    existing = pd.DataFrame([{**_window('a', 0, 10), 'threshold_days': 3, 'label': 0}])
    new = pd.DataFrame([
        {**_window('a', 0, 10), 'threshold_days': 3, 'label': 1},
        {**_window('a', 0, 10), 'threshold_days': 5, 'label': 1},
    ])
    out = append_missing_rows(existing, new, LABEL_KEY_COLUMNS)
    assert len(out) == 2
    assert list(out['threshold_days']) == [3, 5]
    assert out.iloc[0]['label'] == 0


def test_nan_label_is_not_a_duplicate():
    existing = pd.DataFrame([{**_window('a', 0, 10), 'threshold_days': 3, 'label': float('nan')}])
    new = pd.DataFrame([{**_window('a', 0, 10), 'threshold_days': 3, 'label': float('nan')}])
    out = append_missing_rows(existing, new, LABEL_KEY_COLUMNS)
    assert len(out) == 1


def test_empty_new_leaves_existing():
    existing = pd.DataFrame([_window('a', 0, 10)])
    out = append_missing_rows(existing, existing.iloc[0:0], WINDOW_KEY_COLUMNS)
    assert len(out) == 1
    assert out.iloc[0]['mat_file'] == 'a'


def test_empty_sample_does_not_raise():
    empty = pd.DataFrame(columns=['mat_file', 'baby_id', 'window_start', 'window_end', 'baby_type'])
    labeled, unique = sample_and_label_all_thresholds(empty)
    assert len(labeled) == 0
    assert len(unique) == 0


if __name__ == '__main__':
    test_stored_row_is_kept()
    test_new_key_is_appended()
    test_label_key_includes_threshold()
    test_nan_label_is_not_a_duplicate()
    test_empty_new_leaves_existing()
    test_empty_sample_does_not_raise()
    print('ok')
