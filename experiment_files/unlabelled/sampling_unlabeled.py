"""Step 2 (unlabeled): downsample windows and write the classify roster.

Pipeline role
-------------
Same per-baby counts and NICU late bias as labeled sampling. Death time is
left NaN; classify fills 0/1 for NICU rows later. main.py passes this mode's
metadata file and this mode's counts. It appends only windows not already stored.

Outputs (written by main under data/unlabeled/site_i/)
-------
windows_to_embed.pkl                  — unique windows (Step 3; no label)
sampled_windows_all_thresholds.pkl    — those windows × thresholds + label
"""

import numpy as np
import pandas as pd

from constants import (
    NICU_LATE_WINDOW_BIAS,
    NUM_SAMPLE_WINDOWS_NICU,
    NUM_SAMPLE_WINDOWS_NON_NICU,
    THRESHOLDS_DAYS,
)
from log_utils import tprint


def sample_windows_once(metadata_df,
                        n_non_nicu=NUM_SAMPLE_WINDOWS_NON_NICU,
                        n_nicu=NUM_SAMPLE_WINDOWS_NICU,
                        late_bias=NICU_LATE_WINDOW_BIAS):
    """Downsample unlabeled metadata windows (class-balance aware, no labels).

    Defaults are the uniform-source settings; the threshold source passes its own.
    """
    tprint("\n" + "=" * 80)
    tprint(" " * 12 + "STEP 2 (UNLABELED): SAMPLING WINDOWS")
    tprint("=" * 80 + "\n")

    all_sampled_windows = []

    tprint("Sampling Non-NICU babies (REDUCED for balance)...")
    non_nicu_babies = metadata_df[metadata_df['baby_type'] == 'NON_NICU']['baby_id'].unique()

    non_nicu_count = 0
    for baby_id in non_nicu_babies:
        baby_windows = metadata_df[metadata_df['baby_id'] == baby_id]
        n_available = len(baby_windows)
        n_needed = n_non_nicu

        if n_available <= n_needed:
            selected = baby_windows.copy()
        else:
            indices = np.linspace(0, n_available - 1, n_needed, dtype=int)
            selected = baby_windows.iloc[indices].copy()

        all_sampled_windows.append(selected)
        non_nicu_count += len(selected)

    n_non = len(non_nicu_babies)
    tprint(f"  ✓ Sampled {non_nicu_count} windows from {n_non} Non-NICU babies")
    if n_non:
        tprint(f"    Average: {non_nicu_count / n_non:.1f} windows/baby\n")
    else:
        tprint("")

    tprint("Sampling NICU babies (BIASED toward later windows)...")
    nicu_babies = metadata_df[metadata_df['baby_type'] == 'NICU']['baby_id'].unique()

    nicu_count = 0
    early_count = 0
    late_count = 0

    for baby_id in nicu_babies:
        baby_windows = metadata_df[metadata_df['baby_id'] == baby_id].sort_values('window_start')
        n_available = len(baby_windows)
        n_needed = n_nicu

        if n_available <= n_needed:
            selected = baby_windows.copy()
            all_sampled_windows.append(selected)
            nicu_count += len(selected)
        else:
            midpoint = len(baby_windows) // 2
            early_windows = baby_windows.iloc[:midpoint]
            late_windows = baby_windows.iloc[midpoint:]

            n_late = int(n_needed * late_bias)
            n_early = n_needed - n_late
            selected_windows = []

            if len(early_windows) > 0 and n_early > 0:
                n_early_actual = min(n_early, len(early_windows))
                indices = np.linspace(0, len(early_windows) - 1, n_early_actual, dtype=int)
                selected_windows.append(early_windows.iloc[indices])
                early_count += n_early_actual

            if len(late_windows) > 0 and n_late > 0:
                n_late_actual = min(n_late, len(late_windows))
                indices = np.linspace(0, len(late_windows) - 1, n_late_actual, dtype=int)
                selected_windows.append(late_windows.iloc[indices])
                late_count += n_late_actual

            if selected_windows:
                selected = pd.concat(selected_windows)
                all_sampled_windows.append(selected)
                nicu_count += len(selected)

    n_nicu = len(nicu_babies)
    tprint(f"  ✓ Sampled {nicu_count} windows from {n_nicu} NICU babies")
    if n_nicu:
        tprint(f"    Average: {nicu_count / n_nicu:.1f} windows/baby")
    if nicu_count:
        tprint(f"    Early windows: {early_count} ({early_count / nicu_count * 100:.1f}%)")
        tprint(f"    Late windows: {late_count} ({late_count / nicu_count * 100:.1f}%)\n")
    else:
        tprint("")

    if not all_sampled_windows:
        tprint(f"{'=' * 80}")
        tprint("✓ Total sampled windows: 0")
        tprint(f"{'=' * 80}\n")
        return metadata_df.iloc[0:0].copy()

    sampled_windows_df = pd.concat(all_sampled_windows, ignore_index=True)

    tprint(f"{'=' * 80}")
    tprint(f"✓ Total sampled windows: {len(sampled_windows_df)}")
    tprint(f"  Non-NICU: {len(sampled_windows_df[sampled_windows_df['baby_type'] == 'NON_NICU'])}")
    tprint(f"  NICU: {len(sampled_windows_df[sampled_windows_df['baby_type'] == 'NICU'])}")
    tprint(f"  Bias applied: {late_bias * 100:.0f}% late, {(1 - late_bias) * 100:.0f}% early")
    tprint(f"{'=' * 80}\n")

    return sampled_windows_df


def assign_labels_for_all_thresholds(sampled_windows_df):
    """Copy sampled windows once per threshold. Do not compute death proximity.

    NON_NICU (died_yn != Yes) → label 0.
    NICU (died_yn == Yes) → label NaN; classify fills this later.
    death_time is last age_us from metadata (absolute), not in-hospital death.
    """
    tprint("\n" + "=" * 80)
    tprint(" " * 12 + "UNLABELED LABELS (0 / NaN, NO DEATH TIME)")
    tprint("=" * 80 + "\n")

    all_labeled_data = []

    for threshold_days in THRESHOLDS_DAYS:
        tprint(f"Assigning placeholder labels for {threshold_days}-day threshold...")
        df = sampled_windows_df.copy()
        df['threshold_days'] = threshold_days
        df['label'] = np.nan
        df.loc[df['baby_type'] == 'NON_NICU', 'label'] = 0

        n_total = len(df)
        n_label_0 = (df['label'] == 0).sum()
        n_nan = df['label'].isna().sum()
        tprint(f"  ✓ Total: {n_total}, Label 0: {n_label_0}, Label NaN: {n_nan}\n")
        all_labeled_data.append(df)

    all_labeled_df = pd.concat(all_labeled_data, ignore_index=True)
    unique_windows_df = sampled_windows_df.copy()

    tprint(f"{'=' * 80}")
    tprint(f"✓ Threshold-table rows: {len(all_labeled_df)}")
    tprint(f"✓ Unique windows: {len(unique_windows_df)}")
    tprint(f"{'=' * 80}\n")

    return all_labeled_df, unique_windows_df


def sample_and_label_all_thresholds(metadata_df,
                                    n_non_nicu=NUM_SAMPLE_WINDOWS_NON_NICU,
                                    n_nicu=NUM_SAMPLE_WINDOWS_NICU,
                                    late_bias=NICU_LATE_WINDOW_BIAS):
    """Sample one metadata file, then attach 0/NaN labels for every threshold.

    The caller passes the counts for this mode. An empty sample labels nothing.
    """
    sampled_windows_df = sample_windows_once(
        metadata_df, n_non_nicu=n_non_nicu, n_nicu=n_nicu, late_bias=late_bias,
    )
    if len(sampled_windows_df) == 0:
        tprint("✓ No windows sampled; nothing to label\n")
        return sampled_windows_df, sampled_windows_df.copy()
    return assign_labels_for_all_thresholds(sampled_windows_df)

