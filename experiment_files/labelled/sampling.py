"""Step 2: Downsample candidate windows and label them for all thresholds.

Pipeline role
-------------
Step 1 produces thousands of candidate windows per baby. This step:
  1. Downsamples to a tractable set for Chronos embedding (Step 3).
  2. Assigns binary labels under each death-proximity threshold.

Key design choice
-----------------
The SAME sampled windows are reused for every threshold — only the labels
change. That way we embed each window once but train classifiers for
3-day, 7-day, 14-day, etc. without re-running Chronos.

train --windows chooses which metadata file main.py passes in. This module
samples that one file. main.py appends only windows not already stored.

Outputs
-------
sampled_windows_all_thresholds.pkl  —  labeled rows (windows × thresholds)
windows_to_embed.pkl                —  unique windows only (for Step 3)
"""

import numpy as np
import pandas as pd

from constants import (
    NICU_LATE_WINDOW_BIAS,
    NUM_SAMPLE_WINDOWS_NICU,
    NUM_SAMPLE_WINDOWS_NON_NICU,
    THRESHOLDS_DAYS,
    THRESHOLDS_SECONDS
)
from log_utils import tprint

# Baby id is stored in mat_file. These three fields are the window's identity.
# The labels file also distinguishes threshold_days (one row per threshold).
WINDOW_KEY_COLUMNS = ['mat_file', 'window_start', 'window_end']
LABEL_KEY_COLUMNS = WINDOW_KEY_COLUMNS + ['threshold_days']


def sample_windows_once(metadata_df,
                        n_non_nicu=NUM_SAMPLE_WINDOWS_NON_NICU,
                        n_nicu=NUM_SAMPLE_WINDOWS_NICU,
                        late_bias=NICU_LATE_WINDOW_BIAS):
    """Downsample metadata windows before embedding (class-balance aware).

    Problem: Non-NICU babies far outnumber NICU babies, and each Non-NICU
    baby has a long recording → many windows. Without downsampling the
    classifier would see mostly label-0 (non-death) examples.

    Strategy:
      - Non-NICU: take n_non_nicu per baby, evenly spaced.
      - NICU: take n_nicu per baby, biased toward the late (pre-death) half
        of the timeline where label-1 windows live.
    Defaults are the uniform-source settings; the threshold source passes its own.
    """
    tprint("\n" + "=" * 80)
    tprint(" " * 15 + "STEP 2: SAMPLING WINDOWS (BIASED FOR BALANCE)")
    tprint("=" * 80 + "\n")

    all_sampled_windows = []

    # ------------------------------------------------------------------
    # Non-NICU babies — uniform sampling, fewer windows per baby
    # ------------------------------------------------------------------
    tprint("Sampling Non-NICU babies (REDUCED for balance)...")
    non_nicu_babies = metadata_df[metadata_df['baby_type'] == 'NON_NICU']['baby_id'].unique()

    non_nicu_count = 0
    for baby_id in non_nicu_babies:
        baby_windows = metadata_df[metadata_df['baby_id'] == baby_id]
        n_available = len(baby_windows)
        n_needed = n_non_nicu

        if n_available <= n_needed:
            # Baby has fewer windows than we want — take them all
            selected = baby_windows.copy()
        else:
            # Pick n_needed evenly spaced rows (by index position, not time)
            indices = np.linspace(0, n_available - 1, n_needed, dtype=int)
            selected = baby_windows.iloc[indices].copy()

        all_sampled_windows.append(selected)
        non_nicu_count += len(selected)

    tprint(f"  ✓ Sampled {non_nicu_count} windows from {len(non_nicu_babies)} Non-NICU babies")
    # Guards: a strict hit-rate source can leave one group with no babies.
    if len(non_nicu_babies):
        tprint(f"    Average: {non_nicu_count / len(non_nicu_babies):.1f} windows/baby\n")

    # ------------------------------------------------------------------
    # NICU babies — biased sampling toward late (pre-death) windows
    # ------------------------------------------------------------------
    tprint("Sampling NICU babies (BIASED toward later windows)...")
    nicu_babies = metadata_df[metadata_df['baby_type'] == 'NICU']['baby_id'].unique()

    nicu_count = 0
    early_count = 0   # for logging: how many windows came from first half
    late_count = 0    # for logging: how many came from second half

    for baby_id in nicu_babies:
        # Must sort so "early" = first half of timeline, "late" = second half
        baby_windows = metadata_df[metadata_df['baby_id'] == baby_id].sort_values('window_start')
        n_available = len(baby_windows)
        n_needed = n_nicu

        if n_available <= n_needed:
            # Not enough windows to subsample — keep all
            selected = baby_windows.copy()
            all_sampled_windows.append(selected)
            nicu_count += len(selected)
            # early_count / late_count stay 0 (stats only apply when subsampling)
        else:
            # Split timeline in half by window count (not by time duration)
            midpoint = len(baby_windows) // 2
            early_windows = baby_windows.iloc[:midpoint]
            late_windows = baby_windows.iloc[midpoint:]

            # e.g. late_bias=0.7 → 70% of slots go to late half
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

    tprint(f"  ✓ Sampled {nicu_count} windows from {len(nicu_babies)} NICU babies")
    if nicu_count:
        tprint(f"    Average: {nicu_count / len(nicu_babies):.1f} windows/baby")
        tprint(f"    Early windows: {early_count} ({early_count / nicu_count * 100:.1f}%)")
        tprint(f"    Late windows: {late_count} ({late_count / nicu_count * 100:.1f}%)\n")

    # A hit-rate scan can reject every baby. Return no rows instead of crashing.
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
    """Label the same windows under each death-proximity threshold.

    Label definition (NICU babies only):
      Label 1 (positive): window_end falls inside the last `threshold` seconds
                          before death  →  "close to death"
      Label 0 (negative): window_end is earlier  →  "far from death"

    Non-NICU babies always get label 0 (they did not die in-hospital).

    Timeline example (7-day threshold):
      birth -------- window_end? -------- |← 7 days →| death
                                          threshold_start
      If window_end > threshold_start  →  label 1
    """
    tprint("\n" + "=" * 80)
    tprint(" " * 15 + "ASSIGNING LABELS FOR ALL THRESHOLDS")
    tprint(" " * 20 + "(Same windows, different labels)")
    tprint("=" * 80 + "\n")

    all_labeled_data = []

    for threshold_days, threshold_seconds in zip(THRESHOLDS_DAYS, THRESHOLDS_SECONDS):
        tprint(f"Assigning labels for {threshold_days}-day threshold...")

        df = sampled_windows_df.copy()

        # All Non-NICU → label 0 (negative class / no imminent death)
        df.loc[df['baby_type'] == 'NON_NICU', 'label'] = 0

        nicu_mask = df['baby_type'] == 'NICU'

        # Convert relative death_time to absolute timestamp for comparison
        # death_time = seconds since birth; window_end = absolute seconds
        absolute_death = df.loc[nicu_mask, 'birth_time'] + df.loc[nicu_mask, 'death_time']
        threshold_start = absolute_death - threshold_seconds

        # Window is "positive" if it ends anywhere inside the threshold window
        df.loc[nicu_mask, 'label'] = (df.loc[nicu_mask, 'window_end'] > threshold_start).astype(int)
        df['threshold_days'] = threshold_days

        all_labeled_data.append(df)

        n_total = len(df)
        n_label_0 = (df['label'] == 0).sum()
        n_label_1 = (df['label'] == 1).sum()
        tprint(f"  ✓ Total: {n_total}, Label 0: {n_label_0}, Label 1: {n_label_1}")
        tprint(f"    Class balance: {n_label_0 / n_total * 100:.1f}% / {n_label_1 / n_total * 100:.1f}%\n")

    # Stack all thresholds — same windows repeated with different labels
    all_labeled_df = pd.concat(all_labeled_data, ignore_index=False)

    # Step 3 only needs unique windows (labels don't affect the embedding)
    unique_windows_df = sampled_windows_df.copy()

    tprint(f"\n{'=' * 80}")
    tprint(f"✓ Total labeled entries: {len(all_labeled_df)}")
    tprint(f"✓ Unique windows: {len(unique_windows_df)}")
    tprint(f"  (Each window appears {len(THRESHOLDS_DAYS)} times with different labels)")
    tprint(f"{'=' * 80}\n")

    return all_labeled_df, unique_windows_df


def append_missing_rows(existing, new, key_columns):
    """Keep every stored row. Add rows from new whose key is not already there.

    Match on key_columns only. Do not match on label: an unlabeled died-file
    label is NaN, and NaN never equals NaN, so a row match would duplicate it.
    Do not match on the dataframe index: label copies repeat those indexes.
    """
    if new is None or len(new) == 0:
        if existing is None or len(existing) == 0:
            return pd.DataFrame() if new is None else new.reset_index(drop=True)
        return existing.reset_index(drop=True)

    # One new row per key. Rows already stored are left unchanged, not refreshed.
    new = new.drop_duplicates(subset=key_columns, keep='first')
    if existing is None or len(existing) == 0:
        return new.reset_index(drop=True)

    have = set(existing[key_columns].itertuples(index=False, name=None))
    keep = [key not in have for key in new[key_columns].itertuples(index=False, name=None)]
    added = new.loc[keep]
    if len(added) == 0:
        return existing.reset_index(drop=True)
    # Keep the stored column set so an older pickle is not given new columns.
    return pd.concat([existing, added.reindex(columns=list(existing.columns))], ignore_index=True)


def sample_and_label_all_thresholds(metadata_df,
                                    n_non_nicu=NUM_SAMPLE_WINDOWS_NON_NICU,
                                    n_nicu=NUM_SAMPLE_WINDOWS_NICU,
                                    late_bias=NICU_LATE_WINDOW_BIAS):
    """Sample one metadata file, then label those windows for every threshold.

    The caller passes the counts for this mode. main.py appends only the
    windows that are not already in the shared output files.
    """
    sampled_windows_df = sample_windows_once(
        metadata_df, n_non_nicu=n_non_nicu, n_nicu=n_nicu, late_bias=late_bias,
    )
    if len(sampled_windows_df) == 0:
        tprint("✓ No windows sampled; nothing to label\n")
        return sampled_windows_df, sampled_windows_df.copy()
    return assign_labels_for_all_thresholds(sampled_windows_df)



# window_start + window_duration + threshold > absolute_death_time