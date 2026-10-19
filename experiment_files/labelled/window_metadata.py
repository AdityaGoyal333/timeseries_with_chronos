"""Step 1: Enumerate candidate 80h windows for every baby .mat file.

Pipeline role
-------------
This is the first step. For every baby .mat file we enumerate all valid
80-hour sliding windows and store their (start, end) timestamps.

Why threshold-independent?
--------------------------
Death-proximity thresholds (3-day, 7-day, etc.) are applied later in Step 2.
Generating windows once here avoids re-scanning .mat files for each threshold.

Window modes
------------
uniform  — every candidate window can be selected (original behaviour).
hitrate  — only candidates passing window_passes_hit_rate can be selected,
           using the *_THRESHOLD overlap / cap settings.
Selection itself (keep all, else evenly spaced up to the cap) is the same.

Outputs (written by main)
-------
window_metadata.pkl            —  uniform mode, all babies combined
window_metadata_threshold.pkl  —  hitrate mode, all babies combined
"""

import numpy as np
import pandas as pd
import scipy.io

from constants import (
    CONTEXT_SIZE_SECONDS,
    HIT_RATE_MIN_BIN_FRACTION,
    HIT_RATE_MIN_VALID_BINS,
    MAX_METADATA_WINDOWS_NICU,
    MAX_METADATA_WINDOWS_NICU_THRESHOLD,
    MAX_METADATA_WINDOWS_NON_NICU,
    MAX_METADATA_WINDOWS_NON_NICU_THRESHOLD,
    NUM_WINDOWS,
    OVERLAP_PERCENTAGE_NICU,
    OVERLAP_PERCENTAGE_NICU_THRESHOLD,
    OVERLAP_PERCENTAGE_NON_NICU,
    OVERLAP_PERCENTAGE_NON_NICU_THRESHOLD,
    WINDOW_SIZE_SECONDS,
    WINDOWS_HITRATE,
    WINDOWS_UNIFORM,
)
from log_utils import tprint


def select_window_indices(candidate_indices, max_windows):
    """Keep every candidate, or max_windows evenly spaced ones across the list.

    Even spacing over the candidates preserves early AND late coverage.
    """
    candidate_indices = np.asarray(candidate_indices, dtype=int)
    if len(candidate_indices) <= max_windows:
        return candidate_indices
    picks = np.linspace(0, len(candidate_indices) - 1, max_windows, dtype=int)
    return candidate_indices[picks]


def hit_rate_inputs(timestamps, hr, spo2, bin_width, sample_gap=None):
    """Sorted timestamps, finite-pair mask, and rows expected per bin.

    Expected rows = bin width / sample gap. sample_gap is the fixed unlabelled
    step when given; otherwise it is this file's median positive gap.
    Returns None when the sampling gap cannot be estimated.
    """
    order = np.argsort(timestamps, kind='stable')
    timestamps = np.asarray(timestamps, dtype=np.float64)[order]
    valid = (np.isfinite(hr) & np.isfinite(spo2))[order]
    gaps = np.diff(timestamps)
    gaps = gaps[gaps > 0]
    if gaps.size == 0:
        return None
    if sample_gap is None:
        sample_gap = float(np.median(gaps))
    return timestamps, valid, bin_width / float(sample_gap)


def window_passes_hit_rate(timestamps, valid, expected_per_bin, window_start, bin_width):
    """True if enough of the NUM_WINDOWS bins hold enough finite HR+SpO2 rows.

    timestamps must be sorted (see hit_rate_inputs). Units only need to match
    between timestamps, window_start, and bin_width (seconds or µs).
    """
    window_end = window_start + NUM_WINDOWS * bin_width
    lo, hi = np.searchsorted(timestamps, [window_start, window_end], side='left')
    valid_ts = timestamps[lo:hi][valid[lo:hi]]
    bin_idx = ((valid_ts - window_start) // bin_width).astype(int)
    counts = np.bincount(bin_idx, minlength=NUM_WINDOWS)[:NUM_WINDOWS]
    passing_bins = int(np.sum(counts >= HIT_RATE_MIN_BIN_FRACTION * expected_per_bin))
    return passing_bins >= HIT_RATE_MIN_VALID_BINS


def generate_window_metadata_for_baby(mat_file_path, overlap_percentage, max_windows,
                                      window_mode=WINDOWS_UNIFORM, stats=None):
    """Return candidate windows for one baby, uniformly spaced when capped.

    Args:
        mat_file_path: Path to the baby's .mat recording.
        overlap_percentage: Fraction of overlap between consecutive windows
            (e.g. 0.5 → each window starts halfway through the previous one).
        max_windows: Cap on windows per baby; if exceeded, uniformly subsample.
        window_mode: WINDOWS_UNIFORM or WINDOWS_HITRATE (see module docstring).
        stats: Optional dict; adds 'candidates' and 'passed' counts.
    """
    try:
        mat_data = scipy.io.loadmat(mat_file_path)
    except Exception:
        # Corrupt or unreadable file — skip this baby silently
        return pd.DataFrame()

    # --- Extract timing info from the .mat file ---
    # pdata fields are stored in days; vt timestamps are in seconds
    birth_time = mat_data['pdata'][0][1]       # absolute recording start
    age_at_death = mat_data['pdata'][0][-1]    # days since birth at death (NaN if alive)
    death_ts = age_at_death * 86400 if not np.isnan(age_at_death) else np.nan

    if np.isnan(birth_time):
        return pd.DataFrame()

    timestamps = mat_data['vt'].flatten()      # vital-sign sample timestamps
    last_ts = timestamps[-1].item()            # last available data point

    # NICU = recorded death; NON_NICU = survived / no death timestamp
    baby_type = 'NICU' if not np.isnan(death_ts) else 'NON_NICU'
    baby_id = mat_file_path.split('/')[-1].replace('.mat', '')

    # Total usable recording length for this baby
    available_time = last_ts - birth_time
    if available_time < CONTEXT_SIZE_SECONDS:
        # Recording too short to fit even one 80-hour window
        return pd.DataFrame()

    # --- Sliding window geometry ---
    # step_size: how far we advance between consecutive window starts
    # 50% overlap → step = 50% of window length → 2× more windows
    step_size = CONTEXT_SIZE_SECONDS * (1 - overlap_percentage)

    # Number of windows that fit: first window starts at birth_time,
    # last valid start is when window_end would still be ≤ last_ts
    num_possible_windows = int((available_time - CONTEXT_SIZE_SECONDS) / step_size) + 1
    candidates = np.arange(num_possible_windows)

    if window_mode == WINDOWS_HITRATE:
        # Drop sparse candidates before the cap; HR col 0, SpO2 col 2 as in Step 3.
        inputs = hit_rate_inputs(
            timestamps, mat_data['vdata'][:, 0], mat_data['vdata'][:, 2], WINDOW_SIZE_SECONDS
        )
        if inputs is None:
            candidates = candidates[:0]
        else:
            candidates = np.array([
                idx for idx in candidates
                if window_passes_hit_rate(*inputs, birth_time + idx * step_size, WINDOW_SIZE_SECONDS)
            ], dtype=int)
    if stats is not None:
        stats['candidates'] = stats.get('candidates', 0) + num_possible_windows
        stats['passed'] = stats.get('passed', 0) + len(candidates)

    windows = []
    indices = select_window_indices(candidates, max_windows)

    # ToDo: can we parallelize this loop? It's not a huge bottleneck but it might speed up Step 1
    for idx in indices:
        window_start = birth_time + idx * step_size
        window_end = window_start + CONTEXT_SIZE_SECONDS

        # Safety check: int/float rounding can push window_end past last_ts
        if window_end <= last_ts:
            windows.append({
                # Identity only; training_data.resolve_mat_path finds the .mat.
                'mat_file': baby_id,
                'baby_id': baby_id,
                'window_start': window_start,   # absolute timestamp (seconds)
                'window_end': window_end,       # absolute timestamp (seconds)
                'baby_type': baby_type,
                'death_time': death_ts,         # seconds since birth (NOT absolute)
                'birth_time': birth_time,       # absolute timestamp (seconds)
            })

    return pd.DataFrame(windows)


def step1_settings(window_mode):
    """(non_nicu_overlap, non_nicu_max, nicu_overlap, nicu_max) for a window mode."""
    if window_mode == WINDOWS_HITRATE:
        return (OVERLAP_PERCENTAGE_NON_NICU_THRESHOLD, MAX_METADATA_WINDOWS_NON_NICU_THRESHOLD,
                OVERLAP_PERCENTAGE_NICU_THRESHOLD, MAX_METADATA_WINDOWS_NICU_THRESHOLD)
    return (OVERLAP_PERCENTAGE_NON_NICU, MAX_METADATA_WINDOWS_NON_NICU,
            OVERLAP_PERCENTAGE_NICU, MAX_METADATA_WINDOWS_NICU)


def log_candidate_stats(non_nicu_stats, nicu_stats):
    """Candidates that were eligible for selection, before the per-baby cap."""
    for name, s in (('Non-NICU', non_nicu_stats), ('NICU', nicu_stats)):
        total = s.get('candidates', 0)
        passed = s.get('passed', 0)
        pct = passed / total if total else 0.0
        tprint(f"  {name} candidates eligible: {passed}/{total} ({pct:.1%})")


def generate_all_window_metadata(nicu_files, non_nicu_files, window_mode=WINDOWS_UNIFORM):
    """Generate and persist metadata for all babies, with separate settings per type.

    NICU and Non-NICU babies can use different overlap % and window caps
    because their recording lengths and class sizes differ.
    """
    tprint("\n" + "=" * 80)
    tprint(" " * 20 + "STEP 1: GENERATING WINDOW METADATA")
    tprint(" " * 15 + "(Uniformly Spaced, Threshold-Independent)")
    tprint("=" * 80 + "\n")
    tprint(f"Window mode: {window_mode}")
    if window_mode == WINDOWS_HITRATE:
        tprint(f"  Bin passes at ≥{HIT_RATE_MIN_BIN_FRACTION:.0%} of expected rows; "
               f"window needs ≥{HIT_RATE_MIN_VALID_BINS}/{NUM_WINDOWS} bins\n")

    all_metadata = []
    non_nicu_stats, nicu_stats = {}, {}
    non_nicu_overlap, non_nicu_max, nicu_overlap, nicu_max = step1_settings(window_mode)

    # --- Non-NICU babies (survivors) ---
    tprint(f"Processing {len(non_nicu_files)} Non-NICU babies...")
    tprint(f"  Overlap: {non_nicu_overlap * 100:.0f}%")
    tprint(f"  Max metadata windows: {non_nicu_max}\n")

    for i, file_path in enumerate(non_nicu_files):
        baby_id = file_path.split('/')[-1].replace('.mat', '')
        if (i + 1) % 20 == 0 or i + 1 == len(non_nicu_files):
            tprint(f"  Progress: {i + 1}/{len(non_nicu_files)} babies")
        try:
            df = generate_window_metadata_for_baby(
                file_path,
                overlap_percentage=non_nicu_overlap,
                max_windows=non_nicu_max,
                window_mode=window_mode,
                stats=non_nicu_stats,
            )
            all_metadata.append(df)  # empty DataFrame is fine — concat handles it
        except Exception as e:
            tprint(f"  ✗ Error with baby {baby_id}: {e}")

    # --- NICU babies (deceased) ---
    tprint(f"\nProcessing {len(nicu_files)} NICU babies...")
    tprint(f"  Overlap: {nicu_overlap * 100:.0f}%")
    tprint(f"  Max metadata windows: {nicu_max}\n")

    for i, file_path in enumerate(nicu_files):
        baby_id = file_path.split('/')[-1].replace('.mat', '')
        if (i + 1) % 10 == 0 or i + 1 == len(nicu_files):
            tprint(f"  Progress: {i + 1}/{len(nicu_files)} babies")
        try:
            df = generate_window_metadata_for_baby(
                file_path,
                overlap_percentage=nicu_overlap,
                max_windows=nicu_max,
                window_mode=window_mode,
                stats=nicu_stats,
            )
            all_metadata.append(df)
        except Exception as e:
            tprint(f"  ✗ Error with baby {baby_id}: {e}")

    metadata_df = pd.concat(all_metadata, ignore_index=True)

    tprint(f"\n{'=' * 80}")
    tprint(f"✓ Total metadata windows: {len(metadata_df)}")
    # Hit-rate mode can reject every window, leaving a DataFrame with no columns.
    if len(metadata_df):
        tprint(f"  Non-NICU: {len(metadata_df[metadata_df['baby_type'] == 'NON_NICU'])}")
        tprint(f"  NICU: {len(metadata_df[metadata_df['baby_type'] == 'NICU'])}")
    log_candidate_stats(non_nicu_stats, nicu_stats)
    tprint(f"{'=' * 80}\n")

    return metadata_df
