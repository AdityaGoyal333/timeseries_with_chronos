"""Step 1 (unlabeled): candidate 80h windows from parquet vitals.

Pipeline role
-------------
Same overlap/caps as labeled window_metadata, but t0 is min(age_us) rather
than birth, and clocks stay in microseconds.

birth_time / death_time are first and last age_us (absolute), not calendar
birth or in-hospital death. NICU vs NON_NICU still comes from died_yn.

Window modes (uniform / hitrate) and their Step 1 settings are shared with the
labeled module. Bin width is in µs. Hit rate uses the site's fixed sample gap.

Outputs (written by main under data/unlabeled/site_i/)
-------
window_metadata.pkl            —  uniform mode
window_metadata_threshold.pkl  —  hitrate mode
"""

from pathlib import Path

import numpy as np
import pandas as pd

from constants import (
    CONTEXT_SIZE_US,
    UNLABELED_SAMPLE_GAP_US,
    US_PER_SECOND,
    WINDOW_SIZE_US,
    WINDOWS_HITRATE,
    WINDOWS_UNIFORM,
)
from labelled.window_metadata import (
    hit_rate_inputs,
    log_candidate_stats,
    select_window_indices,
    step1_settings,
    window_passes_hit_rate,
)
from log_utils import tprint


def generate_window_metadata_for_baby(parquet_path, overlap_percentage, max_windows, baby_type,
                                      window_mode=WINDOWS_UNIFORM, stats=None, sample_gap=None):
    """Return candidate 80h windows for one parquet, uniformly spaced when capped."""
    # Vitals are only needed to score hit rate; uniform reads timestamps alone.
    columns = ['age_us', 'HR', 'SPO2'] if window_mode == WINDOWS_HITRATE else ['age_us']
    try:
        df = pd.read_parquet(parquet_path, columns=columns)
    except Exception:
        return pd.DataFrame()

    if df.empty or df['age_us'].isna().all():
        return pd.DataFrame()

    t0 = int(df['age_us'].min())
    last_ts = int(df['age_us'].max())
    available_time = last_ts - t0
    if available_time < CONTEXT_SIZE_US:
        return pd.DataFrame()

    baby_id = Path(parquet_path).stem
    step_size = CONTEXT_SIZE_US * (1 - overlap_percentage)
    num_possible_windows = int((available_time - CONTEXT_SIZE_US) / step_size) + 1
    candidates = np.arange(num_possible_windows)

    if window_mode == WINDOWS_HITRATE:
        # Rows without a timestamp cannot be placed in a bin.
        df = df.dropna(subset=['age_us'])
        inputs = hit_rate_inputs(
            df['age_us'].to_numpy(dtype=np.float64),
            df['HR'].to_numpy(dtype=np.float64),
            df['SPO2'].to_numpy(dtype=np.float64),
            WINDOW_SIZE_US,
            sample_gap=sample_gap,
        )
        if inputs is None:
            candidates = candidates[:0]
        else:
            candidates = np.array([
                idx for idx in candidates
                if window_passes_hit_rate(*inputs, t0 + idx * step_size, WINDOW_SIZE_US)
            ], dtype=int)
    if stats is not None:
        stats['candidates'] = stats.get('candidates', 0) + num_possible_windows
        stats['passed'] = stats.get('passed', 0) + len(candidates)

    indices = select_window_indices(candidates, max_windows)

    windows = []
    for idx in indices:
        window_start = t0 + idx * step_size
        window_end = window_start + CONTEXT_SIZE_US
        if window_end <= last_ts:
            windows.append({
                # Identity only; training_unlabeled resolves the parquet from this id.
                'mat_file': baby_id,
                'baby_id': baby_id,
                'window_start': window_start,
                'window_end': window_end,
                'baby_type': baby_type,
                # Absolute last sample (µs), not labeled "seconds since birth".
                'death_time': last_ts,
                'birth_time': t0,
            })

    return pd.DataFrame(windows)


def generate_all_window_metadata(nicu_files, non_nicu_files, window_mode=WINDOWS_UNIFORM, site=None):
    """Generate unlabeled metadata for all parquet babies, NICU vs NON_NICU settings."""
    tprint("\n" + "=" * 80)
    tprint(" " * 16 + "STEP 1 (UNLABELED): WINDOW METADATA")
    tprint(" " * 10 + "(First age_us, microseconds, threshold-independent)")
    tprint("=" * 80 + "\n")
    tprint(f"Window mode: {window_mode}\n")
    # Fixed step for this site. Labelled hit rate still estimates its own median.
    sample_gap = UNLABELED_SAMPLE_GAP_US[site] if window_mode == WINDOWS_HITRATE else None
    if sample_gap is not None:
        tprint(f"  Hit-rate sample gap: {sample_gap / US_PER_SECOND:.0f}s ({site})\n")

    all_metadata = []
    non_nicu_stats, nicu_stats = {}, {}
    non_nicu_overlap, non_nicu_max, nicu_overlap, nicu_max = step1_settings(window_mode)

    tprint(f"Processing {len(non_nicu_files)} Non-NICU babies...")
    tprint(f"  Overlap: {non_nicu_overlap * 100:.0f}%")
    tprint(f"  Max metadata windows: {non_nicu_max}\n")

    for i, file_path in enumerate(non_nicu_files):
        baby_id = Path(file_path).stem
        if (i + 1) % 20 == 0 or i + 1 == len(non_nicu_files):
            tprint(f"  Progress: {i + 1}/{len(non_nicu_files)} babies")
        try:
            df = generate_window_metadata_for_baby(
                file_path,
                overlap_percentage=non_nicu_overlap,
                max_windows=non_nicu_max,
                baby_type='NON_NICU',
                window_mode=window_mode,
                stats=non_nicu_stats,
                sample_gap=sample_gap,
            )
            all_metadata.append(df)
        except Exception as e:
            tprint(f"  ✗ Error with baby {baby_id}: {e}")

    tprint(f"\nProcessing {len(nicu_files)} NICU babies...")
    tprint(f"  Overlap: {nicu_overlap * 100:.0f}%")
    tprint(f"  Max metadata windows: {nicu_max}\n")

    for i, file_path in enumerate(nicu_files):
        baby_id = Path(file_path).stem
        if (i + 1) % 10 == 0 or i + 1 == len(nicu_files):
            tprint(f"  Progress: {i + 1}/{len(nicu_files)} babies")
        try:
            df = generate_window_metadata_for_baby(
                file_path,
                overlap_percentage=nicu_overlap,
                max_windows=nicu_max,
                baby_type='NICU',
                window_mode=window_mode,
                stats=nicu_stats,
                sample_gap=sample_gap,
            )
            all_metadata.append(df)
        except Exception as e:
            tprint(f"  ✗ Error with baby {baby_id}: {e}")

    if not all_metadata:
        tprint("✗ No unlabeled metadata windows generated\n")
        return pd.DataFrame()

    metadata_df = pd.concat(all_metadata, ignore_index=True)

    tprint(f"\n{'=' * 80}")
    tprint(f"✓ Total metadata windows: {len(metadata_df)}")
    if len(metadata_df) > 0:
        tprint(f"  Non-NICU: {len(metadata_df[metadata_df['baby_type'] == 'NON_NICU'])}")
        tprint(f"  NICU: {len(metadata_df[metadata_df['baby_type'] == 'NICU'])}")
    log_candidate_stats(non_nicu_stats, nicu_stats)
    tprint(f"{'=' * 80}\n")

    return metadata_df
