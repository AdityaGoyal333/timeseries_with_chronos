"""Temporary labelled patch embeddings. Does not touch the pickle caches.

The existing caches stay last-token vectors of length 1536. This script writes
a separate memmap plus a key-to-row index so a window can be loaded without
reading the whole file:

  data/labelled/patch_embeddings/seasonal.npy
  data/labelled/patch_embeddings/seasonal_index.pkl
  data/labelled/patch_embeddings/fine_grained.npy
  data/labelled/patch_embeddings/fine_grained_index.pkl

Each stored row is (60, 1536) float16: 60 Chronos patches, heart rate then
SpO2. Condor returns both pairs into the repo's patch_embeddings folder.

Run from experiment_files/:
  python labelled/export_patch_embeddings.py --mode seasonal --batch-size 8
  python labelled/export_patch_embeddings.py --mode fine_grained --batch-size 8
  python labelled/export_patch_embeddings.py --mode both --batch-size 8
"""

import argparse
import os
import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.io
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from constants import (  # noqa: E402
    CONTEXT_SIZE_SECONDS,
    FG_CONTEXT_SIZE_SECONDS,
    FG_WINDOW_SIZE_SECONDS,
    LABELED_DIR,
    WINDOW_SIZE_SECONDS,
)
from labelled.training_data import (  # noqa: E402
    create_fg_key,
    create_window_key,
    create_windowed_features_from_raw,
    fg_slice_bounds,
    prepare_chronos_input,
    resolve_mat_path,
)
from log_utils import tprint  # noqa: E402

# 960 bins / patch size 16. Heart-rate 768 joined with SpO2 768.
ROW_SHAPE = (60, 1536)
PATCHES_BEFORE_JOIN = (2, 60, 768)
N_BINS = 960
CHECKPOINT_EVERY = 500
ROSTER_PATH = LABELED_DIR / "sampled_windows_all_thresholds.pkl"
OUTPUT_DIR = LABELED_DIR / "patch_embeddings"

MODE_SEASONAL = "seasonal"
MODE_FINE_GRAINED = "fine_grained"


def unique_windows(path):
    """One row per 80h window. The roster repeats each window once per threshold."""
    roster = pd.read_pickle(path)
    windows = roster.drop_duplicates(["mat_file", "window_start", "window_end"])
    return windows.sort_values(["baby_id", "window_start", "window_end"]).reset_index(drop=True)


def embedding_tasks(windows, mode):
    """(key, mat_file, load_start, context_seconds, bin_width) in write order.

    Fine-grained keys add the slice bounds. The slice draw is seeded by the
    80h key inside fg_slice_bounds, so a rerun builds the same list.
    """
    tasks = []
    for row in windows.itertuples(index=False):
        if mode == MODE_SEASONAL:
            tasks.append((
                create_window_key(row.mat_file, row.window_start, row.window_end),
                row.mat_file,
                int(row.window_start),
                CONTEXT_SIZE_SECONDS,
                WINDOW_SIZE_SECONDS,
            ))
            continue
        for fg_start, fg_end in fg_slice_bounds(row.mat_file, row.window_start, row.window_end):
            tasks.append((
                create_fg_key(row.mat_file, row.window_start, row.window_end, fg_start, fg_end),
                row.mat_file,
                int(fg_start),
                FG_CONTEXT_SIZE_SECONDS,
                FG_WINDOW_SIZE_SECONDS,
            ))
    return tasks


def load_index(path):
    """Return {key: row}. Missing file means nothing has been written yet."""
    if not path.exists():
        return {}
    with open(path, "rb") as f:
        index = pickle.load(f)
    rows = set(index.values())
    if rows != set(range(len(index))):
        raise RuntimeError(f"{path} rows are not 0..{len(index) - 1}. Refusing to append.")
    return index


def save_index(index, path):
    """Replace the index file. A crash mid-write must not leave a partial pickle."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "wb") as f:
        pickle.dump(index, f, protocol=pickle.HIGHEST_PROTOCOL)
    os.replace(tmp, path)


def close_array(array):
    """Flush and close so the written rows are on disk before the process exits."""
    array.flush()
    mapped = getattr(array, "_mmap", None)
    if mapped is not None:
        mapped.close()


def open_array(path, n_rows):
    """Memmap of shape (n_rows, 60, 1536). Create it, or reopen the same shape.

    n_rows is the task count, not the success count. Failed windows leave a
    zero tail that the index does not point at. Recreating a different shape
    would shift every row, so a shape mismatch stops the run.
    """
    shape = (n_rows, *ROW_SHAPE)
    if path.exists():
        array = np.load(path, mmap_mode="r+")
        if array.shape != shape or array.dtype != np.float16:
            raise RuntimeError(
                f"{path} is {array.dtype} {array.shape}, expected float16 {shape}. "
                "Delete this memmap and its index together before rerunning."
            )
        return array
    path.parent.mkdir(parents=True, exist_ok=True)
    return np.lib.format.open_memmap(path, mode="w+", dtype=np.float16, shape=shape)


def load_baby_vitals(mat_file):
    """HR, SpO2, and timestamps for one baby. Copied so the .mat can be freed."""
    mat_data = scipy.io.loadmat(str(resolve_mat_path(mat_file)))
    return {
        "hr": np.array(mat_data["vdata"][:, 0], copy=True),
        "spo2": np.array(mat_data["vdata"][:, 2], copy=True),
        "timestamps": np.array(mat_data["vt"].flatten(), copy=True),
    }


def features_from_vitals(vitals, start_time, context_size, bin_width):
    """Same half-open cut as extract_raw_timeseries, without reading the file again."""
    timestamps = vitals["timestamps"]
    hr = vitals["hr"]
    spo2 = vitals["spo2"]
    end_time = start_time + context_size
    keep = (timestamps >= start_time) & (timestamps < end_time) & ~np.isnan(hr) & ~np.isnan(spo2)
    if not np.any(keep):
        return None
    raw = {
        "timestamps": timestamps[keep],
        "hr_raw": hr[keep],
        "spo2_raw": spo2[keep],
        "start_time": start_time,
        "context_size": context_size,
    }
    return create_windowed_features_from_raw(raw, bin_width)


def rows_from_embeddings(embeddings, n_expected):
    """Each embedding is (2, 62, 768). Drop [REG] and the future patch, then join channels."""
    if len(embeddings) != n_expected:
        raise ValueError(f"expected {n_expected} embeddings, got {len(embeddings)}")
    rows = []
    for emb in embeddings:
        patches = emb[:, :-2, :].float()
        if tuple(patches.shape) != PATCHES_BEFORE_JOIN:
            raise ValueError(f"expected {PATCHES_BEFORE_JOIN} patches, got {tuple(patches.shape)}")
        row = torch.cat([patches[0], patches[1]], dim=-1).numpy().astype(np.float16)
        if row.shape != ROW_SHAPE:
            raise ValueError(f"expected row {ROW_SHAPE}, got {row.shape}")
        rows.append(row)
    return rows


def embed_windows(series, pipeline):
    """Embed B windows in one call. prepare_chronos_input is (2, 1, 960); permute makes (1, 2, 960)."""
    tensors = []
    for hr_windows, spo2_windows in series:
        if len(hr_windows) != N_BINS or len(spo2_windows) != N_BINS:
            raise ValueError(
                f"expected {N_BINS} bins, got HR {len(hr_windows)} SpO2 {len(spo2_windows)}"
            )
        tensors.append(prepare_chronos_input(hr_windows, spo2_windows).permute(1, 0, 2))
    embeddings, _ = pipeline.embed(torch.cat(tensors, dim=0))
    return rows_from_embeddings(embeddings, len(series))


def export_mode(mode, windows, pipeline, batch_size):
    """Embed one mode. One .mat stays loaded per baby. Chronos sees batch_size windows at a time."""
    array_path = OUTPUT_DIR / f"{mode}.npy"
    index_path = OUTPUT_DIR / f"{mode}_index.pkl"
    tasks = embedding_tasks(windows, mode)
    index = load_index(index_path)
    if len(index) > len(tasks):
        raise RuntimeError(f"{index_path} has {len(index)} rows but this roster has {len(tasks)} tasks")

    if index and not array_path.exists():
        raise RuntimeError(f"{index_path} exists but {array_path} is missing")

    array = open_array(array_path, len(tasks))
    pending = sum(key not in index for key, *_ in tasks)
    tprint(
        f"{mode}: {len(tasks)} tasks, {len(index)} done, {pending} to embed, "
        f"batch size {batch_size}"
    )
    if pending == 0:
        close_array(array)
        return
    if pipeline is None:
        raise RuntimeError(f"{mode} has {pending} rows left but Chronos was not loaded")

    failed = 0
    new_since_save = 0
    cached_mat = None
    cached_vitals = None
    batch = []

    def checkpoint(n_seen):
        nonlocal new_since_save
        if new_since_save < CHECKPOINT_EVERY:
            return
        array.flush()
        save_index(index, index_path)
        tprint(f"  saved index at {len(index)} rows ({n_seen}/{len(tasks)} tasks)")
        new_since_save = 0

    def store_batch(n_seen):
        nonlocal failed, new_since_save
        if not batch:
            return
        series = [(hr, spo2) for _key, hr, spo2 in batch]
        try:
            rows = embed_windows(series, pipeline)
        except Exception as e:
            # One bad window should not drop the rest of the batch.
            print(e)
            rows = []
            for key, hr, spo2 in batch:
                try:
                    rows.append((key, embed_windows([(hr, spo2)], pipeline)[0]))
                except Exception as one_e:
                    print(one_e)
                    failed += 1
            for key, row in rows:
                row_id = len(index)
                array[row_id] = row
                index[key] = row_id
                new_since_save += 1
            batch.clear()
            checkpoint(n_seen)
            return
        for (key, _hr, _spo2), row in zip(batch, rows):
            # len(index) is the next dense row. A crash before the index rewrite
            # overwrites these rows on the next run instead of leaving a hole.
            row_id = len(index)
            array[row_id] = row
            index[key] = row_id
            new_since_save += 1
        batch.clear()
        checkpoint(n_seen)

    for n_seen, (key, mat_file, load_start, context_size, bin_width) in enumerate(tasks, start=1):
        if key not in index:
            if mat_file != cached_mat:
                # Tasks are sorted by baby, so the previous file can be dropped.
                try:
                    cached_vitals = load_baby_vitals(mat_file)
                except Exception as e:
                    print(e)
                    cached_vitals = None
                cached_mat = mat_file
            if cached_vitals is None:
                failed += 1
            else:
                try:
                    features = features_from_vitals(
                        cached_vitals, load_start, context_size, bin_width
                    )
                except Exception as e:
                    print(e)
                    features = None
                if features is None:
                    failed += 1
                else:
                    batch.append((key, features[0], features[1]))
                    if len(batch) >= batch_size:
                        store_batch(n_seen)
        if n_seen == len(tasks):
            store_batch(n_seen)
        if n_seen % 100 == 0 or n_seen == len(tasks):
            tprint(f"  {n_seen}/{len(tasks)} | stored {len(index)}, failed {failed}")

    array.flush()
    save_index(index, index_path)
    close_array(array)
    tprint(f"{mode} done: {len(index)} rows, {failed} empty intervals")


def load_pipeline():
    """Same Chronos-2 load as the training cache. Imported here so --help stays light."""
    from chronos import Chronos2Pipeline

    tprint("loading amazon/chronos-2 on cuda")
    return Chronos2Pipeline.from_pretrained(
        "amazon/chronos-2",
        device_map="cuda",
        dtype=torch.bfloat16,
    )


def main():
    parser = argparse.ArgumentParser(description="Write labelled Chronos patch memmaps.")
    parser.add_argument("--mode", choices=[MODE_SEASONAL, MODE_FINE_GRAINED, "both"], required=True)
    # 8 windows is 16 variates. The submit file asks for 5GB, so the default stays small.
    parser.add_argument("--batch-size", type=int, default=8)
    args = parser.parse_args()
    if args.batch_size < 1:
        raise ValueError("--batch-size must be at least 1")

    if not ROSTER_PATH.exists():
        raise FileNotFoundError(ROSTER_PATH)

    windows = unique_windows(ROSTER_PATH)
    tprint(f"{len(windows)} unique windows from {ROSTER_PATH.name}")
    modes = [MODE_SEASONAL, MODE_FINE_GRAINED] if args.mode == "both" else [args.mode]

    needs_model = False
    for mode in modes:
        index = load_index(OUTPUT_DIR / f"{mode}_index.pkl")
        pending = sum(key not in index for key, *_ in embedding_tasks(windows, mode))
        needs_model = needs_model or pending > 0

    pipeline = load_pipeline() if needs_model else None
    for mode in modes:
        export_mode(mode, windows, pipeline, args.batch_size)


if __name__ == "__main__":
    main()
