#!/usr/bin/env python3
"""Re-embed a few labelled seasonal windows and print how many vectors Chronos returns.

The cache stores one vector per window: the last HR encoder token concatenated
with the last SpO2 token. embed() itself returns a vector for every input patch,
plus the [REG] token and a masked output patch.

Takes the first windows in data/labelled/embeddings_global.pkl whose .mat file
is present. Does not write the cache.

Run from the repo root, after vitals are under data/download/Vitals:
  python temporary/count_chronos_embeddings.py --n 3
"""

import argparse
import sys
from pathlib import Path

import torch
from chronos import Chronos2Pipeline

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "experiment_files"))

from constants import BINNING_SEASONAL, LABELED_DIR  # noqa: E402
from labelled.training_data import (  # noqa: E402
    baby_id_from_window_key,
    cache_paths,
    create_windowed_features,
    embed_slice,
    load_embeddings_cache,
    prepare_chronos_input,
    resolve_mat_path,
)


def _parse_seasonal_key(key):
    """baby_start_end -> (baby id, start, end). The last two fields are the bounds."""
    baby = baby_id_from_window_key(key, BINNING_SEASONAL)
    start_s, end_s = key.rsplit("_", 2)[-2:]
    return baby, int(start_s), int(end_s)


def main():
    parser = argparse.ArgumentParser(description="Count Chronos-2 embeddings for a few cached windows")
    parser.add_argument("--n", type=int, default=3, help="How many windows to re-embed")
    args = parser.parse_args()

    cache_path = cache_paths(BINNING_SEASONAL, LABELED_DIR)[0]
    cache = load_embeddings_cache(cache_path)
    print(f"cache {cache_path} entries={len(cache)}", flush=True)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"loading amazon/chronos-2 on {device}", flush=True)
    pipeline = Chronos2Pipeline.from_pretrained(
        "amazon/chronos-2",
        device_map="cuda" if device == "cuda" else "cpu",
        dtype=torch.bfloat16,
    )

    done = 0
    for key, stored in cache.items():
        if done >= args.n:
            break
        # Cache key is baby_start_end. The file on disk is baby.mat, not the whole key.
        baby, start, end = _parse_seasonal_key(key)
        mat_path = resolve_mat_path(baby)
        if not mat_path.is_file():
            continue
        load_start, context_size, bin_width = embed_slice(BINNING_SEASONAL, start, end)
        bins = create_windowed_features(str(mat_path), load_start, context_size, bin_width)
        if bins is None:
            print(f"skip {key}: no paired HR/SpO2 in the window", flush=True)
            continue

        hr, spo2 = bins
        chronos_input = prepare_chronos_input(hr, spo2)
        with torch.no_grad():
            embeddings, _loc_scale = pipeline.embed(chronos_input)

        # embeddings[0] is HR, embeddings[1] is SpO2.
        # Each tensor is (n_variates, num_patches + 2, d_model).
        hr_emb = embeddings[0]
        spo2_emb = embeddings[1]
        print(
            f"\nkey={key}\n"
            f"  input bins: HR={len(hr)} SpO2={len(spo2)}\n"
            f"  stored cache vector length={len(stored)} (last HR token + last SpO2 token)\n"
            f"  Chronos HR shape={tuple(hr_emb.shape)} -> {hr_emb.shape[-2]} embeddings\n"
            f"  Chronos SpO2 shape={tuple(spo2_emb.shape)} -> {spo2_emb.shape[-2]} embeddings",
            flush=True,
        )
        done += 1

    if done == 0:
        raise SystemExit(f"No .mat files found under {resolve_mat_path('x').parent}")
    print(f"\nre-embedded {done} window(s)", flush=True)


if __name__ == "__main__":
    main()
