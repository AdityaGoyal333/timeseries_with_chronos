#!/usr/bin/env python3
"""L2 length and L2 distance for Chronos embedding caches.

Reads data/labelled and data/unlabelled/site_*/embeddings_global*.pkl.
Does not train or modify the caches.

For each cache it reports the L2 length of every stored vector.
For each site it then compares that site to labelled data:
  - L2 distance between the two mean vectors
  - L2 distance over a fixed sample of vector pairs
The same pair sample is repeated after each vector is scaled to length 1,
which is what the classifier does before the MLP.

Run from the repo root:
  python temporary/l2_distance.py
"""

import pickle
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
DATA = REPO / "data"
SITES = ("site_1", "site_2", "site_3", "site_4")
CACHES = {
    "seasonal": "embeddings_global.pkl",
    "fine_grained": "embeddings_global_fine_grained.pkl",
}
# Fixed sample so a rerun prints the same pair distances.
PAIR_SAMPLE = 2000
SEED = 0


def cache_path(group, filename):
    """group is 'labelled' or a site name."""
    if group == "labelled":
        return DATA / "labelled" / filename
    return DATA / "unlabelled" / group / filename


def load_matrix(path):
    """Stack one {key: vector} cache into an N×D float32 matrix."""
    with path.open("rb") as f:
        cache = pickle.load(f)
    rows = [np.asarray(v, dtype=np.float32).ravel() for v in cache.values()]
    return np.stack(rows)


def unit_rows(mat):
    """Each row divided by its L2 length. Matches train_classifier._stack_emb."""
    length = np.linalg.norm(mat, axis=1)
    return mat / np.clip(length[:, None], 1e-8, None)


def summarize_lengths(length):
    qs = np.percentile(length, [0, 25, 50, 75, 100])
    return {
        "n": int(length.size),
        "mean": float(length.mean()),
        "min": float(qs[0]),
        "p25": float(qs[1]),
        "median": float(qs[2]),
        "p75": float(qs[3]),
        "max": float(qs[4]),
    }


def sample_rows(mat, n, rng):
    """n rows, or the whole matrix when it is smaller than n."""
    take = min(n, len(mat))
    pick = rng.choice(len(mat), size=take, replace=False)
    return mat[pick]


def pairwise_l2(left, right):
    """L2 distance for every row of left against every row of right.

    ||a-b||^2 = ||a||^2 + ||b||^2 - 2 a·b. One matrix multiply, no Python loop.
    """
    left_sq = np.sum(left * left, axis=1)
    right_sq = np.sum(right * right, axis=1)
    dots = left @ right.T
    sq = left_sq[:, None] + right_sq[None, :] - 2.0 * dots
    return np.sqrt(np.maximum(sq, 0.0))


def summarize_distances(dist):
    flat = np.asarray(dist, dtype=np.float64).ravel()
    qs = np.percentile(flat, [10, 50, 90])
    return {
        "n_pairs": int(flat.size),
        "mean": float(flat.mean()),
        "p10": float(qs[0]),
        "median": float(qs[1]),
        "p90": float(qs[2]),
    }


def print_lengths(name, stats):
    print(
        f"  {name:16s}  n={stats['n']:6d}  "
        f"mean={stats['mean']:.3f}  min={stats['min']:.3f}  "
        f"p25={stats['p25']:.3f}  median={stats['median']:.3f}  "
        f"p75={stats['p75']:.3f}  max={stats['max']:.3f}"
    )


def print_distances(title, stats):
    print(
        f"  {title:28s}  pairs={stats['n_pairs']:8d}  "
        f"mean={stats['mean']:.3f}  p10={stats['p10']:.3f}  "
        f"median={stats['median']:.3f}  p90={stats['p90']:.3f}"
    )


def analyze_mode(mode, filename):
    """Lengths for every cache, then labelled-vs-site distances for this mode."""
    print(f"\n{'=' * 88}")
    print(f"{mode}  ({filename})")
    print(f"{'=' * 88}")

    labelled_path = cache_path("labelled", filename)
    labelled = load_matrix(labelled_path)
    print("\nL2 length of each stored vector (before the classifier scales it to 1)")
    print_lengths("labelled", summarize_lengths(np.linalg.norm(labelled, axis=1)))

    sites = {}
    for site in SITES:
        path = cache_path(site, filename)
        if not path.exists():
            print(f"  {site:16s}  missing {path}")
            continue
        sites[site] = load_matrix(path)
        print_lengths(site, summarize_lengths(np.linalg.norm(sites[site], axis=1)))

    rng = np.random.default_rng(SEED)
    labelled_sample = sample_rows(labelled, PAIR_SAMPLE, rng)
    within = pairwise_l2(labelled_sample, labelled_sample)
    # The zero diagonal is a vector compared with itself. Drop it.
    within = within[~np.eye(len(labelled_sample), dtype=bool)]

    print("\nL2 distance between mean vectors, and between a sample of pairs")
    print(f"  pair sample: {len(labelled_sample)} labelled vectors, seed {SEED}")
    print_distances("labelled vs labelled", summarize_distances(within))

    labelled_mean = labelled.mean(axis=0)
    labelled_unit = unit_rows(labelled)
    labelled_unit_mean = labelled_unit.mean(axis=0)
    labelled_unit_sample = unit_rows(labelled_sample)
    within_unit = pairwise_l2(labelled_unit_sample, labelled_unit_sample)
    within_unit = within_unit[~np.eye(len(labelled_unit_sample), dtype=bool)]
    print_distances("labelled vs labelled (unit)", summarize_distances(within_unit))

    for site, mat in sites.items():
        mean_l2 = float(np.linalg.norm(labelled_mean - mat.mean(axis=0)))
        site_sample = sample_rows(mat, PAIR_SAMPLE, rng)
        between = summarize_distances(pairwise_l2(labelled_sample, site_sample))
        unit = unit_rows(mat)
        mean_unit = float(np.linalg.norm(labelled_unit_mean - unit.mean(axis=0)))
        between_unit = summarize_distances(
            pairwise_l2(labelled_unit_sample, unit_rows(site_sample))
        )
        print(f"\n  {site}")
        print(f"    mean-vector L2 (raw)  = {mean_l2:.3f}")
        print(f"    mean-vector L2 (unit) = {mean_unit:.3f}")
        print_distances("labelled vs site", between)
        print_distances("labelled vs site (unit)", between_unit)

    # Free this mode's matrices before the next cache is loaded.
    del labelled, sites


def main():
    print(f"Repo: {REPO}")
    for mode, filename in CACHES.items():
        path = cache_path("labelled", filename)
        if not path.exists():
            print(f"\nSkipping {mode}: missing {path}")
            continue
        analyze_mode(mode, filename)


if __name__ == "__main__":
    main()
