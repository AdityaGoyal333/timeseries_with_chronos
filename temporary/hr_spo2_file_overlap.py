#!/usr/bin/env python3
"""Temporary: HR/SpO2 overlap between labeled .mat files and unlabeled site parquets.

Three checks
------------
1) Recording identity: SHA-1 of the first N valid (HR, SpO2) pairs in time order.
   Shared hashes mean the same series prefix, not just similar stats.
2) KS on a per-file subsample. Similar vitals ranges are common across sites.
3) KL on histograms of every finite sample (1 bpm HR, 1% SpO2). A distance
   between pools, not a file match. Both directions are reported.

Usage (from repo root)
----------------------
  python chtc_scripts/hr_spo2_file_overlap.py
  python chtc_scripts/hr_spo2_file_overlap.py --max-files 0
"""

from __future__ import annotations

import argparse
import hashlib
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.io
from scipy import stats

REPO = Path(__file__).resolve().parents[1]
LABELED_VITALS = REPO / "data" / "download" / "Vitals"
UNLABELED_ROOT = REPO / "data" / "download"
SITES = ("site_1", "site_2", "site_3", "site_4")

# Fixed grids so every file's counts land in the same bins before they are summed.
HR_LO, HR_HI = 0, 300          # 1 bpm
SPO2_LO, SPO2_HI = 0, 100      # 1 percent
HR_BINS = HR_HI - HR_LO + 1
SPO2_BINS = SPO2_HI - SPO2_LO + 1


def finite_pairs(hr, spo2):
    """Keep rows where both channels are finite. Order is file order (time)."""
    hr = np.asarray(hr, dtype=np.float64).ravel()
    spo2 = np.asarray(spo2, dtype=np.float64).ravel()
    ok = np.isfinite(hr) & np.isfinite(spo2)
    return hr[ok], spo2[ok]


def _round_pairs(hr, spo2):
    """Fingerprint scale is finer than the KL bins: 0.1 bpm HR, 1% SpO2."""
    return np.column_stack([np.round(hr, 1), np.round(spo2, 0)]).astype(np.float32)


def fingerprint(hr, spo2, fingerprint_len):
    """SHA-1 of the first N pairs. A shorter file is hashed in full."""
    n = min(fingerprint_len, hr.size)
    pair_bytes = _round_pairs(hr[:n], spo2[:n]).tobytes()
    return hashlib.sha1(pair_bytes).hexdigest()


def subsample(hr, spo2, sample_n, rng):
    """Random rows for KS only. KL uses the full series via bin_counts."""
    take = min(sample_n, hr.size)
    idx = rng.choice(hr.size, size=take, replace=False)
    return hr[idx], spo2[idx]


def bin_counts(values, lo, hi):
    """1-unit histogram. Values outside [lo, hi] clip into the edge bin so none are dropped."""
    idx = np.clip(np.rint(values), lo, hi).astype(np.int32) - lo
    return np.bincount(idx, minlength=hi - lo + 1).astype(np.float64)


def kl_divergence(p_counts, q_counts):
    """KL(p || q) in nats. Add-one smoothing: a zero bin would otherwise make this infinite."""
    p = p_counts + 1.0
    q = q_counts + 1.0
    p /= p.sum()
    q /= q.sum()
    return float(np.sum(p * np.log(p / q)))


def load_mat(path):
    """Labeled vitals: HR col 0, SpO2 col 2."""
    mat = scipy.io.loadmat(path, variable_names=("vdata",))
    v = mat["vdata"]
    return v[:, 0], v[:, 2]


def load_parquet(path):
    """Unlabeled site parquet: HR, SPO2 columns."""
    df = pd.read_parquet(path, columns=["HR", "SPO2"])
    return df["HR"].to_numpy(), df["SPO2"].to_numpy()


def collect(files, loader, group, fingerprint_len, sample_n, rng):
    """Per file: prefix hash, KS subsample, and full-series histogram counts."""
    rows = []
    hr_hist = np.zeros(HR_BINS, dtype=np.float64)
    spo2_hist = np.zeros(SPO2_BINS, dtype=np.float64)
    for path in files:
        try:
            hr, spo2 = finite_pairs(*loader(path))
        except Exception as exc:
            print(f"  skip {path.name}: {exc}")
            continue
        if hr.size == 0:
            continue
        hr_s, spo2_s = subsample(hr, spo2, sample_n, rng)
        rows.append(
            {
                "group": group,
                "file": path.name,
                "digest": fingerprint(hr, spo2, fingerprint_len),
                "hr": hr_s,
                "spo2": spo2_s,
            }
        )
        hr_hist += bin_counts(hr, HR_LO, HR_HI)
        spo2_hist += bin_counts(spo2, SPO2_LO, SPO2_HI)
    return {"rows": rows, "hr_hist": hr_hist, "spo2_hist": spo2_hist}


def pick_files(directory, pattern, max_files, rng):
    """List matching files; optionally subsample. max_files=0 keeps all."""
    files = sorted(directory.glob(pattern))
    if max_files and len(files) > max_files:
        files = list(rng.choice(files, size=max_files, replace=False))
    return files


def ks_pair(a, b):
    """Two-sample KS; nan if either side is too small."""
    if a is None or b is None or len(a) < 20 or len(b) < 20:
        return np.nan, np.nan
    res = stats.ks_2samp(a, b)
    return float(res.statistic), float(res.pvalue)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--max-files", type=int, default=150, help="Cap files per group; 0 = all.")
    p.add_argument("--fingerprint-len", type=int, default=5000, help="Prefix length hashed per file.")
    p.add_argument("--sample-n", type=int, default=4000, help="Values drawn per file for KS.")
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()
    rng = np.random.default_rng(args.seed)

    groups = {}
    print(f"Labeled mats: {LABELED_VITALS}")
    if not LABELED_VITALS.is_dir():
        raise SystemExit(f"Missing labeled vitals dir: {LABELED_VITALS}")
    groups["labeled"] = collect(
        pick_files(LABELED_VITALS, "NICU_*_vitals.mat", args.max_files, rng),
        load_mat,
        "labeled",
        args.fingerprint_len,
        args.sample_n,
        rng,
    )
    print(f"  n={len(groups['labeled']['rows'])}")

    for site in SITES:
        d = UNLABELED_ROOT / site
        if not d.is_dir():
            print(f"Missing {d}, skip")
            continue
        print(f"{site}: {d}")
        groups[site] = collect(
            pick_files(d, "*.parquet", args.max_files, rng),
            load_parquet,
            site,
            args.fingerprint_len,
            args.sample_n,
            rng,
        )
        print(f"  n={len(groups[site]['rows'])}")

    # --- 1) exact fingerprint collisions across groups ---
    digest_to_files = defaultdict(list)
    for g, group in groups.items():
        for r in group["rows"]:
            digest_to_files[r["digest"]].append((g, r["file"]))

    cross = {
        k: v
        for k, v in digest_to_files.items()
        if len({g for g, _ in v}) > 1
    }
    print(f"\n=== Recording identity (shared first-{args.fingerprint_len} HR/SpO2 fingerprint) ===")
    print(f"cross-group colliding hashes: {len(cross)}")
    for digest, hits in cross.items():
        print(f"  {digest}  {hits}")

    # --- 2) pooled KS: labeled vs each site (distribution, not identity) ---
    print("\n=== Distribution KS (pooled subsample; NOT file identity) ===")
    lab_rows = groups["labeled"]["rows"]
    lab_hr = np.concatenate([r["hr"] for r in lab_rows]) if lab_rows else None
    lab_spo2 = np.concatenate([r["spo2"] for r in lab_rows]) if lab_rows else None
    print(f"{'group':12s}  {'KS_HR':>8s} {'p_HR':>10s}  {'KS_SpO2':>8s} {'p_SpO2':>10s}")
    for g, group in groups.items():
        if g == "labeled" or not group["rows"]:
            continue
        hr = np.concatenate([r["hr"] for r in group["rows"]])
        spo2 = np.concatenate([r["spo2"] for r in group["rows"]])
        ks_h, p_h = ks_pair(lab_hr, hr)
        ks_s, p_s = ks_pair(lab_spo2, spo2)
        print(f"{g:12s}  {ks_h:8.3f} {p_h:10.2e}  {ks_s:8.3f} {p_s:10.2e}")

    # KL is asymmetric. lab||site is large when labeled mass sits where the site has little.
    print("\n=== KL nats (all samples, 1 bpm HR / 1% SpO2, add-one; NOT file identity) ===")
    print(f"{'group':12s}  {'HR lab||site':>12s} {'HR site||lab':>12s}  {'SpO2 lab||site':>14s} {'SpO2 site||lab':>14s}")
    lab_hr_hist = groups["labeled"]["hr_hist"]
    lab_spo2_hist = groups["labeled"]["spo2_hist"]
    for g, group in groups.items():
        if g == "labeled" or not group["rows"]:
            continue
        print(
            f"{g:12s}  "
            f"{kl_divergence(lab_hr_hist, group['hr_hist']):12.4f} "
            f"{kl_divergence(group['hr_hist'], lab_hr_hist):12.4f}  "
            f"{kl_divergence(lab_spo2_hist, group['spo2_hist']):14.4f} "
            f"{kl_divergence(group['spo2_hist'], lab_spo2_hist):14.4f}"
        )


if __name__ == "__main__":
    main()
