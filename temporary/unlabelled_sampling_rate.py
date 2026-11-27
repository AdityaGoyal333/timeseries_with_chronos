#!/usr/bin/env python3
"""Sampling interval of the unlabelled vitals, one number per child.

Reads each site tar (or data/download/site_i if that folder already has
parquet files). age_us is microseconds.

A 300-second bin is kept when it has at least 25 rows and at least one
successive gap that is > 0 and <= 5 seconds (the 0.2 Hz minimum rate).
The bin value is the median of those gaps. The child value is the median
of that child's bin values. Children with no kept bin are left out.

For each site, print the mean, median, min, max, and percentiles 1..100
of the child values, in seconds.

Run from the repo root:
  python temporary/unlabelled_sampling_rate.py
"""

import io
import tarfile
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[1]
DOWNLOAD = REPO / "data" / "download"
STAGING = Path("/staging/a/agoyal33")
SITES = ("site_1", "site_2", "site_3", "site_4")

BIN_US = 300 * 1_000_000
MIN_ROWS = 25
# 0.2 Hz is one sample every 5 seconds. Longer gaps are holes, not the rate.
MAX_GAP_US = 5 * 1_000_000
US_PER_SECOND = 1_000_000


def child_interval_us(age_us):
    """Median of this child's kept-bin median gaps, or None."""
    age = np.sort(np.asarray(age_us, dtype=np.int64))
    if age.size < MIN_ROWS:
        return None

    bin_id = (age - age[0]) // BIN_US
    cuts = np.flatnonzero(np.diff(bin_id)) + 1
    starts = np.concatenate(([0], cuts))
    ends = np.concatenate((cuts, [age.size]))

    bin_medians = []
    for start, end in zip(starts, ends):
        if end - start < MIN_ROWS:
            continue
        gaps = np.diff(age[start:end])
        gaps = gaps[(gaps > 0) & (gaps <= MAX_GAP_US)]
        if gaps.size == 0:
            continue
        bin_medians.append(float(np.median(gaps)))

    if not bin_medians:
        return None
    return float(np.median(bin_medians))


def intervals_from_frame(df):
    """One child interval from a vitals frame, or None."""
    if "age_us" not in df.columns or df.empty:
        return None
    age = pd.to_numeric(df["age_us"], errors="coerce").dropna().to_numpy()
    return child_interval_us(age)


def read_age(source, name):
    """age_us column, or None when the parquet file cannot be read."""
    try:
        return pd.read_parquet(source, columns=["age_us"])
    except Exception as exc:
        print(f"  skip unreadable parquet ({name}): {exc}", flush=True)
        return None


def iter_parquet_frames(site):
    """Yield (name, frame) per child. Prefer an unpacked site folder."""
    folder = DOWNLOAD / site
    files = sorted(folder.glob("*.parquet")) if folder.is_dir() else []
    if files:
        for path in files:
            frame = read_age(path, path.name)
            if frame is not None:
                yield path.name, frame
        return

    tar_path = STAGING / f"vitals_{site}_unlabelled.tar"
    if not tar_path.is_file():
        raise FileNotFoundError(f"No parquet folder {folder} and no tar {tar_path}")

    with tarfile.open(tar_path, "r:") as archive:
        for member in archive:
            if not member.isfile() or not member.name.endswith(".parquet"):
                continue
            raw = archive.extractfile(member).read()
            frame = read_age(io.BytesIO(raw), Path(member.name).name)
            if frame is not None:
                yield Path(member.name).name, frame


def summarize(site):
    """Child intervals for one site, in seconds, plus how many files were read."""
    seconds = []
    n_files = 0
    for _name, df in iter_parquet_frames(site):
        n_files += 1
        interval = intervals_from_frame(df)
        if interval is not None:
            seconds.append(interval / US_PER_SECOND)
        if n_files % 200 == 0:
            print(f"  {site}: {n_files} files, {len(seconds)} children kept", flush=True)
    return np.asarray(seconds, dtype=np.float64), n_files


def print_site(site, seconds, n_files):
    print(f"\n{site}  files={n_files}  children={seconds.size}")
    if seconds.size == 0:
        print("  no child had a kept bin")
        return
    percentiles = np.percentile(seconds, np.arange(1, 101))
    print(
        f"  mean={seconds.mean():.4f}s  median={np.median(seconds):.4f}s  "
        f"min={seconds.min():.4f}s  max={seconds.max():.4f}s"
    )
    print("  percentiles (seconds), 1 through 100:")
    for start in range(0, 100, 10):
        chunk = "  ".join(
            f"p{p:02d}={percentiles[p - 1]:.4f}" for p in range(start + 1, start + 11)
        )
        print(f"  {chunk}")


def main():
    print("Child value = median of 300s-bin median gaps (<= 5s, bin has >= 25 rows)")
    print("Reported numbers are those child values, in seconds.")
    for site in SITES:
        print(f"\nReading {site}...", flush=True)
        seconds, n_files = summarize(site)
        print_site(site, seconds, n_files)


if __name__ == "__main__":
    main()
