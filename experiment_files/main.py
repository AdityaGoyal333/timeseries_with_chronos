"""CLI orchestrator: `train` (Steps 1–3) or `classify` (Steps 4–5).

Pipeline role
-------------
Wires window_metadata → sampling → Chronos caches → label join → MLP.
Does not implement those steps; it chooses which ones to run.

Commands
--------
  train --source labeled|site_1|site_2|site_3|site_4 --mode seasonal|fine_grained
        [--windows uniform|hitrate]
      Each run scans recordings and appends candidates that are not already in
      that mode's metadata file. uniform writes window_metadata.pkl. hitrate
      writes window_metadata_threshold.pkl and does not touch the uniform file.
      The whole metadata file is then sampled, and unseen windows are appended
      to the shared windows_to_embed.pkl and sampled_windows_all_thresholds.pkl.
      Embeddings are generated only for keys missing from that mode's cache.
      site_* is unlabeled (one dataset per site). Death-proximity labels are
      0 (survivors) or NaN (died); classify fills NaN later.
  classify --head singular --mode …
      Join Step 2 labels to cache(s), train MLP. Default train+eval = labeled.
      --sites site_i … adds unlabeled to train. --no-labeled requires --sites
      (eval stays labeled). Concat ignores --mode.
      --multi-threshold trains ONE MLP for all THRESHOLDS_DAYS (one-hot
      threshold code appended to each embedding). Labelled only.
      Labelled runs sweep --alpha x --gamma x --lr x --l2 x --hidden on train
      babies for --hp-epochs, refit the winner on train+val for --train-epochs,
      and score the remaining folds once. Folds are baby groups.
      --hidden is required there. One value is 2056,1290,34. A space starts the
      next architecture. Site and unlabeled jobs do not take --hidden.

Outputs (via callees; paths from repo root via __file__, not cwd)
--------------------------------------------------------
  data/labeled/window_metadata.pkl, windows_to_embed.pkl, sampled_windows_all_thresholds.pkl
  data/labeled/window_metadata_threshold.pkl  (train --windows hitrate only)
  data/labeled/embeddings_global[_fine_grained].pkl
  data/unlabeled/site_i/window_metadata.pkl, windows_to_embed.pkl, sampled_windows_all_thresholds.pkl
  data/unlabeled/site_i/embeddings_global[_fine_grained].pkl
  results/labels_{N}d[_fine_grained|_concat].pkl
  results/results_{N}d_{focal|ce}[_fine_grained|_concat][_lab|_unlab_site_i].pkl
  results/training_curves_{N}d_{focal|ce}[_fine_grained|_concat][_lab|_unlab_site_i]
  results/results_{N}d_{focal|ce}[_fine_grained|_concat]_multi.pkl      (--multi-threshold)
  results/training_curves_{focal|ce}[_fine_grained|_concat]_multi/{N}d  (--multi-threshold)
"""

import argparse
import os
import pickle as pl
from pathlib import Path

import pandas as pd

from labelled.sampling import (
    LABEL_KEY_COLUMNS,
    WINDOW_KEY_COLUMNS,
    append_missing_rows,
    sample_and_label_all_thresholds,
)
from labelled.training_data import (
    ensure_embeddings_for_windows,
    output_suffix,
    prepare_concat_training_data_for_threshold,
    prepare_training_data_for_threshold,
)
from labelled.window_metadata import generate_all_window_metadata
from unlabelled.sampling_unlabeled import sample_and_label_all_thresholds as sample_and_label_unlabeled
from unlabelled.training_unlabeled import ensure_embeddings_for_windows as ensure_embeddings_unlabeled
from unlabelled.window_metadata_unlabeled import generate_all_window_metadata as generate_all_window_metadata_unlabeled
from train_classifier import train_and_save_results, train_and_save_results_multi_threshold
from constants import (
    BINNING_CHOICES,
    HEAD_CHOICES,
    HEAD_CONCAT,
    HEAD_SINGULAR,
    LABELED_DIR,
    NICU_LATE_WINDOW_BIAS,
    NICU_LATE_WINDOW_BIAS_THRESHOLD,
    NUM_SAMPLE_WINDOWS_NICU,
    NUM_SAMPLE_WINDOWS_NICU_THRESHOLD,
    NUM_SAMPLE_WINDOWS_NON_NICU,
    NUM_SAMPLE_WINDOWS_NON_NICU_THRESHOLD,
    OUTCOMES_PATH,
    SITE_CHOICES,
    SOURCE_CHOICES,
    THRESHOLDS_DAYS,
    WINDOW_MODE_CHOICES,
    WINDOWS_HITRATE,
    WINDOWS_UNIFORM,
    classify_mix_suffix,
    unlabeled_pickle_dir,
    unlabeled_vitals_dir,
)
from log_utils import tprint


BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = (BASE_DIR / "data").resolve()

VALID_SUMMARY_PATH = (DATA_DIR / "valid_summary_dic.pkl").resolve()
VITALS_DIR = (DATA_DIR / "download" / "Vitals").resolve()

VITALS_FILES = list(VITALS_DIR.glob("*.mat"))
VITALS_FILES = [str(f) for f in VITALS_FILES]

SAMPLED_WINDOWS_ALL_THRESHOLDS_PATH = (LABELED_DIR / 'sampled_windows_all_thresholds.pkl').resolve()


def _discover_mat_files():
    """Partition local .mat paths into NICU / non-NICU using valid_summary_dic.

    Used only when Step 1 metadata is missing. Filenames must match baby_id
    keys in the summary; files in only one source are logged, not invented.
    """
    with open(VALID_SUMMARY_PATH, 'rb') as f:
        valid_summary_dic = pl.load(f)

    # indicator_vector == 1 is the NICU cohort used for overlap/sampling rates.
    nicu_mask = valid_summary_dic['indicator_vector'] == 1
    nicu_baby_ids = set(valid_summary_dic['baby_id'][nicu_mask])
    non_nicu_baby_ids = set(valid_summary_dic['baby_id'][~nicu_mask])

    tprint(f"✓ {len(nicu_baby_ids)} NICU babies in valid summary dic")
    tprint(f"✓ {len(non_nicu_baby_ids)} Non-NICU babies in valid summary dic\n")

    all_mat_files = sorted(VITALS_FILES)
    mat_file_as_baby_ids = set(f.split('/')[-1] for f in all_mat_files)

    # Match on basename so DATA_DIR layout does not affect cohort assignment.
    nicu_files = [f for f in all_mat_files if f.split('/')[-1] in nicu_baby_ids]
    non_nicu_files = [f for f in all_mat_files if f.split('/')[-1] in non_nicu_baby_ids]

    tprint(f"⚠ {len(all_mat_files) - (len(nicu_files) + len(non_nicu_files))} .mat files are not in the valid summary dic but are in vitals directory")
    tprint(f"✓ {len(all_mat_files)} total .mat files found in vitals directory")
    tprint(f"✓ {len(nicu_files)} NICU files")
    tprint(f"✓ {len(non_nicu_files)} Non-NICU files\n")

    all_summary_ids = nicu_baby_ids | non_nicu_baby_ids
    in_summary_not_local = all_summary_ids - mat_file_as_baby_ids
    tprint(f"⚠ {len(in_summary_not_local)} babies are in valid summary dic but have no local .mat file")
    return nicu_files, non_nicu_files


def _discover_parquet_files(site):
    """Partition one site's parquet paths using outcomes.parquet died_yn.

    Join is int(stem) == subject_number_deid (EDA). NICU = died_yn == 'Yes'.
    """
    if not OUTCOMES_PATH.exists():
        raise FileNotFoundError(f"Missing {OUTCOMES_PATH}")

    outcomes = pd.read_parquet(OUTCOMES_PATH, columns=['subject_number_deid', 'died_yn'])
    died_map = dict(
        zip(outcomes['subject_number_deid'].astype(int), outcomes['died_yn'])
    )

    vitals_dir = unlabeled_vitals_dir(site)
    all_parquet = sorted(vitals_dir.glob('*.parquet'))
    nicu_files = []
    non_nicu_files = []
    unmatched = 0
    bad_stem = 0

    for path in all_parquet:
        try:
            sid = int(path.stem)
        except ValueError:
            bad_stem += 1
            continue
        if sid not in died_map:
            unmatched += 1
            continue
        if died_map[sid] == 'Yes':
            nicu_files.append(str(path))
        else:
            non_nicu_files.append(str(path))

    tprint(f"✓ {len(died_map)} rows in outcomes.parquet")
    tprint(f"✓ {len(all_parquet)} parquet files in {vitals_dir}")
    tprint(f"✓ {len(nicu_files)} NICU (died_yn == Yes)")
    tprint(f"✓ {len(non_nicu_files)} Non-NICU (died_yn != Yes)")
    tprint(f"⚠ {unmatched} parquet stems not in outcomes")
    tprint(f"⚠ {bad_stem} parquet files with non-integer stems\n")
    return nicu_files, non_nicu_files


def _read_table(path):
    """Load a dataframe pickle. A missing file is empty. An unreadable file stops the run."""
    if not os.path.exists(path):
        return None
    try:
        return pd.read_pickle(path)
    except Exception as exc:
        raise RuntimeError(
            f"Cannot read {path}. It was left in place; fix it before rerunning. "
            f"{type(exc).__name__}: {exc}"
        ) from exc


def _write_table(df, path):
    """Atomically replace a dataframe pickle. A killed job keeps the previous file."""
    path = Path(path)
    tmp = path.with_name(path.name + '.tmp')
    df.to_pickle(tmp)
    os.replace(tmp, path)


def _metadata_path(directory, window_mode):
    """uniform and hitrate keep separate candidate files. Downstream files are shared."""
    name = 'window_metadata_threshold.pkl' if window_mode == WINDOWS_HITRATE else 'window_metadata.pkl'
    return directory / name


def _sample_counts(window_mode):
    """(n_non_nicu, n_nicu, late_bias) for this mode. The sampler itself is the same."""
    if window_mode == WINDOWS_HITRATE:
        return (
            NUM_SAMPLE_WINDOWS_NON_NICU_THRESHOLD,
            NUM_SAMPLE_WINDOWS_NICU_THRESHOLD,
            NICU_LATE_WINDOW_BIAS_THRESHOLD,
        )
    return (NUM_SAMPLE_WINDOWS_NON_NICU, NUM_SAMPLE_WINDOWS_NICU, NICU_LATE_WINDOW_BIAS)


def _append_metadata(path, generated):
    """Append scanned candidates whose window key is not already in this mode's file.

    Existing rows stay, including ones a later setting change would not regenerate.
    """
    existing = _read_table(path)
    n_stored = 0 if existing is None else len(existing)
    combined = append_missing_rows(existing, generated, WINDOW_KEY_COLUMNS)
    n_added = len(combined) - n_stored
    if existing is None or n_added:
        _write_table(combined, path)
    tprint(f"✓ Metadata {path.name}: {n_stored} stored, {len(generated)} scanned, {n_added} appended")
    return combined


def _append_shared(windows_path, labels_path, labeled_df, unique_df):
    """Append sampled windows missing from each shared file. The files are checked separately.

    A window already in windows_to_embed.pkl can still gain a missing threshold row,
    and a window already labeled can still be added to windows_to_embed.pkl.
    An empty sample leaves both files untouched.
    """
    if unique_df is None or len(unique_df) == 0:
        tprint("✓ Sampled 0 windows; windows_to_embed and labels unchanged")
        existing = _read_table(windows_path)
        return existing if existing is not None else pd.DataFrame()

    existing_windows = _read_table(windows_path)
    existing_labels = _read_table(labels_path)
    n_windows = 0 if existing_windows is None else len(existing_windows)
    n_labels = 0 if existing_labels is None else len(existing_labels)
    windows = append_missing_rows(existing_windows, unique_df, WINDOW_KEY_COLUMNS)
    labels = append_missing_rows(existing_labels, labeled_df, LABEL_KEY_COLUMNS)
    if existing_windows is None or len(windows) != n_windows:
        _write_table(windows, windows_path)
    if existing_labels is None or len(labels) != n_labels:
        _write_table(labels, labels_path)
    tprint(f"✓ windows_to_embed: {n_windows} stored, {len(windows) - n_windows} appended")
    tprint(
        f"✓ sampled_windows_all_thresholds: {n_labels} stored, "
        f"{len(labels) - n_labels} appended"
    )
    return windows


def _exclude_stored_windows(metadata_df, windows_path):
    """Return metadata rows whose window is not already in windows_to_embed.

    The metadata file on disk is left as it is. A stored window is identified
    by mat_file, window_start, and window_end, the same key the append uses.
    Those rows are removed before sampling so they do not take a 15 or 200 slot.
    """
    stored = _read_table(windows_path)
    if stored is None or len(stored) == 0 or len(metadata_df) == 0:
        return metadata_df
    stored_keys = set(stored[WINDOW_KEY_COLUMNS].itertuples(index=False, name=None))
    keep = [
        key not in stored_keys
        for key in metadata_df[WINDOW_KEY_COLUMNS].itertuples(index=False, name=None)
    ]
    eligible = metadata_df.loc[keep]
    n_stored = len(metadata_df) - len(eligible)
    tprint(
        f"✓ Sample pool: {len(metadata_df)} metadata rows, "
        f"{n_stored} already in windows_to_embed, {len(eligible)} eligible"
    )
    return eligible


def _accumulate_windows(directory, window_mode, generate, sample_and_label):
    """Scan this mode's metadata, sample windows not yet stored, then append them.

    windows_to_embed.pkl is the list of windows already chosen. Rows in it are
    dropped only from the in-memory sample pool. A window already chosen is not
    picked again, so a missing 3, 5, or 7 day label for it is not backfilled.
    """
    generated = generate(window_mode)
    metadata_df = _append_metadata(_metadata_path(directory, window_mode), generated)
    windows_path = directory / 'windows_to_embed.pkl'
    labels_path = directory / 'sampled_windows_all_thresholds.pkl'
    # A scan that rejects every recording can return a frame with no columns.
    if 'baby_type' not in metadata_df.columns or len(metadata_df) == 0:
        tprint("✓ No metadata rows to sample")
        empty = metadata_df.iloc[0:0]
        return _append_shared(windows_path, labels_path, empty, empty)
    eligible = _exclude_stored_windows(metadata_df, windows_path)
    if len(eligible) == 0:
        tprint("✓ No new metadata rows to sample")
        empty = eligible.iloc[0:0]
        return _append_shared(windows_path, labels_path, empty, empty)
    n_non_nicu, n_nicu, late_bias = _sample_counts(window_mode)
    labeled_df, unique_df = sample_and_label(
        eligible, n_non_nicu=n_non_nicu, n_nicu=n_nicu, late_bias=late_bias,
    )
    return _append_shared(windows_path, labels_path, labeled_df, unique_df)


def _ensure_steps_1_and_2(window_mode=WINDOWS_UNIFORM):
    """Append labelled candidates for this mode, then append any newly sampled windows.

    Seasonal and fine-grained share these windows. Each embeds its own cache.
    """
    LABELED_DIR.mkdir(parents=True, exist_ok=True)

    def generate(mode):
        nicu_files, non_nicu_files = _discover_mat_files()
        return generate_all_window_metadata(nicu_files, non_nicu_files, mode)

    return _accumulate_windows(LABELED_DIR, window_mode, generate, sample_and_label_all_thresholds)


def _ensure_unlabeled_steps_1_and_2(site, window_mode=WINDOWS_UNIFORM):
    """Same append rules as labelled, under data/unlabelled/site_i/."""
    pickle_dir = unlabeled_pickle_dir(site)
    pickle_dir.mkdir(parents=True, exist_ok=True)

    def generate(mode):
        nicu_files, non_nicu_files = _discover_parquet_files(site)
        return generate_all_window_metadata_unlabeled(
            nicu_files, non_nicu_files, mode, site=site
        )

    return _accumulate_windows(pickle_dir, window_mode, generate, sample_and_label_unlabeled)


def run_train(source, binning_mode, window_mode=WINDOWS_UNIFORM):
    """Steps 1–3: shared windows, then embeddings for one mode.

    Does not join labels or train the MLP. Writes that mode's cache and
    missing-windows pickle under data/labelled or data/unlabelled/site_i.
    window_mode chooses which metadata file is appended and which sample
    counts are used. windows_to_embed.pkl is shared and only grows.
    """
    tprint("\n" + "=" * 100)
    tprint(f"  TRAIN  source={source}  mode={binning_mode}  windows={window_mode}")
    tprint("=" * 100 + "\n")

    if source in SITE_CHOICES:
        unique_windows_df = _ensure_unlabeled_steps_1_and_2(source, window_mode)
        ensure_embeddings_unlabeled(unique_windows_df, binning_mode, source)
    else:
        unique_windows_df = _ensure_steps_1_and_2(window_mode)
        ensure_embeddings_for_windows(unique_windows_df, binning_mode)

    tprint("\n" + "=" * 100)
    tprint(" " * 30 + "✓ TRAIN COMPLETE")
    tprint("=" * 100 + "\n")


def _prepare_threshold(head, binning_mode, threshold_days, roster_path, pickle_dir=None, write_labels=True):
    """Join one source's roster to that source's cache(s)."""
    if head == HEAD_CONCAT:
        return prepare_concat_training_data_for_threshold(
            threshold_days, roster_path, pickle_dir=pickle_dir, write_labels=write_labels
        )
    return prepare_training_data_for_threshold(
        threshold_days,
        roster_path,
        binning_mode,
        pickle_dir=pickle_dir,
        write_labels=write_labels,
    )


def _classify_multi_threshold(head, binning_mode, use_focal_loss, loss_name, suffix, sweep):
    """Join labels for every threshold, then train ONE MLP for all of them (labelled only)."""
    embeddings, baby_ids, window_ends, labels_by_threshold = None, None, None, {}
    for threshold_days in THRESHOLDS_DAYS:
        emb, y, baby, window_end, _ = _prepare_threshold(
            head, binning_mode, threshold_days, SAMPLED_WINDOWS_ALL_THRESHOLDS_PATH,
            pickle_dir=None, write_labels=True,
        )
        if embeddings is None:
            embeddings, baby_ids, window_ends = emb, baby, window_end
        elif baby != baby_ids or window_end != window_ends:
            # The first threshold's embeddings are reused, so every threshold must list the same windows in order.
            raise ValueError(f"{threshold_days}d rows do not match the {THRESHOLDS_DAYS[0]}d rows")
        labels_by_threshold[threshold_days] = y

    train_and_save_results_multi_threshold(
        embeddings,
        labels_by_threshold,
        baby_ids,
        use_focal_loss=use_focal_loss,
        loss_name=loss_name,
        output_suffix=suffix,
        **sweep,
    )


def run_classify(head, binning_mode, use_focal_loss, include_labeled=True, sites=None, multi_threshold=False, sweep=None):
    """Steps 4–5: join Step 2 labels to cache(s), then MLP.

    Eval is always labeled. Train is labeled and/or unlabeled sites.
    Does not call Chronos. Concat ignores binning_mode; singular requires it.
    multi_threshold trains one MLP for all thresholds (labelled only).
    """
    sites = list(sites or [])
    if not os.path.exists(SAMPLED_WINDOWS_ALL_THRESHOLDS_PATH):
        raise FileNotFoundError(
            f"Missing {SAMPLED_WINDOWS_ALL_THRESHOLDS_PATH}. Run train --source labeled first."
        )
    for site in sites:
        roster = unlabeled_pickle_dir(site) / 'sampled_windows_all_thresholds.pkl'
        if not roster.exists():
            raise FileNotFoundError(f"Missing {roster}. Run train --source {site} first.")

    loss_name = "Focal Loss" if use_focal_loss else "Cross-Entropy"
    suffix = output_suffix(binning_mode, head) + classify_mix_suffix(include_labeled, sites)
    sweep = dict(sweep or {})

    tprint("\n" + "=" * 100)
    tprint(
        f"  CLASSIFY  head={head}  mode={binning_mode or 'n/a'}  {loss_name}  "
        f"labeled_train={include_labeled}  sites={sites or 'none'}  multi_threshold={multi_threshold}"
    )
    tprint("=" * 100 + "\n")

    if multi_threshold:
        _classify_multi_threshold(head, binning_mode, use_focal_loss, loss_name, suffix, sweep)
    else:
        for threshold_days in THRESHOLDS_DAYS:
            lab_emb, lab_y, lab_baby, _, _ = _prepare_threshold(
                head, binning_mode, threshold_days, SAMPLED_WINDOWS_ALL_THRESHOLDS_PATH,
                pickle_dir=None, write_labels=True,
            )

            un_emb, un_y, un_we, un_dt = [], [], [], []
            for site in sites:
                roster = unlabeled_pickle_dir(site) / 'sampled_windows_all_thresholds.pkl'
                e, y, _b, we, dt = _prepare_threshold(
                    head, binning_mode, threshold_days, roster,
                    pickle_dir=unlabeled_pickle_dir(site), write_labels=False,
                )
                un_emb.extend(e)
                un_y.extend(y)
                un_we.extend(we)
                un_dt.extend(dt)

            train_and_save_results(
                threshold_days,
                lab_emb,
                lab_y,
                baby_ids=lab_baby,
                use_focal_loss=use_focal_loss,
                loss_name=loss_name,
                binning_mode=binning_mode or 'seasonal',
                output_suffix=suffix,
                **sweep,
                unlabeled={
                    'embeddings': un_emb,
                    'labels': un_y,
                    'window_end': un_we,
                    'death_time': un_dt,
                } if un_emb else None,
                include_labeled=include_labeled,
            )

    tprint("\n" + "=" * 100)
    tprint(" " * 30 + "✓ CLASSIFY COMPLETE")
    tprint("=" * 100 + "\n")


def _parse_hidden(text):
    """'2056,1290,34' is one architecture. Each number is one hidden width."""
    parts = [part.strip() for part in str(text).split(',')]
    if not parts or any(part == '' for part in parts):
        raise argparse.ArgumentTypeError(
            f'{text!r} must be comma-separated widths, for example 1024,1024,512'
        )
    widths = []
    for part in parts:
        try:
            width = int(part)
        except ValueError:
            raise argparse.ArgumentTypeError(f'{text!r} must be comma-separated integers') from None
        if width < 1:
            raise argparse.ArgumentTypeError(f'hidden width {width} must be >= 1')
        widths.append(width)
    return tuple(widths)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="NICU mortality prediction pipeline")
    sub = parser.add_subparsers(dest='command', required=True)

    p_train = sub.add_parser('train', help='Steps 1–3: metadata, labels, embeddings')
    p_train.add_argument('--source', required=True, choices=SOURCE_CHOICES)
    p_train.add_argument('--mode', required=True, choices=BINNING_CHOICES)
    p_train.add_argument(
        '--windows', choices=WINDOW_MODE_CHOICES, default=WINDOWS_UNIFORM,
        help='uniform: window_metadata.pkl only; hitrate: also sample window_metadata_threshold.pkl',
    )

    p_cls = sub.add_parser('classify', help='Steps 4–5: join labels to cache(s), MLP')
    p_cls.add_argument('--head', required=True, choices=HEAD_CHOICES)
    p_cls.add_argument('--mode', choices=BINNING_CHOICES, default=None)
    p_cls.add_argument('--alpha', type=float, nargs='+', default=None, help='Focal alpha values to try')
    p_cls.add_argument('--gamma', type=float, nargs='+', default=None, help='Focal gamma values to try')
    p_cls.add_argument('--lr', type=float, nargs='+', required=True, help='Learning rates to try')
    p_cls.add_argument(
        '--hidden', type=_parse_hidden, nargs='+', default=None,
        help='Architectures to try. One architecture is 2056,1290,34. A space starts the next one. Required for labelled data.',
    )
    p_cls.add_argument(
        '--l2', type=float, nargs='+', required=True,
        help='Adam weight decay. L2 on every parameter. One value on site jobs, a list on labelled sweeps.',
    )
    p_cls.add_argument('--folds', type=int, default=5, help='Baby groups. The rest after train and val are test')
    p_cls.add_argument('--train-folds', type=int, default=3)
    p_cls.add_argument('--val-folds', type=int, default=1)
    p_cls.add_argument('--hp-epochs', type=int, default=10, help='Epochs for each hyperparameter candidate')
    p_cls.add_argument('--train-epochs', type=int, default=50, help='Epochs for the refit on train+val')
    p_cls.add_argument('--ce', action='store_true', help='Use cross-entropy instead of focal loss')
    p_cls.add_argument(
        '--sites', nargs='*', default=[], choices=SITE_CHOICES,
        help='Unlabeled sites to add to training (eval stays labeled)',
    )
    p_cls.add_argument(
        '--no-labeled', action='store_true',
        help='Omit labeled data from training (requires --sites; eval stays labeled)',
    )
    p_cls.add_argument(
        '--multi-threshold', action='store_true',
        help='Train ONE model for all THRESHOLDS_DAYS with a one-hot threshold code as extra inputs (labelled only)',
    )

    args = parser.parse_args()

    if args.command == 'train':
        run_train(args.source, args.mode, args.windows)
    else:
        # Concat does not use --mode; singular must pick which cache to join.
        if args.head == HEAD_SINGULAR and args.mode is None:
            parser.error('classify --head singular requires --mode')
        include_labeled = not args.no_labeled
        sites = args.sites or []
        if not include_labeled and not sites:
            parser.error('classify --no-labeled requires --sites')
        if args.multi_threshold and (sites or not include_labeled):
            parser.error('classify --multi-threshold is labelled-only (no --sites / --no-labeled)')
        use_focal_loss = not args.ce
        if use_focal_loss and not args.alpha:
            parser.error('classify focal loss needs --alpha')
        if use_focal_loss and not args.gamma:
            parser.error('classify focal loss needs --gamma')
        if args.ce and args.alpha:
            parser.error('classify --ce does not take --alpha')
        # Site and unlabeled jobs keep the fixed 1024, 1024, 512 network.
        labelled_only = include_labeled and not sites
        if labelled_only and not args.hidden:
            parser.error('classify on labelled data needs --hidden, for example --hidden 1024,1024,512')
        if args.hidden and not labelled_only:
            parser.error('classify --hidden is only for labelled data, not --sites or --no-labeled')
        hiddens = args.hidden
        sweep = {
            'alphas': args.alpha,
            'gammas': args.gamma,
            'lrs': args.lr,
            'l2s': args.l2,
            'n_folds': args.folds,
            'n_train_folds': args.train_folds,
            'n_val_folds': args.val_folds,
            'hp_epochs': args.hp_epochs,
            'train_epochs': args.train_epochs,
        }
        if hiddens is not None:
            sweep['hiddens'] = hiddens
        run_classify(
            head=args.head,
            binning_mode=args.mode,
            use_focal_loss=use_focal_loss,
            include_labeled=include_labeled,
            sites=sites,
            multi_threshold=args.multi_threshold,
            sweep=sweep,
        )
