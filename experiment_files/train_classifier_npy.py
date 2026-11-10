#!/usr/bin/env python3
"""Standalone classify. Same MLP as train_classifier. Vectors are the last .npy patch.

Labelled only. A labelled cache lookup reads the staged patch array instead of
embeddings_global.pkl. The index pickle uses the same window key. The vector is
npy[row, -1, :], the last of the 60 patches. That is the token the pickle cache
used to keep. Sites are not supported: there is no site .npy file.

  python train_classifier_npy.py --head singular --mode seasonal
  python train_classifier_npy.py --head singular --mode seasonal --multi-threshold
  python train_classifier_npy.py --head concat --multi-threshold

Results go to results/results_mlp_npy/.
"""

import argparse
import pickle
import sys
from pathlib import Path

import numpy as np

# This file sits in experiment_files/, the import root for the pipeline modules.
sys.path.insert(0, str(Path(__file__).resolve().parent))

import labelled.training_data as training_data
import train_classifier
from constants import (
    BINNING_CHOICES,
    BINNING_FINE_GRAINED,
    BINNING_SEASONAL,
    DOWNLOAD_DIR,
    EMBEDDINGS_CACHE_PATHS,
    HEAD_CHOICES,
    HEAD_SINGULAR,
    LABELED_DIR,
    REPO_ROOT,
)
from log_utils import tprint
from main import run_classify

# One Chronos patch. A staged row is (60, 1536): heart rate, then SpO2.
EMBED_DIM = 1536
# Labelled pickle name -> (array, key-to-row index) under patch_embeddings/.
NPY_FOR_CACHE = {
    EMBEDDINGS_CACHE_PATHS[BINNING_SEASONAL]: ('seasonal.npy', 'seasonal_index.pkl'),
    EMBEDDINGS_CACHE_PATHS[BINNING_FINE_GRAINED]: ('fine_grained.npy', 'fine_grained_index.pkl'),
}


def last_patch_cache(npy_path, index_path):
    """Return {window key: last patch} as float32.

    The row is copied out of the memmap so the caller can close the file.
    """
    npy_path = Path(npy_path)
    index_path = Path(index_path)
    if not npy_path.is_file():
        raise FileNotFoundError(npy_path)
    if not index_path.is_file():
        raise FileNotFoundError(index_path)
    with index_path.open('rb') as handle:
        index = pickle.load(handle)
    if not isinstance(index, dict):
        raise ValueError(f'{index_path} is not a key-to-row dict.')

    array = np.load(npy_path, mmap_mode='r')
    if array.dtype != np.float16 or array.ndim != 3 or array.shape[-1] != EMBED_DIM:
        raise ValueError(
            f'{npy_path} is {array.dtype} {tuple(array.shape)}, '
            f'expected float16 (*, *, {EMBED_DIM}).'
        )
    keys = list(index)
    if not keys:
        return {}
    rows = np.asarray([int(index[key]) for key in keys], dtype=np.int64)
    if int(rows.min()) < 0 or int(rows.max()) >= array.shape[0]:
        bad = int(np.flatnonzero((rows < 0) | (rows >= array.shape[0]))[0])
        raise IndexError(f'{keys[bad]} row {int(rows[bad])} is outside {npy_path}')
    last = np.asarray(array[rows, -1, :], dtype=np.float32)
    return {key: last[i] for i, key in enumerate(keys)}


def install_npy_loader():
    """Labelled cache loads become the last patch. Any other path stays the pickle."""
    original_load = training_data.load_embeddings_cache
    built = {}
    patch_dir = DOWNLOAD_DIR / 'patch_embeddings'

    def load_embeddings_cache(cache_path):
        path = Path(cache_path).resolve()
        names = NPY_FOR_CACHE.get(path.name)
        # Site caches live in another folder, so they are not redirected.
        if names is None or path.parent != LABELED_DIR:
            return original_load(cache_path)
        if path.name not in built:
            npy_name, index_name = names
            built[path.name] = last_patch_cache(patch_dir / npy_name, patch_dir / index_name)
            tprint(f'  Last patch: {npy_name} ({len(built[path.name])} keys)')
        return built[path.name]

    training_data.load_embeddings_cache = load_embeddings_cache


def main():
    # Both modules bind RESULTS_DIR at import. Point each name at the npy run folder.
    results_dir = (REPO_ROOT / 'results' / 'results_mlp_npy').resolve()
    training_data.RESULTS_DIR = results_dir
    train_classifier.RESULTS_DIR = results_dir
    install_npy_loader()

    parser = argparse.ArgumentParser(
        description='Classify with train_classifier, using the last .npy patch as the labelled vector.'
    )
    parser.add_argument('--head', required=True, choices=HEAD_CHOICES)
    parser.add_argument('--mode', choices=BINNING_CHOICES, default=None)
    parser.add_argument('--alpha', type=float, nargs='+', default=None, help='Focal alpha values to try')
    parser.add_argument('--gamma', type=float, nargs='+', default=None, help='Focal gamma values to try')
    parser.add_argument('--lr', type=float, nargs='+', required=True, help='Learning rates to try')
    parser.add_argument(
        '--l2', type=float, nargs='+', required=True,
        help='Adam weight decay. L2 on every parameter.',
    )
    parser.add_argument('--folds', type=int, default=5)
    parser.add_argument('--train-folds', type=int, default=3)
    parser.add_argument('--val-folds', type=int, default=1)
    parser.add_argument('--hp-epochs', type=int, default=10)
    parser.add_argument('--train-epochs', type=int, default=50)
    parser.add_argument('--ce', action='store_true', help='Cross-entropy instead of focal loss')
    parser.add_argument(
        '--multi-threshold', action='store_true',
        help='One MLP for 3, 5, and 7 days. The horizon is a 3-unit one-hot on the embedding.',
    )
    args = parser.parse_args()
    if args.head == HEAD_SINGULAR and args.mode is None:
        parser.error('--head singular requires --mode')
    if args.multi_threshold and args.ce:
        parser.error('--multi-threshold uses focal loss (no --ce)')

    use_focal = not args.ce
    if use_focal and not args.alpha:
        parser.error('--alpha is required unless --ce')
    if use_focal and not args.gamma:
        parser.error('--gamma is required unless --ce')
    if args.ce and args.alpha:
        parser.error('--ce does not take --alpha')
    loss_name = 'Focal Loss' if use_focal else 'Cross-Entropy'
    tprint('\n' + '=' * 100)
    tprint(
        f"  CLASSIFY NPY  head={args.head}  mode={args.mode or 'n/a'}  {loss_name}  "
        f'multi_threshold={args.multi_threshold}'
    )
    tprint('=' * 100 + '\n')
    run_classify(
        head=args.head,
        binning_mode=args.mode,
        use_focal_loss=use_focal,
        include_labeled=True,
        sites=[],
        multi_threshold=args.multi_threshold,
        sweep={
            'alphas': args.alpha,
            'gammas': args.gamma,
            'lrs': args.lr,
            'l2s': args.l2,
            'n_folds': args.folds,
            'n_train_folds': args.train_folds,
            'n_val_folds': args.val_folds,
            'hp_epochs': args.hp_epochs,
            'train_epochs': args.train_epochs,
        },
    )


if __name__ == '__main__':
    main()
