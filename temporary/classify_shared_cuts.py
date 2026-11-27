"""Same classify command as main.py, with shared horizon cutpoints.

One window produces one score eta. Three scalars, shared by every window, are

    c7 = a7
    c5 = c7 + softplus(a5)
    c3 = c5 + softplus(a3)

so c3 > c5 > c7. The logit for a horizon is eta - c_h, and the probability is
sigmoid of that logit, so p3 < p5 < p7 for every window. A larger eta ranks a
window above another window at all three days.

a7, a5, and a3 start at 0, so the cuts start at 0, ln 2, and 2 ln 2.
Focal alpha and gamma come from the command line. The training loss is the
mean of the three horizon terms in the batch.

This entry is multi-threshold only. Results and W&B names use _cuts so they
do not replace the per-window ordered-head runs.
"""

import argparse
import sys
from pathlib import Path

import torch
import torch.nn as nn

# This file may live in temporary/. The trainer modules stay in experiment_files/.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "experiment_files"))

import main
import train_classifier as tc
from constants import BINNING_CHOICES, HEAD_CHOICES, HEAD_SINGULAR, SITE_CHOICES
from main import _parse_hidden, run_classify


class SharedCutClassifier(nn.Module):
    """MLP to one score, then three shared cuts. Columns are days 3, 5, and 7."""

    def __init__(self, dim, hidden_sizes=(1024, 1024, 512), positive_ratio=None, n_outputs=3):
        super().__init__()
        if n_outputs != 3:
            raise ValueError('shared cuts are the multi-threshold head: n_outputs must be 3')
        widths = [int(width) for width in hidden_sizes]
        if not widths or any(width < 1 for width in widths):
            raise ValueError(f'hidden widths must be positive integers, got {hidden_sizes}')
        layers = []
        in_dim = dim
        for width in widths:
            layers.append(nn.Linear(in_dim, width))
            layers.append(nn.ReLU())
            in_dim = width
        # eta. The loss reads eta minus a cut, so this layer has no ReLU.
        layers.append(nn.Linear(in_dim, 1))
        self.net = nn.Sequential(*layers)
        # Zero keeps the initial cuts at 0, ln 2, and 2 ln 2.
        self.a7 = nn.Parameter(torch.zeros(()))
        self.a5 = nn.Parameter(torch.zeros(()))
        self.a3 = nn.Parameter(torch.zeros(()))
        if positive_ratio is not None:
            with torch.no_grad():
                self.net[-1].bias.fill_(tc._output_bias_from_prevalence(positive_ratio))

    def cuts(self):
        """Shared cutpoints. The same three numbers are used for every window."""
        c7 = self.a7
        c5 = c7 + nn.functional.softplus(self.a5)
        c3 = c5 + nn.functional.softplus(self.a3)
        return c3, c5, c7

    def forward(self, x):
        """Return (batch, 3) logits: eta - c3, eta - c5, eta - c7."""
        eta = self.net(x.view(x.size(0), -1)).squeeze(-1)
        c3, c5, c7 = self.cuts()
        return torch.stack((eta - c3, eta - c5, eta - c7), dim=1)


def _install_shared_cuts():
    """Point the existing multi-threshold trainer at this head and these files."""
    tc.Classifier = SharedCutClassifier
    original_suffix = main.output_suffix

    def output_suffix(*args, **kwargs):
        # _cuts keeps these pickles off the per-window ordered-head files.
        return original_suffix(*args, **kwargs) + '_cuts'

    main.output_suffix = output_suffix
    original_open = tc._wandb_open

    def wandb_open(group, job_type, name, config, n_folds=None):
        # holdout_multi appends _ord for the other head. This run is _cuts.
        if isinstance(name, str) and name.endswith('_ord'):
            name = name[:-4] + '_cuts'
        return original_open(group, job_type, name, config, n_folds=n_folds)

    tc._wandb_open = wandb_open


def main_cli():
    """Same classify flags as main.py. --multi-threshold is required."""
    _install_shared_cuts()
    parser = argparse.ArgumentParser(description='Classify with one score and shared cuts')
    sub = parser.add_subparsers(dest='command', required=True)
    p_cls = sub.add_parser('classify', help='Join labels to cache(s), then the shared-cut MLP')
    p_cls.add_argument('--head', required=True, choices=HEAD_CHOICES)
    p_cls.add_argument('--mode', choices=BINNING_CHOICES, default=None)
    p_cls.add_argument('--alpha', type=float, nargs='+', default=None, help='Focal alpha values to try')
    p_cls.add_argument('--gamma', type=float, nargs='+', default=None, help='Focal gamma values to try')
    p_cls.add_argument('--lr', type=float, nargs='+', required=True, help='Learning rates to try')
    p_cls.add_argument(
        '--hidden', type=_parse_hidden, nargs='+', default=None,
        help='Architectures to try. One architecture is 2048,2048,2048,2048,2048.',
    )
    p_cls.add_argument(
        '--l2', type=float, nargs='+', required=True,
        help='Adam weight decay. L2 on every parameter, including the three cuts.',
    )
    p_cls.add_argument('--folds', type=int, default=5)
    p_cls.add_argument('--train-folds', type=int, default=3)
    p_cls.add_argument('--val-folds', type=int, default=1)
    p_cls.add_argument('--hp-epochs', type=int, default=10)
    p_cls.add_argument('--train-epochs', type=int, default=50)
    p_cls.add_argument('--ce', action='store_true', help='Use cross-entropy instead of focal loss')
    p_cls.add_argument('--sites', nargs='*', default=[], choices=SITE_CHOICES)
    p_cls.add_argument('--no-labeled', action='store_true')
    p_cls.add_argument(
        '--multi-threshold', action='store_true',
        help='Required. One model, three shared cuts, labels for 3, 5, and 7 days.',
    )
    args = parser.parse_args()

    if args.head == HEAD_SINGULAR and args.mode is None:
        parser.error('classify --head singular requires --mode')
    include_labeled = not args.no_labeled
    sites = args.sites or []
    if not include_labeled and not sites:
        parser.error('classify --no-labeled requires --sites')
    if not args.multi_threshold:
        parser.error('shared cuts require --multi-threshold')
    if sites or not include_labeled:
        parser.error('shared cuts are labelled-only (no --sites / --no-labeled)')
    use_focal_loss = not args.ce
    if use_focal_loss and not args.alpha:
        parser.error('classify focal loss needs --alpha')
    if use_focal_loss and not args.gamma:
        parser.error('classify focal loss needs --gamma')
    if args.ce and args.alpha:
        parser.error('classify --ce does not take --alpha')
    if not args.hidden:
        parser.error('classify on labelled data needs --hidden, for example --hidden 2048,2048,2048,2048,2048')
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
        'hiddens': args.hidden,
    }
    run_classify(
        head=args.head,
        binning_mode=args.mode,
        use_focal_loss=use_focal_loss,
        include_labeled=include_labeled,
        sites=sites,
        multi_threshold=True,
        sweep=sweep,
    )


if __name__ == '__main__':
    main_cli()
