"""Receiver-level cross-validation for the main model."""

from importlib import import_module
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import KFold

setup = import_module('01setup')


def make_splits(years, cfg):
    """Build shuffled receiver folds with a validation subset inside each training fold."""
    n = len(years)
    outer = KFold(cfg['n_folds'], shuffle=True, random_state=setup.SEED).split(np.arange(n))
    folds = []
    for fold, (tr, te) in enumerate(outer):
        if len(tr) < 3:
            raise ValueError('Too few training players for inner validation')
        perm = np.random.default_rng(setup.SEED + fold).permutation(tr)
        nv = max(1, int(np.ceil(len(tr) * .15)))
        folds.append((tr, te, perm[nv:], perm[:nv]))
    return folds


def run_cv(cfg, attrs=None, output=None):
    """Run receiver-level CV and return out-of-fold two-headed predictions.

    Attributes are constructed from official columns by the harness; callers should
    omit attrs. Supply a new output directory for each run to preserve artifacts.
    """
    if attrs is not None:
        raise ValueError("Omit attrs: evaluation constructs aligned official attributes with fold-local imputation")
    from evaluation import run_evaluation
    destination = Path(output) if output else Path(__file__).resolve().parents[1] / 'outputs' / 'neural'
    run_evaluation(cfg, destination)
    table = pd.read_csv(destination / 'analysis' / 'separate_heads_mean_oof.csv')
    columns = [f'{family}_separation_z_prediction' for family in setup.ROUTE_FAMS]
    return table[columns].to_numpy()
