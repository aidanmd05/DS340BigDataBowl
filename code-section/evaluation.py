import argparse
import hashlib
import platform
from importlib import import_module
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import scipy
import sklearn
import matplotlib
from scipy.stats import spearmanr
from sklearn.model_selection import KFold
from torch.utils.data import DataLoader

from prepare_rookie_context import build_split_targets, prepare_rows

setup = import_module('01setup')

OFFICIAL = ['forty', 'three_cone', 'short_shuttle', 'vertical', 'broad_jump',
            'combine_height', 'combine_weight']
ROOKIE_METRICS = ['separation_z']
POOLING_METHODS = ('mean', 'max', 'weighted', 'attention')
FEATURE_SETS = {
    'lstm_only': {'use_attrs': False},
    'lstm_plus_combine': {'use_attrs': True},
}


def build_model_variants(pooling_sweep=False):
    pools = POOLING_METHODS if pooling_sweep else ('mean',)
    return {
        f'{feature_set}_{pool}': {**feature_cfg, 'pool': pool}
        for feature_set, feature_cfg in FEATURE_SETS.items()
        for pool in pools
    }


class FeatureScaler:
    """Training medians, fixed missing flags, and training standardization.

    Completely missing training columns receive zero, with an explicit missing flag.
    """
    def fit(self, x):
        x = np.asarray(x, dtype=float)
        self.median = np.array([np.median(c[np.isfinite(c)]) if np.isfinite(c).any() else 0.
                                for c in x.T])
        z = self._impute(x)
        self.mean, self.std = z.mean(0), z.std(0)
        self.std[self.std < 1e-6] = 1.
        return self

    def _impute(self, x):
        missing = ~np.isfinite(x)
        return np.concatenate([np.where(missing, self.median, x), missing.astype(float)], axis=1)

    def transform(self, x):
        return ((self._impute(np.asarray(x, dtype=float)) - self.mean) / self.std).astype(np.float32)

    def state(self):
        return {k: getattr(self, k).tolist() for k in ['median', 'mean', 'std']}


def official_features(ids, results, players):
    if results['nfl_id'].duplicated().any() or players['nfl_id'].duplicated().any():
        raise ValueError('Expected one results/player row per nfl_id')
    a = results.set_index('nfl_id').reindex(ids)[OFFICIAL].to_numpy(dtype=float)
    pick = players.set_index('nfl_id').reindex(ids)[['draft_overall_pick']].to_numpy(dtype=float)
    return a, pick


def make_splits(years, cfg, mode):
    n = len(years)
    if mode == 'kfold':
        if not 2 <= cfg['n_folds'] <= n:
            raise ValueError('n_folds must be between 2 and the cohort size')
        outer = KFold(cfg['n_folds'], shuffle=True, random_state=setup.SEED).split(np.arange(n))
    elif mode == 'draft_class':
        if pd.isna(years).any() or len(np.unique(years)) < 2:
            raise ValueError('Draft-class evaluation requires at least two known classes')
        outer = [(np.flatnonzero(years != y), np.flatnonzero(years == y)) for y in np.unique(years)]
    else:
        raise ValueError(mode)
    folds = []
    for fold, (tr, te) in enumerate(outer):
        if len(tr) < 3:
            raise ValueError('Too few training players for inner validation')
        perm = np.random.default_rng(setup.SEED + fold).permutation(tr)
        nv = max(1, int(np.ceil(len(tr) * .15)))
        folds.append((tr, te, perm[nv:], perm[:nv]))
    return folds


def adjusted_targets(play, ids, training_ids, cfg, target_module):
    """Remove route-type means fitted on inner-train players, shared by every model.

    For a route unseen in training, use its training family mean; never use test outcomes.
    If the entire family is absent in training, fail with an actionable error.
    """
    p = play[play['nfl_id'].isin(training_ids)].dropna(subset=[setup.SEP_COL, 'route_ran']).copy()
    p = p[np.isfinite(p[setup.SEP_COL])].copy()
    p['family'] = p['route_ran'].map(setup.ROUTE_FAMILY)
    p = p.dropna(subset=['family'])
    means = p.groupby('route_ran')[setup.SEP_COL].mean().to_dict()
    fam_means = p.groupby('family')[setup.SEP_COL].mean().to_dict()
    fallback = []
    for route, family in setup.ROUTE_FAMILY.items():
        if route not in means:
            if family not in fam_means:
                raise ValueError(f'No training outcomes for family {family}; reduce folds or target threshold')
            means[route] = fam_means[family]
            fallback.append(route)
    targets = target_module.build_targets(play, ids, cfg, means)
    arrays = [np.stack([targets[pid][k] for pid in ids]) for k in range(3)]
    return (*arrays, {'route_means': means, 'fallback_routes': fallback})


def rookie_player_table(reps, roster_ids, min_route_reps):
    """Keep Combine players by route-rep eligibility, independent of rookie labels."""
    route_id = setup.FAMILY_ID['route']
    by_player = {}
    for rep in reps:
        by_player.setdefault(rep['nfl_id'], []).append(rep)
    ids = sorted(pid for pid in set(roster_ids) & set(by_player)
                 if sum(rep['family_id'] == route_id for rep in by_player[pid]) >= min_route_reps)
    return ids, by_player


def score_rookie(pred, y, mask):
    """Score separation-z predictions by family, omitting masked labels."""
    if pred.shape != y.shape or mask.shape != y.shape or y.ndim != 2:
        raise ValueError('Rookie predictions, targets and masks must have shape (players, families)')
    if not np.isfinite(pred[mask]).all() or not np.isfinite(y[mask]).all():
        raise ValueError('Nonfinite predictions or targets for eligible rookie labels')
    rows = []
    for family_idx, family in enumerate(setup.ROUTE_FAMS):
        valid = mask[:, family_idx]
        actual = y[valid, family_idx]
        predicted = pred[valid, family_idx]
        total = ((actual - actual.mean()) ** 2).sum() if len(actual) else 0.
        rows.append(dict(family=family, target=ROOKIE_METRICS[0], n=int(valid.sum()),
            mae=float(np.abs(actual - predicted).mean()) if len(actual) else np.nan,
            rmse=float(np.sqrt(np.mean((actual - predicted) ** 2))) if len(actual) else np.nan,
            spearman=(float(spearmanr(predicted, actual).statistic)
                      if len(actual) >= 2 and np.ptp(actual) > 0 and np.ptp(predicted) > 0 else np.nan),
            r2=(float(1 - ((actual - predicted) ** 2).sum() / total) if total > 0 else np.nan)))
    return pd.DataFrame(rows)


def rookie_intervals(predictions, y, mask, n_boot, seed=0):
    """Paired player-bootstrap intervals for models and planned model contrasts."""
    rng = np.random.default_rng(seed)
    point = {name: score_rookie(pred, y, mask) for name, pred in predictions.items()}
    samples = {name: [] for name in predictions}
    for _ in range(n_boot):
        indices = rng.integers(len(y), size=len(y))
        for name, pred in predictions.items():
            samples[name].append(score_rookie(pred[indices], y[indices], mask[indices]))

    rows = []
    metric_names = ['mae', 'rmse', 'spearman', 'r2']
    for name, table in point.items():
        for row_idx, result in table.iterrows():
            for metric in metric_names:
                values = np.asarray([sample.iloc[row_idx][metric] for sample in samples[name]], dtype=float)
                valid = values[np.isfinite(values)]
                low, high = np.quantile(valid, [.025, .975]) if len(valid) else (np.nan, np.nan)
                rows.append(dict(model=name, family=result.family, target=result.target,
                    metric=metric, n=result.n, value=result[metric], ci_low=low, ci_high=high,
                    bootstrap_valid=len(valid), comparison=False))
    available = set(predictions)
    comparisons = []
    pools = sorted({name.rsplit('_', 1)[-1] for name in predictions})
    for pool in pools:
        plain, augmented = f'lstm_only_{pool}', f'lstm_plus_combine_{pool}'
        if plain in available and augmented in available:
            comparisons.append((augmented, plain))
    for feature_set in FEATURE_SETS:
        mean_name = f'{feature_set}_mean'
        if mean_name in available:
            comparisons.extend((f'{feature_set}_{pool}', mean_name)
                               for pool in pools if pool != 'mean'
                               and f'{feature_set}_{pool}' in available)
    for left, right in comparisons:
        for row_idx, result in point[left].iterrows():
            for metric in metric_names:
                values = np.asarray([
                    samples[left][sample_idx].iloc[row_idx][metric]
                    - samples[right][sample_idx].iloc[row_idx][metric]
                    for sample_idx in range(len(samples[left]))
                ], dtype=float)
                valid = values[np.isfinite(values)]
                low, high = np.quantile(valid, [.025, .975]) if len(valid) else (np.nan, np.nan)
                rows.append(dict(model=f'{left}-{right}', family=result.family,
                    target=result.target, metric=metric, n=result.n,
                    value=result[metric] - point[right].iloc[row_idx][metric],
                    ci_low=low, ci_high=high, bootstrap_valid=len(valid), comparison=True))
    return pd.DataFrame(rows)


def neural_predict(cfg, ids, by_player, attrs, y, mask, weights, inner, val, test, fold, out,
                   label, seed_index, target_mean, target_std):
    data = import_module('08dataset_and_batching')
    models = import_module('09model')
    train = import_module('10training')
    seed = setup.SEED + 100 * fold + seed_index
    setup.set_seed(seed)
    scaler = FeatureScaler().fit(attrs[inner])
    z = scaler.transform(attrs)
    scalers = data.fit_scalers([ids[i] for i in inner], by_player, z[inner])
    def loader(idx, shuffle=False):
        return DataLoader(data.PlayerDataset(idx, ids, by_player, z, y, mask, weights, scalers),
                          batch_size=cfg['batch_size'], shuffle=shuffle, collate_fn=data.collate)
    model = models.PlayerModel(by_player[ids[0]][0]['x'].shape[1],
                               len(import_module('05rep_tensors').DRILL_IDS), z.shape[1],
                               y.shape[1], cfg).to(setup.DEVICE)
    fit_result = train.fit(model, loader(inner, True), loader(val), cfg)
    pred = train.predict(model, loader(test))
    stem = out / f'{label}_fold{fold}_seed{seed_index}'
    torch.save(model.state_dict(), str(stem) + '.pt')
    pd.DataFrame(fit_result['history']).to_csv(
        str(stem) + '_training_history.csv', index=False)
    state = dict(seed=seed, validation_loss=fit_result['best_validation_loss'],
                 best_validation_loss=fit_result['best_validation_loss'],
                 best_training_loss=fit_result['best_training_loss'],
                 best_epoch=fit_result['best_epoch'], epochs_run=fit_result['epochs_run'],
                 stop_reason=fit_result['stop_reason'], attributes=scaler.state(),
                 channel_mean=scalers[0].tolist(), channel_std=scalers[1].tolist(),
                 attr_mean=scalers[2].tolist(), attr_std=scalers[3].tolist())
    state['targets'] = {'mean': target_mean.tolist(), 'std': target_std.tolist()}
    Path(str(stem) + '_preprocessing.json').write_text(json.dumps(state, indent=2))
    # Evaluate a single held-out player at a time to preserve rep identity and discard padding queries.
    attention = []
    model.eval()
    if cfg['pool'] in ('weighted', 'attention'):
        with torch.no_grad():
            for j in test:
                b = next(iter(loader([j])))
                model(train.to_dev(b))
                w = model.pool.last_weights[0].cpu().numpy()
                if w.ndim == 2:
                    w = w.mean(axis=0)  # all queries are valid in this one-player batch
                for rep, weight in zip(by_player[ids[j]], w):
                    attention.append(dict(nfl_id=ids[j], event_id=rep['event_id'],
                                          drill_id=rep['drill_id'], weight=float(weight)))
        pd.DataFrame(attention).to_csv(str(stem) + '_pool_weights.csv', index=False)
    training_info = {key:state[key] for key in (
        'seed', 'best_validation_loss', 'best_training_loss', 'best_epoch',
        'epochs_run', 'stop_reason')}
    return train.unscale_targets(pred, target_mean, target_std), training_info


def run_evaluation(cfg, output, mode='kfold', ablations=False, n_boot=500):
    cfg = {**setup.CFG, 'min_routes_per_family':setup.MIN_ROUTES,
           'min_reps_per_player':setup.MIN_ROUTE_REPS,
           'prior_routes':100, 'prior_players':15, **cfg}
    load = import_module('02load_data')
    repmod = import_module('05rep_tensors')
    training = import_module('10training')
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    if (output / 'config.json').exists():
        raise FileExistsError(f'{output} already has a run; choose a new --output directory')
    all_reps = repmod.build_reps(import_module('04cleaning_and_kinematics').wr_trk,
                                cfg['T'], cfg['channels'])
    ids, by_player = rookie_player_table(
        all_reps, load.players.nfl_id, cfg['min_reps_per_player'])
    if not ids:
        raise ValueError('No players have enough usable route-drill reps')
    if ablations or cfg.get('require_all_families', False):
        cfg['require_all_families'] = True
        ids = [pid for pid in ids if {r['family_id'] for r in by_player[pid]} == set(setup.FAMILY_ID.values())]
    ids = sorted(ids)
    if not ids:
        raise ValueError('No eligible players after matching drill families')
    context_rows = prepare_rows(load.play, load.players, load.games)
    # Save a reproducible visual check of the rebuilt, unstandardized reps.
    fig = repmod.plot_reps_per_family(all_reps, channels=cfg['channels'])
    fig.savefig(output / 'rep_traces.png', dpi=160, bbox_inches='tight')
    import matplotlib.pyplot as plt
    plt.close(fig)
    a, pick = official_features(ids, load.results, load.players)
    years = load.results.set_index('nfl_id').loc[ids, 'draft_year'].to_numpy()
    folds = make_splits(years, cfg, mode)
    config = dict(cfg=cfg, mode=mode, seed=setup.SEED, ablations=ablations,
                  bootstrap=n_boot, official_columns=OFFICIAL,
                  route_families=setup.ROUTE_FAMS, drill_ids=repmod.DRILL_IDS,
                  targets=ROOKIE_METRICS,
                  target_definition='fold-safe rookie separation z-score',
                  context_reference='inner-training players only; leave-one-player-out for inner-training targets',
                  context_prior_routes=cfg['prior_routes'], context_prior_players=cfg['prior_players'],
                  minimum_separation_observations=cfg['min_routes_per_family'],
                  regular_season_only=load.REGULAR_SEASON_ONLY,
                  versions={m.__name__:m.__version__ for m in [np,pd,torch,scipy,sklearn,matplotlib]},
                  python=platform.python_version(), device=str(setup.DEVICE),
                  source_sha256={str(p.relative_to(setup.DATA_DIR.parent)):
                      hashlib.sha256(p.read_bytes()).hexdigest()
                      for p in [*load.WR_FILES.values(), load.GAMES_PATH]})
    (output / 'config.json').write_text(json.dumps(config, indent=2))
    pd.DataFrame(dict(nfl_id=ids, draft_year=years)).to_csv(output / 'cohort.csv', index=False)
    split_rows = []
    for fold, (tr, te, inner, val) in enumerate(folds):
        for role, indices in [('train', inner), ('validation', val), ('test', te)]:
            split_rows.extend(dict(fold=fold, nfl_id=ids[i], role=role) for i in indices)
    pd.DataFrame(split_rows).to_csv(output / 'folds.csv', index=False)
    shape = (len(ids), len(setup.ROUTE_FAMS))
    variants = build_model_variants(pooling_sweep=ablations)
    config['model_variants'] = variants
    (output / 'config.json').write_text(json.dumps(config, indent=2))
    predictions = {name:np.full(shape, np.nan, dtype=np.float32) for name in variants}
    seed_predictions = {name:np.full((cfg['n_seeds'], *shape), np.nan, dtype=np.float32)
                        for name in variants}
    y_oof = np.zeros(shape, dtype=np.float32)
    mask_oof = np.zeros(shape, dtype=bool)
    count_oof = np.zeros(shape, dtype=np.int32)
    fold_states = []
    training_diagnostics = []
    for fold, (tr, te, inner, val) in enumerate(folds):
        print(f'Evaluation fold {fold + 1}/{len(folds)}: {len(tr)} train, {len(te)} test', flush=True)
        y, mask, counts, reference = build_split_targets(
            context_rows, ids, inner, setup.ROUTE_FAMS,
            min_routes=cfg['min_routes_per_family'],
            prior_routes=cfg['prior_routes'], prior_players=cfg['prior_players'])
        target_mean, target_std = training.fit_target_scaler(y, mask, inner)
        flat_scaled_y = training.scale_targets(y, mask, target_mean, target_std)
        flat_mask = mask.astype(np.float32)
        weights = np.ones_like(flat_scaled_y, dtype=np.float32)
        if (mask[inner].sum(axis=0) < 2).any():
            raise ValueError(f'Fold {fold}: fewer than two inner-training targets for a family')
        y_oof[te], mask_oof[te], count_oof[te] = y[te], mask[te], counts[te]
        state = dict(fold=fold,
                     target_scaler={'mean': target_mean.tolist(), 'std': target_std.tolist()})
        reference.bucket_table().to_csv(output / f'rookie_context_fold{fold}.csv', index=False)
        for name, override in variants.items():
            local_cfg = {**cfg, **override}
            for seed in range(cfg['n_seeds']):
                seed_predictions[name][seed, te], training_info = neural_predict(
                    local_cfg, ids, by_player, a, flat_scaled_y, flat_mask, weights,
                    inner, val, te, fold, output, name, seed, target_mean, target_std)
                training_diagnostics.append(dict(model=name, fold=fold, seed_index=seed,
                                                 **training_info))
            predictions[name][te] = seed_predictions[name][:, te].mean(axis=0)
        fold_states.append(state)
        (output / 'fold_preprocessing.json').write_text(json.dumps(fold_states, indent=2))
        np.savez_compressed(output / 'checkpoint.npz', y=y_oof, mask=mask_oof,
                            counts=count_oof, **predictions)
    for name, pred in predictions.items():
        table = pd.DataFrame(dict(nfl_id=ids))
        for family_idx, family in enumerate(setup.ROUTE_FAMS):
            prefix = f'{family}_{ROOKIE_METRICS[0]}'
            table[f'{prefix}_prediction'] = pred[:, family_idx]
            table[f'{prefix}_target'] = y_oof[:, family_idx]
            table[f'{prefix}_valid'] = mask_oof[:, family_idx]
            table[f'{prefix}_support_count'] = count_oof[:, family_idx]
        table.to_csv(output / f'{name}_oof.csv', index=False)
    for name, pred in seed_predictions.items():
        np.save(output / f'{name}_seed_oof.npy', pred)
    pd.DataFrame(training_diagnostics).to_csv(
        output / 'training_diagnostics.csv', index=False)
    metrics = rookie_intervals(predictions, y_oof, mask_oof, n_boot)
    metrics.to_csv(output / 'metrics.csv', index=False)
    seed_metrics = []
    for name, preds in seed_predictions.items():
        for seed, pred in enumerate(preds):
            table = score_rookie(pred, y_oof, mask_oof)
            table.insert(0, 'seed_index', seed)
            table.insert(0, 'model', name)
            seed_metrics.append(table)
    if seed_metrics:
        pd.concat(seed_metrics).to_csv(output / 'seed_metrics.csv', index=False)
    interpretation(predictions, y_oof, mask_oof, count_oof, ids, pick, a, metrics, output)
    print(metrics.to_string(index=False))
    return metrics


def interpretation(predictions, y, mask, counts, ids, pick, attrs, metrics, output):
    """Held-out residual tables and plots for each family and rookie target."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    rows = []
    for name, pred in predictions.items():
        for i, pid in enumerate(ids):
            for family_idx, family in enumerate(setup.ROUTE_FAMS):
                if mask[i, family_idx]:
                    rows.append(dict(model=name, nfl_id=pid, family=family,
                        target_name=ROOKIE_METRICS[0], draft_pick=pick[i, 0],
                        separation_support_count=int(counts[i, family_idx]),
                        missing_attributes=int((~np.isfinite(attrs[i])).sum()),
                        target=y[i, family_idx], prediction=pred[i, family_idx],
                        residual=y[i, family_idx]-pred[i, family_idx]))
    residuals = pd.DataFrame(rows)
    residuals.to_csv(output / 'residuals.csv', index=False)
    compare = 'lstm_plus_combine_mean'
    sequence_only = 'lstm_only_mean'
    fig, axes = plt.subplots(1, len(setup.ROUTE_FAMS), figsize=(14, 5), squeeze=False)
    for family_idx, family in enumerate(setup.ROUTE_FAMS):
        ax = axes[0, family_idx]
        valid = mask[:, family_idx]
        ax.scatter(predictions[sequence_only][valid, family_idx],
                   predictions[compare][valid, family_idx], s=20)
        ax.set(title=f'{family}: {ROOKIE_METRICS[0]}',
               xlabel=f'{sequence_only} OOF prediction', ylabel=f'{compare} OOF prediction')
    fig.tight_layout()
    fig.savefig(output / 'prediction_comparison.png', dpi=160)
    plt.close(fig)

    fig, axes = plt.subplots(len(setup.ROUTE_FAMS), 2, figsize=(11, 4 * len(setup.ROUTE_FAMS)), squeeze=False)
    for family_idx, family in enumerate(setup.ROUTE_FAMS):
        subset = residuals[(residuals['model'] == compare)
                           & (residuals['family'] == family)]
        for ax, column in zip(axes[family_idx], ['draft_pick', 'separation_support_count']):
            ax.scatter(subset[column], subset['residual'], s=16, alpha=.7)
            ax.axhline(0, color='gray', lw=.6)
            ax.set(xlabel=column, ylabel=f'{family} {ROOKIE_METRICS[0]}: residual')
    fig.suptitle(f'{compare}: held-out residuals')
    fig.tight_layout()
    fig.savefig(output / 'residual_diagnostics.png', dpi=160)
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(15, 6), squeeze=False)
    for metric, ax in zip(['spearman', 'r2'], axes[0]):
        selected = metrics[(metrics['metric'] == metric)
                           & ~metrics['comparison']]
        labels = [f'{r.model}/{r.family}/{r.target}' for r in selected.itertuples()]
        positions = np.arange(len(selected))
        ax.scatter(positions, selected['value'], s=16)
        ax.vlines(positions, selected['ci_low'], selected['ci_high'], alpha=.5)
        ax.axhline(0, color='gray', lw=.6)
        ax.set(title=f'{metric}: player-bootstrap 95% intervals', xticks=positions)
        ax.set_xticklabels(labels, rotation=90, fontsize=6)
    fig.tight_layout()
    fig.savefig(output / 'model_comparison.png', dpi=160)
    plt.close(fig)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=Path(__file__).resolve().parents[1] / 'outputs' / 'evaluation')
    parser.add_argument('--ablations', action='store_true',
                        help='Run all four pooling methods for both LSTM feature sets')
    parser.add_argument('--require-all-families', action='store_true', help='Restrict every model to a matched family-complete cohort')
    parser.add_argument('--mode', choices=['kfold', 'draft_class'], default='kfold')
    parser.add_argument('--folds', type=int, default=setup.CFG['n_folds'])
    parser.add_argument('--epochs', type=int, default=setup.CFG['epochs'])
    parser.add_argument('--seeds', type=int, default=setup.CFG['n_seeds'])
    parser.add_argument('--bootstrap', type=int, default=500)
    parser.add_argument('--min-routes', type=int, default=setup.MIN_ROUTES)
    parser.add_argument('--min-route-reps', type=int, default=setup.MIN_ROUTE_REPS)
    parser.add_argument('--prior-routes', type=int, default=100)
    parser.add_argument('--prior-players', type=int, default=15)
    parser.add_argument('--timesteps', type=int, default=setup.CFG['T'])
    parser.add_argument('--channels', choices=setup.CHANNEL_SETS, default='derived')
    args = parser.parse_args(argv)
    if min(args.epochs, args.seeds, args.min_routes, args.min_route_reps,
           args.prior_routes, args.prior_players) < 1 or args.bootstrap < 0:
        parser.error('epochs, seeds, thresholds and context priors must be positive; bootstrap must be nonnegative')
    cfg = {**setup.CFG, 'epochs':args.epochs, 'n_seeds':args.seeds, 'n_folds':args.folds,
           'min_routes_per_family':args.min_routes, 'min_reps_per_player':args.min_route_reps,
           'prior_routes':args.prior_routes, 'prior_players':args.prior_players,
           'T':args.timesteps, 'channels':setup.CHANNEL_SETS[args.channels],
           'require_all_families':args.require_all_families}
    # Small LSTMs are much faster without CPU thread oversubscription.
    torch.set_num_threads(1)
    run_evaluation(cfg, args.output, args.mode, args.ablations, args.bootstrap)


if __name__ == '__main__':
    main()
