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
from torch.utils.data import DataLoader

# The code that actually runs all of the setup code from prior files to make the datasets, train the model, and evaluate its performance

setup = import_module('01setup')
targets = import_module('06targets')
make_splits = import_module('11cross_validation').make_splits

OFFICIAL = ['forty', 'three_cone', 'short_shuttle', 'vertical', 'broad_jump',
            'combine_height', 'combine_weight']
EXTRA_OFFICIAL_SCORES = ['ten_yd_split', 'bench_reps']
EXTENDED_FEATURE_SET = 'lstm_plus_all_combine_scores'
COLLEGE_FEATURE_SET = 'lstm_plus_combine_and_college_production'
COLLEGE_PRODUCTION = 'ngs_college_production_score'
ALL_INPUTS = OFFICIAL + EXTRA_OFFICIAL_SCORES + [
    'hand_size', 'arm_length', 'wing_span', COLLEGE_PRODUCTION,
]
HEAD_COMPARISON = {
    'lstm_only': {'use_attrs': False},
    'inputs_only': {'use_attrs': True, 'attributes_only': True},
    'separate_heads': {'use_attrs': True, 'separate_attribute_head': True},
    'same_head': {'use_attrs': True},
}
ROOKIE_METRICS = ['separation_z']
POOLING_METHODS = ('mean', 'max', 'weighted', 'attention')
FEATURE_SETS = {
    'lstm_only': {'use_attrs': False},
    'lstm_plus_combine': {'use_attrs': True},
}


def build_model_variants(pooling_sweep=False, all_combine_scores=False,
                         college_production=False, head_comparison=False):
    '''Defines the models we are using, pooling_sweep = True means to do all 4 pooling types'''
    pools = POOLING_METHODS if pooling_sweep else ('mean',)
    feature_sets = FEATURE_SETS
    if head_comparison:
        feature_sets = HEAD_COMPARISON
    elif college_production:
        feature_sets = {
            EXTENDED_FEATURE_SET: {'use_attrs': True},
            COLLEGE_FEATURE_SET: {'use_attrs': True},
        }
    elif all_combine_scores:
        feature_sets = {
            'lstm_plus_combine': FEATURE_SETS['lstm_plus_combine'],
            EXTENDED_FEATURE_SET: {'use_attrs': True},
        }
    else:
        feature_sets = {name: HEAD_COMPARISON[name] for name in ('lstm_only', 'separate_heads')}
    return {
        f'{feature_set}_{pool}': {**feature_cfg, 'pool': pool}
        for feature_set, feature_cfg in feature_sets.items()
        for pool in pools
    }


class FeatureScaler:
    """Processes optional official Combine/body attributes for addition after the LSTM part of the architecture.
    Runs before the model but only adds to player vectors if its an LSTM + Combine measurements model type.

    Fit on inner-training players: impute missing values with training medians,
    append missingness indicators, and standardize the resulting features.

    AI ASSISTANCE: defined impute, transform, and state, suggested defining the set of functions into a class.
    Used AI to make sure additional information mapped correctly with the LSTM vector outputs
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


def official_features(ids, results, players, columns=OFFICIAL):
    """Align combine measurements and draft pick with nfl_ids"""
    a = results.set_index('nfl_id').reindex(ids)[columns].to_numpy(dtype=float)
    pick = players.set_index('nfl_id').reindex(ids)[['draft_overall_pick']].to_numpy(dtype=float)
    return a, pick


def rookie_player_table(reps, roster_ids, min_route_reps, require_all_families=False):
    """Keep eligible Combine players, optionally requiring every drill family."""
    route_id = setup.FAMILY_ID['route']
    by_player = {}
    for rep in reps:
        by_player.setdefault(rep['nfl_id'], []).append(rep)
    ids = sorted(pid for pid in set(roster_ids) & set(by_player)
                 if sum(rep['family_id'] == route_id for rep in by_player[pid]) >= min_route_reps)
    if require_all_families:
        required = set(setup.FAMILY_ID.values())
        ids = [pid for pid in ids
               if required.issubset({rep['family_id'] for rep in by_player[pid]})]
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
    metric_names = ['mae', 'rmse', 'r2']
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
        separate = f'separate_heads_{pool}'
        for other in (plain, f'inputs_only_{pool}', f'same_head_{pool}'):
            if separate in available and other in available:
                comparisons.append((separate, other))
        if plain in available and augmented in available:
            comparisons.append((augmented, plain))
        extended = f'{EXTENDED_FEATURE_SET}_{pool}'
        if extended in available and augmented in available:
            comparisons.append((extended, augmented))
        college = f'{COLLEGE_FEATURE_SET}_{pool}'
        if college in available and extended in available:
            comparisons.append((college, extended))
    for feature_set in dict.fromkeys(name.rsplit('_', 1)[0] for name in predictions):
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


def neural_predict(cfg, ids, by_player, attrs, y, mask, inner, val, test, fold, fold_dir,
                   label, seed_index, target_mean, target_std):
    """The function that actually orchestrates all of the data creation, model creation, and training code defined in other files
    One invocation equals the orchestration of one model, fold, and seed.
    
    AI ASSISTANCE: Set up history saving so we can inspect the progress of models and determine if more epochs will help"""

    data = import_module('08dataset_and_batching')
    models = import_module('09model')
    train = import_module('10training')
    seed = setup.SEED + 100 * fold + seed_index
    setup.set_seed(seed)
    # Process the combine measureable data
    scaler = FeatureScaler().fit(attrs[inner])
    z = scaler.transform(attrs)
    scalers = data.fit_scalers([ids[i] for i in inner], by_player, z[inner])
    # get the DataLoader that PyTorch likes from PlayerDataset
    def loader(idx, shuffle=False):
        return DataLoader(data.PlayerDataset(idx, ids, by_player, z, y, mask, scalers),
                          batch_size=cfg['batch_size'], shuffle=shuffle, collate_fn=data.collate)
    # Define the models
    model = models.PlayerModel(by_player[ids[0]][0]['x'].shape[1],
                               len(import_module('05rep_tensors').DRILL_IDS), z.shape[1],
                               y.shape[1], cfg).to(setup.DEVICE)
    fit_result = train.fit(model, loader(inner, True), loader(val), cfg)
    pred = train.predict(model, loader(test)) if len(test) else np.empty((0, y.shape[1]))
    stem = fold_dir / f'{label}_seed{seed_index}'
    pd.DataFrame(fit_result['history']).to_csv(
        str(stem) + '_training_history.csv', index=False)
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
    if cfg.get('save_model'):
        torch.save(dict(state_dict={k: v.detach().cpu() for k, v in model.state_dict().items()},
                        cfg=cfg, drill_ids=import_module('05rep_tensors').DRILL_IDS,
                        scaler_state=scaler.state(),
                        dataset_scalers=[v.tolist() for v in scalers],
                        target_mean=target_mean.tolist(), target_std=target_std.tolist(),
                        target_families=setup.ROUTE_FAMS,
                        train_receiver_ids=[int(ids[i]) for i in inner],
                        validation_receiver_ids=[int(ids[i]) for i in val],
                        best_epoch=fit_result['best_epoch'], seed=seed),
                   str(stem) + '.pt')
    training_info = dict(
        seed=seed,
        best_validation_loss=fit_result['best_validation_loss'],
        best_training_loss=fit_result['best_training_loss'],
        best_epoch=fit_result['best_epoch'],
        epochs_run=fit_result['epochs_run'],
        stop_reason=fit_result['stop_reason'])
    return train.unscale_targets(pred, target_mean, target_std), training_info


def run_evaluation(cfg, output, ablations=False, n_boot=500, all_combine_scores=False,
                   college_production=False, head_comparison=False):
    """Orchestrates the full run using code defined previously.

    - builds the eligible player cohort and fold-specific targets 
    - trains each feature/pooling variant for every fold and seed 
    - combines predictions from the outer test folds to calculate family-level scores/bootstraps intervals

    Returns a dataframe that is used for analysis and visualization

    AI ASSISTANCE: First draft done by hand, then worked collaboratively, AI primarily used for: 
    - hardening 
    - fixing piping issues when pulling in code from other files
    - navigating errors when dealing with kfolds and masks
    """
    main_model = not (ablations or all_combine_scores or college_production)
    default_min_routes = setup.MIN_ROUTES if main_model or ablations else 20
    cfg = {**setup.CFG, 'min_routes_per_family':default_min_routes, 'save_model':main_model,
           'min_reps_per_player':setup.MIN_ROUTE_REPS,
           'prior_routes':100, 'prior_players':15, 'target':'empirical-bayes', **cfg}
    if cfg['target'] != 'empirical-bayes':
        raise ValueError('The prediction vector uses empirical-bayes separation')
    matplotlib.use('Agg')
    load = import_module('02load_data')
    repmod = import_module('05rep_tensors')
    training = import_module('10training')
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    if (output / 'config.json').exists():
        raise FileExistsError(f'{output} already has a run; choose a new --output directory') # AI ASSISTANCE: hardened folder/file creation
    analysis_dir = output / 'analysis'
    folds_dir = output / 'folds'
    analysis_dir.mkdir()
    folds_dir.mkdir()
    all_reps = repmod.build_reps(import_module('04cleaning_and_kinematics').wr_trk,
                                cfg['T'], cfg['channels'])
    # Start with players meeting the route-rep minimum; a complete-family cohort is optional.
    ids, by_player = rookie_player_table(
        all_reps, load.players.nfl_id, cfg['min_reps_per_player'],
        cfg.get('require_all_families', False))
    ids = sorted(ids)
    if not ids:
        raise ValueError('No eligible players after matching drill families')
    # Keep raw rows so rookie targets can be rebuilt using each fold's training players.
    context_rows = targets.prepare_rows(load.play, load.players, load.games)
    # Save a reproducible visual check of the rebuilt, unstandardized reps.
    fig = repmod.plot_reps_per_family(all_reps, channels=cfg['channels'])
    fig.savefig(output / 'rep_traces.png', dpi=160, bbox_inches='tight')
    import matplotlib.pyplot as plt
    plt.close(fig)
    official_columns = (OFFICIAL + EXTRA_OFFICIAL_SCORES
                        if all_combine_scores or college_production else OFFICIAL)
    if main_model or ablations:
        official_columns = ALL_INPUTS
    columns = official_columns + [COLLEGE_PRODUCTION] if college_production else official_columns
    a, pick = official_features(ids, load.results, load.players, columns)
    years = load.results.set_index('nfl_id').loc[ids, 'draft_year'].to_numpy()
    folds = make_splits(years, cfg)
    config = dict(cfg=cfg, mode='kfold', seed=setup.SEED, ablations=ablations,
                  bootstrap=n_boot, official_columns=official_columns,
                  route_families=setup.ROUTE_FAMS, route_family_mapping=targets.ROUTE_FAMILY,
                  drill_ids=repmod.DRILL_IDS,
                  targets=ROOKIE_METRICS,
                  target_definition='fold-safe empirical Bayes rookie separation z-score',
                  evaluation_outcome='fold-safe empirical Bayes rookie separation z-score',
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
    pd.DataFrame(dict(nfl_id=ids, draft_year=years)).to_csv(
        analysis_dir / 'cohort.csv', index=False)

    shape = (len(ids), len(setup.ROUTE_FAMS))
    variants = build_model_variants(
        pooling_sweep=ablations, all_combine_scores=all_combine_scores,
        college_production=college_production, head_comparison=head_comparison)
    columns_by_feature_set = {
        'lstm_only': [],
        'lstm_plus_combine': OFFICIAL,
        'inputs_only': ALL_INPUTS,
        'separate_heads': ALL_INPUTS,
        'same_head': ALL_INPUTS,
        EXTENDED_FEATURE_SET: official_columns,
        COLLEGE_FEATURE_SET: columns,
    }
    config['model_variants'] = variants
    config['official_columns_by_model'] = {
        name: columns_by_feature_set[name.rsplit('_', 1)[0]] for name in variants
    }
    attrs_by_model = {
        name: a[:, :len(model_columns)]
        for name, model_columns in config['official_columns_by_model'].items()
    }
    (output / 'config.json').write_text(json.dumps(config, indent=2))

    # Fill each player's prediction only when they are in that fold's held-out test set.
    predictions = {name:np.full(shape, np.nan, dtype=np.float32) for name in variants}
    seed_predictions = {name:np.full((cfg['n_seeds'], *shape), np.nan, dtype=np.float32)
                        for name in variants}
    y_oof = np.zeros(shape, dtype=np.float32)
    mask_oof = np.zeros(shape, dtype=bool)
    count_oof = np.zeros(shape, dtype=np.int32)
    prior_oof = np.full(shape, np.nan, dtype=np.float32)
    observed_oof = np.zeros(shape, dtype=np.float32)
    for fold, (tr, te, inner, val) in enumerate(folds):
        fold_dir = folds_dir / f'fold_{fold + 1:02d}'
        fold_dir.mkdir()
        split_rows = []
        for role, indices in [('train', inner), ('validation', val), ('test', te)]:
            split_rows.extend(dict(nfl_id=ids[i], role=role) for i in indices)
        pd.DataFrame(split_rows).to_csv(fold_dir / 'membership.csv', index=False)
        training_diagnostics = []
        print(f'Evaluation fold {fold + 1}/{len(folds)}: {len(tr)} train, {len(te)} test', flush=True)
        # Fit target references and target scaling on inner-training players only.
        observed, mask, counts, reference, eb = targets.build_fold_targets(
            context_rows, ids, inner, setup.ROUTE_FAMS,
            min_routes=cfg['min_routes_per_family'],
            prior_routes=cfg['prior_routes'], prior_players=cfg['prior_players'],
            empirical_bayes=True)
        labels = eb['labels']
        if (mask[inner].sum(axis=0) < 2).any():
            raise ValueError(f'Fold {fold}: fewer than two inner-training targets for a family')
        target_mean, target_std = training.fit_target_scaler(labels, mask, inner)
        flat_scaled_y = training.scale_targets(labels, mask, target_mean, target_std)
        flat_mask = mask.astype(np.float32)
        y_oof[te], mask_oof[te], count_oof[te] = labels[te], mask[te], counts[te]
        observed_oof[te] = observed[te]
        state = dict(fold=fold,
                     target_scaler={'mean': target_mean.tolist(), 'std': target_std.tolist()},
                     empirical_bayes_priors=eb['priors'])
        prior_oof[te] = [eb['priors'][family]['mean'] for family in setup.ROUTE_FAMS]
        reference.bucket_table().to_csv(fold_dir / 'rookie_context.csv', index=False)
        # Compare every variant and seed on this fold's same splits and target values.
        for name, override in variants.items():
            local_cfg = {**cfg, **override}
            model_attrs = attrs_by_model[name] if override['use_attrs'] else a[:, :len(OFFICIAL)]
            for seed in range(cfg['n_seeds']):
                # neural_predict trains one model/seed and returns predictions for this test fold.
                seed_predictions[name][seed, te], training_info = neural_predict(
                    local_cfg, ids, by_player, model_attrs, flat_scaled_y, flat_mask,
                    inner, val, te, fold, fold_dir, name, seed, target_mean, target_std)
                training_diagnostics.append(dict(model=name, fold=fold, seed_index=seed,
                                                 **training_info))
            predictions[name][te] = seed_predictions[name][:, te].mean(axis=0)
        pd.DataFrame(training_diagnostics).to_csv(
            fold_dir / 'training_diagnostics.csv', index=False)
        (fold_dir / 'preprocessing.json').write_text(json.dumps(state, indent=2))
        # Preserve completed OOF predictions in case a later fold fails.
        np.savez_compressed(analysis_dir / 'checkpoint.npz', y=y_oof, mask=mask_oof,
                            counts=count_oof, **predictions)
    # All outer-test predictions are now stitched together; score models on these OOF results.
    for name, pred in predictions.items():
        table = pd.DataFrame(dict(nfl_id=ids))
        for family_idx, family in enumerate(setup.ROUTE_FAMS):
            prefix = f'{family}_{ROOKIE_METRICS[0]}'
            table[f'{prefix}_prediction'] = pred[:, family_idx]
            table[f'{prefix}_target'] = np.where(mask_oof[:, family_idx], y_oof[:, family_idx], np.nan)
            table[f'{prefix}_valid'] = mask_oof[:, family_idx]
            table[f'{prefix}_support_count'] = count_oof[:, family_idx]
            table[f'{prefix}_observed'] = np.where(
                mask_oof[:, family_idx], observed_oof[:, family_idx], np.nan)
        table.to_csv(analysis_dir / f'{name}_oof.csv', index=False)
    baseline = rookie_intervals({'family_prior': prior_oof}, y_oof, mask_oof, n_boot)
    baseline.to_csv(output / 'family_prior_metrics.csv', index=False)
    for name, pred in seed_predictions.items():
        np.save(analysis_dir / f'{name}_seed_oof.npy', pred)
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
        pd.concat(seed_metrics).to_csv(analysis_dir / 'seed_metrics.csv', index=False)
    interpretation(
        predictions, y_oof, mask_oof, count_oof, ids, pick, attrs_by_model, metrics, output, analysis_dir)
    if main_model:
        from head_visuals import plot_architecture, plot_head_r2
        plot_head_r2(metrics, cfg, output)
        plot_architecture(cfg, output)
    print(metrics.to_string(index=False))
    return metrics


def interpretation(predictions, y, mask, counts, ids, pick, attrs_by_model, metrics, output, analysis_dir):
    """Write held-out residuals and the model R² comparison plot.

    AI ASSISTANCE: built collaboratively with an agent to improve visualization quality (color choice, spacing, bracketing)"""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    rows = []
    for name, pred in predictions.items():
        missing_attributes = (~np.isfinite(attrs_by_model[name])).sum(axis=1)
        for i, pid in enumerate(ids):
            for family_idx, family in enumerate(setup.ROUTE_FAMS):
                if mask[i, family_idx]:
                    rows.append(dict(model=name, nfl_id=pid, family=family,
                        target_name=ROOKIE_METRICS[0], draft_pick=pick[i, 0],
                        separation_support_count=int(counts[i, family_idx]),
                        missing_attributes=int(missing_attributes[i]),
                        target=y[i, family_idx], prediction=pred[i, family_idx],
                        residual=y[i, family_idx]-pred[i, family_idx]))
    residuals = pd.DataFrame(rows)
    residuals.to_csv(analysis_dir / 'residuals.csv', index=False)
    selected = metrics[(metrics['metric'] == 'r2') & ~metrics['comparison']]
    pools = [name.rsplit('_', 1)[1] for name in selected['model'].unique()]
    pools = [pool for pool in POOLING_METHODS if pool in pools]
    pool_labels = {
        'mean': 'Mean',
        'max': 'Max',
        'weighted': 'Weighted',
        'attention': 'Self-attention',
    }
    pool_colors = {
        'mean': '#0072B2',
        'max': '#E69F00',
        'weighted': '#009E73',
        'attention': '#CC79A7',
    }
    feature_labels = {
        'lstm_only': 'LSTM only',
        'lstm_plus_combine': 'LSTM + Combine results',
        'inputs_only': 'All 13 inputs only',
        'separate_heads': 'Tracking + 13 inputs, separate heads',
        'same_head': 'Tracking + 13 inputs, same head',
        EXTENDED_FEATURE_SET: 'LSTM + all official Combine scores',
        COLLEGE_FEATURE_SET: 'LSTM + Combine + college production',
    }
    families = setup.ROUTE_FAMS
    family_stride = 1.2
    feature_gap = 1.0
    feature_width = len(families) * family_stride
    pool_offsets = (np.linspace(-0.3, 0.3, len(pools)) if len(pools) > 1
                    else np.zeros(len(pools)))
    feature_centers = {}
    plotted_sets = {model.rsplit('_', 1)[0] for model in selected['model']}
    active_feature_sets = [name for name in feature_labels if name in plotted_sets]
    for feature_index, feature_set in enumerate(active_feature_sets):
        start = feature_index * (feature_width + feature_gap)
        feature_centers[feature_set] = [
            start + family_index * family_stride
            for family_index in range(len(families))
        ]

    fig, ax = plt.subplots(figsize=(13, 6))
    added_legend_labels = set()
    for feature_set, centers in feature_centers.items():
        for family_index, family in enumerate(families):
            for pool_index, pool in enumerate(pools):
                model_name = f'{feature_set}_{pool}'
                row = selected[
                    (selected['model'] == model_name) & (selected['family'] == family)]
                if row.empty:
                    continue
                result = row.iloc[0]
                position = centers[family_index] + pool_offsets[pool_index]
                color = pool_colors[pool]
                label = pool_labels[pool] if pool not in added_legend_labels else '_nolegend_'
                ax.scatter(position, result['value'], color=color, s=32, label=label, zorder=3)
                ax.vlines(position, result['ci_low'], result['ci_high'],
                          color=color, alpha=.75, linewidth=1.2, zorder=2)
                added_legend_labels.add(pool)

    ax.axhline(0, color='gray', lw=.6)
    block_edges = {}
    for feature_set, centers in feature_centers.items():
        start, end = centers[0] - .45, centers[-1] + .45
        block_edges[feature_set] = (start, end)
        bracket_y = -.24
        bracket_transform = ax.get_xaxis_transform()
        ax.plot([start, end], [bracket_y, bracket_y], color='black', lw=.8,
                transform=bracket_transform, clip_on=False)
        ax.plot([start, start], [bracket_y, bracket_y + .035], color='black', lw=.8,
                transform=bracket_transform, clip_on=False)
        ax.plot([end, end], [bracket_y, bracket_y + .035], color='black', lw=.8,
                transform=bracket_transform, clip_on=False)
        ax.text((start + end) / 2, bracket_y - .045, feature_labels[feature_set],
                ha='center', va='top', transform=bracket_transform)

    for left, right in zip(active_feature_sets, active_feature_sets[1:]):
        separator = (block_edges[left][1] + block_edges[right][0]) / 2
        ax.axvline(separator, color='#666666', linestyle=':', linewidth=1.2)
    tick_positions = [
        center
        for centers in feature_centers.values()
        for center in centers
    ]
    tick_labels = [family.replace('_', ' ').title()
                   for _ in feature_centers for family in families]
    ax.set_xticks(tick_positions)
    ax.set_xticklabels(tick_labels)
    ax.tick_params(axis='x', length=0, pad=6)
    ax.set_xlim(block_edges[active_feature_sets[0]][0] - .1, block_edges[active_feature_sets[-1]][1] + .1)
    ax.set_ylabel('R²')
    ax.set_title('R² by route family (player-bootstrap 95% intervals)')
    fig.subplots_adjust(left=.08, right=.82, bottom=.36, top=.9)
    if added_legend_labels:
        ax.legend(title='Pooling method', loc='upper left', bbox_to_anchor=(1.02, 1))
    fig.savefig(output / 'model_comparison.png', dpi=160)
    plt.close(fig)


