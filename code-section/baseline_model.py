import numpy as np
import torch
import torch.nn as nn
from importlib import import_module
from pathlib import Path
from sklearn.model_selection import train_test_split

targets = import_module('06targets')


baseline_measurements = [
    'forty', 'three_cone', 'short_shuttle', 'vertical', 'broad_jump',
    'combine_height', 'combine_weight',
]


def pull_official_features(wr_only_results):
    if wr_only_results['nfl_id'].duplicated().any():
        raise ValueError('Expected one results row per nfl_id')
    missing = set(baseline_measurements) - set(wr_only_results.columns)
    if missing:
        raise ValueError(f'Missing Combine measurements: {sorted(missing)}')
    return wr_only_results.set_index('nfl_id')[baseline_measurements].sort_index()


def scale_features(train_x, all_x):
    """Impute and standardize from training players only; append missing-value flags."""
    medians = np.zeros(train_x.shape[1], dtype=float)
    for column in range(train_x.shape[1]):
        observed = train_x[np.isfinite(train_x[:, column]), column]
        if len(observed):
            medians[column] = np.median(observed)

    def impute_and_flag(x):
        missing = ~np.isfinite(x)
        values = np.where(missing, medians, x)
        return np.concatenate([values, missing.astype(float)], axis=1)

    train_values = impute_and_flag(train_x)
    all_values = impute_and_flag(all_x)
    mean = train_values.mean(axis=0)
    std = train_values.std(axis=0)
    std[std < 1e-6] = 1.
    return ((all_values - mean) / std).astype(np.float32)


def scale_targets(y, mask, train_indices):
    means = np.zeros(y.shape[1], dtype=np.float32)
    stds = np.ones(y.shape[1], dtype=np.float32)
    for output in range(y.shape[1]):
        observed = train_indices[mask[train_indices, output]]
        if not len(observed):
            raise ValueError(f'No training targets for output {output}')
        means[output] = y[observed, output].mean()
        stds[output] = max(y[observed, output].std(), 1e-6)
    scaled = np.where(mask, (y - means) / stds, 0.).astype(np.float32)
    return scaled, means, stds


class DenseBaseline(nn.Module):
    def __init__(self, n_inputs, n_outputs, hidden=32, dropout=0.3):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Linear(n_inputs, hidden),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, n_outputs),
        )

    def forward(self, x):
        return self.layers(x)


def masked_mse(prediction, target, mask):
    counts = mask.sum(dim=0)
    observed_outputs = counts > 0
    if not observed_outputs.any():
        raise ValueError('Training split has no observed targets')
    per_output = (((prediction - target) ** 2) * mask).sum(dim=0) / counts.clamp(min=1)
    return per_output[observed_outputs].mean()


def r2_with_bootstrap(actual, predicted, rng, n_boot):
    total = ((actual - actual.mean()) ** 2).sum()
    point = 1. - ((actual - predicted) ** 2).sum() / total if total > 0 else np.nan
    samples = []
    for _ in range(n_boot):
        indices = rng.integers(len(actual), size=len(actual))
        sample_actual, sample_predicted = actual[indices], predicted[indices]
        sample_total = ((sample_actual - sample_actual.mean()) ** 2).sum()
        if sample_total > 0:
            samples.append(1. - ((sample_actual - sample_predicted) ** 2).sum() / sample_total)
    if samples:
        low, high = np.quantile(samples, [.025, .975])
    else:
        low, high = np.nan, np.nan
    return float(point), float(low), float(high)


def train_baseline(wr_only_results, rookie_rows, route_families, min_routes=20,
                   test_size=0.2, epochs=200, seed=0, n_boot=500):
    feature_table = pull_official_features(wr_only_results)
    ids = feature_table.index.to_numpy()
    if len(ids) < 2:
        raise ValueError('At least two players with Combine results are required')
    train_indices, test_indices = train_test_split(
        np.arange(len(ids)), test_size=test_size, random_state=seed)
    if len(train_indices) < 2:
        raise ValueError('At least two training players are required for fold-safe targets')

    y, mask, _, _ = targets.build_split_targets(
        rookie_rows, ids, train_indices, route_families, min_routes=min_routes)
    if not mask[test_indices].any():
        raise ValueError('Test split has no eligible rookie targets')

    x = scale_features(
        feature_table.to_numpy(dtype=float)[train_indices],
        feature_table.to_numpy(dtype=float))
    scaled_y, target_mean, target_std = scale_targets(y, mask, train_indices)

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    torch.manual_seed(seed)
    model = DenseBaseline(x.shape[1], y.shape[1]).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-2)
    train_x = torch.tensor(x[train_indices], dtype=torch.float32, device=device)
    train_y = torch.tensor(scaled_y[train_indices], dtype=torch.float32, device=device)
    train_mask = torch.tensor(mask[train_indices], dtype=torch.float32, device=device)

    for epoch in range(1, epochs + 1):
        model.train()
        optimizer.zero_grad()
        loss = masked_mse(model(train_x), train_y, train_mask)
        loss.backward()
        optimizer.step()
        if epoch == 1 or epoch % 25 == 0 or epoch == epochs:
            print(f'Epoch {epoch}/{epochs}: train loss {loss.item():.4f}')

    model.eval()
    with torch.no_grad():
        test_x = torch.tensor(x[test_indices], dtype=torch.float32, device=device)
        prediction = model(test_x).cpu().numpy() * target_std + target_mean

    r2_results = []
    rng = np.random.default_rng(seed)
    for output, family in enumerate(route_families):
        valid = mask[test_indices, output]
        if valid.any():
            actual = y[test_indices[valid], output]
            predicted = prediction[valid, output]
            mae = np.abs(actual - predicted).mean()
            rmse = np.sqrt(np.mean((actual - predicted) ** 2))
            r2, low, high = r2_with_bootstrap(actual, predicted, rng, n_boot)
            print(f'{family}: n={valid.sum()}, MAE={mae:.4f}, RMSE={rmse:.4f}, '
                  f'R2={r2:.4f} (95% bootstrap CI {low:.4f}, {high:.4f})')
        else:
            r2, low, high = np.nan, np.nan, np.nan
        r2_results.append((family, r2, low, high))

    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    labels = [result[0] for result in r2_results]
    values = np.asarray([result[1] for result in r2_results])
    low = np.asarray([result[2] for result in r2_results])
    high = np.asarray([result[3] for result in r2_results])
    positions = np.arange(len(labels))
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.scatter(positions, values, s=24)
    ax.vlines(positions, low, high, alpha=.5)
    for position, value in zip(positions, values):
        if np.isfinite(value):
            ax.annotate(f'{value:.3f}', (position, value), xytext=(0, 7),
                        textcoords='offset points', ha='center', va='bottom')
    ax.axhline(0, color='gray', lw=.6)
    ax.set(title='Combine-only dense baseline: test R2 (player-bootstrap 95% intervals)',
           ylabel='R2', xticks=positions)
    ax.set_xticklabels(labels)
    fig.tight_layout()
    output = Path(__file__).resolve().parents[1] / 'outputs' / 'baseline_model_r2.png'
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=160)
    plt.close(fig)
    print(f'R2 plot saved to {output}')

    return model, ids[test_indices], prediction, y[test_indices], mask[test_indices]


def main():
    setup = import_module('01setup')
    load = import_module('02load_data')
    rookie_rows = targets.prepare_rows(load.play, load.players, load.games)
    train_baseline(load.results, rookie_rows, setup.ROUTE_FAMS,
                   min_routes=setup.MIN_ROUTES, seed=setup.SEED)


if __name__ == '__main__':
    main()
