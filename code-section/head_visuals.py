"""Visuals for the two-headed Combine model and its held-out comparison.

AI ASSISTANCE: Codex implemented the architecture and evaluation graphics.
"""

import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
import numpy as np


def plot_head_r2(metrics, cfg, output):
    styles = {
        'lstm_only_mean': ('Tracking only', '#536479', 'o'),
        'inputs_only_mean': ('All 13 inputs only', '#ae5a26', 's'),
        'separate_heads_mean': ('Tracking + 13 inputs, separate heads', '#247975', 'D'),
        'same_head_mean': ('Tracking + 13 inputs, same head', '#305fa8', '^'),
    }
    rows = metrics.loc[metrics.metric.eq('r2') & ~metrics.comparison]
    families = sorted(rows.family.unique())
    centers = np.arange(len(families))
    models = [(name, style) for name, style in styles.items() if name in set(rows.model)]
    fig, ax = plt.subplots(figsize=(10, 5.7))
    fig.subplots_adjust(left=.10, right=.98, top=.79, bottom=.26)
    fig.text(.10, .935, 'Held-out separation R² by route family',
             fontsize=20, fontweight='bold', color='#192737')
    fig.text(.10, .875, 'Empirical Bayes rookie separation  ·  '
             f'{cfg["min_routes_per_family"]}+ valid routes  ·  '
             f'{cfg["n_folds"]} receiver folds  ·  {cfg["n_seeds"]} seeds',
             fontsize=10.5, color='#475569')
    ax.axhline(0, color='#48586a', linewidth=1.1, zorder=1)
    ax.set_axisbelow(True)
    ax.grid(axis='y', color='#d9e1e8', linewidth=.85)
    for offset, (name, (label, color, marker)) in zip(np.linspace(-.26, .26, len(models)), models):
        values = rows.loc[rows.model.eq(name)].set_index('family').loc[families]
        positions = centers + offset
        ax.vlines(positions, values.ci_low, values.ci_high, colors=color, linewidth=1.8)
        for bound in (values.ci_low, values.ci_high):
            ax.hlines(bound, positions - .024, positions + .024, colors=color, linewidth=1.2)
        ax.scatter(positions, values.value, color=color, marker=marker, s=43, zorder=3, label=label)
    counts = rows.loc[rows.model.eq(models[0][0])].set_index('family').loc[families, 'n']
    ax.set_xticks(centers, [f'{family.title()} (n={n})' for family, n in zip(families, counts)])
    ax.set_xlim(-.55, len(families) - .45)
    ax.set_ylabel('Held-out R²')
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.tick_params(length=0, pad=7)
    ax.legend(loc='upper center', bbox_to_anchor=(.5, -.18), ncol=2, frameon=False, fontsize=10)
    fig.text(.10, .048, 'Whiskers show 95% receiver bootstrap intervals.',
             fontsize=9.5, color='#475569')
    fig.savefig(output / 'held-out-r2.png', dpi=200, facecolor='white')
    plt.close(fig)


def plot_architecture(cfg, output):
    fig, ax = plt.subplots(figsize=(10, 6.5))
    ax.set(xlim=(0, 10), ylim=(0, 6.5))
    ax.axis('off')
    fig.subplots_adjust(left=.04, right=.96, bottom=.04, top=.96)

    def box(x, y, title, detail, color, width=4.1):
        rect = FancyBboxPatch((x - width / 2, y - .32), width, .64,
                              boxstyle='round,pad=.04', facecolor=color, edgecolor='#ccd5df')
        ax.add_patch(rect)
        ax.text(x, y + .10, title, ha='center', va='center',
                fontsize=11, fontweight='bold', color='#192737')
        ax.text(x, y - .13, detail, ha='center', va='center', fontsize=9, color='#475569')

    def arrow(x, top, bottom, to_x=None):
        ax.annotate('', xy=(x if to_x is None else to_x, bottom), xytext=(x, top),
                    arrowprops={'arrowstyle': '-|>', 'color': '#52657a', 'lw': 1.3})

    ax.text(.25, 6.19, 'Two-headed Combine model', fontsize=21,
            fontweight='bold', color='#192737')
    ax.text(.25, 5.83, 'One joint prediction per route family', fontsize=11, color='#475569')
    tracking, measures, merged = '#eaf0f9', '#e7f3f0', '#f1f3f7'
    box(2.55, 5.10, 'Combine tracking', 'WR route drills and 40-yard dash', tracking)
    box(7.45, 5.10, '13 Combine and NGS inputs', 'Measurements, test results, and college production', measures)
    box(2.55, 4.08, 'Shared LSTM and mean pooling',
        f'{cfg["T"]} steps per rep · {cfg["hidden"]}-value receiver vector', tracking)
    box(7.45, 4.08, 'Impute and standardize', '13 values and 13 missingness flags', measures)
    box(2.55, 3.06, 'Nonlinear tracking head', '3 tracking scores', tracking)
    box(7.45, 3.06, 'Linear measurement head', '3 measurement adjustments', measures)
    for x in (2.55, 7.45):
        arrow(x, 4.75, 4.44)
        arrow(x, 3.73, 3.42)
        arrow(x, 2.71, 2.30, 4.35 if x < 5 else 5.65)
    box(5, 1.91, 'Add the two scores within each family', 'Undo training-fold target standardization', merged, 5.1)
    arrow(5, 1.56, 1.24)
    box(5, .88, 'Predicted empirical Bayes separation', 'Break · Short · Vertical', merged, 5.1)
    ax.text(.25, .12, f'Joint training uses receiver–family targets with {cfg["min_routes_per_family"]}+ valid rookie separation measurements.',
            fontsize=9, color='#475569')
    fig.savefig(output / 'separate-head-architecture.png', dpi=200, facecolor='white')
    plt.close(fig)
