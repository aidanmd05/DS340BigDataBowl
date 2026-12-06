# Code-section pipeline

Python 3.9+ is supported. Install the direct runtime dependencies in an isolated environment:

```sh
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
```

Run from the repository root:

```sh
# Load, audit, clean, and build tracking reps without starting training.
.venv/bin/python code-section/run_sections.py --through 5

# Main two-headed model and tracking-only baseline.
.venv/bin/python code-section/run_sections.py --evaluate neural --output outputs/neural

# Four head layouts on the same folds and empirical Bayes targets.
.venv/bin/python code-section/run_sections.py --evaluate head-comparison --seeds 2 --output outputs/main_two_headed_model

# Historical 2 x 4 feature-set/pooling comparison with smoke-test settings.
.venv/bin/python code-section/run_sections.py --evaluate ablations --folds 2 --epochs 2 --seeds 1 --bootstrap 20 --output outputs/smoke

# Focused correctness checks (requires local data).
.venv/bin/python -m unittest discover -s tests -v
```

Use a fresh output directory for each evaluation. The main `--evaluate neural`
run compares tracking alone with the two-headed model. Both use mean pooling.
The two-headed model adds a nonlinear tracking score to a linear score from
13 Combine and NGS inputs for each route family. The encoder and both heads
train jointly. Training and held-out scoring use fold-safe empirical Bayes
rookie separation. A receiver–family target needs at least one valid rookie
separation measurement. Use `--min-routes 20` to restore the earlier cutoff.

`--evaluate head-comparison` adds inputs-only and shared-head models on the same
folds, validation players, seeds, and targets. Both main evaluation modes export
a held-out R² chart, a two-head architecture diagram, and fold checkpoints.
`metrics.csv` includes scores and paired contrasts.

The historical `--evaluate ablations` mode retains the original seven-input
comparison and evaluates mean, max, learned-weight, and self-attention pooling
on receivers with both sprint and route reps. Its default cutoff stays at 20.

`run_sections.py --help` lists `--min-route-reps`, `--timesteps`, `--epochs`,
and `--seeds`. Tracking channels come from `01setup.py`.
Each invocation rebuilds reps, targets, the cohort, and splits from its configuration;
changing an imported `CFG` alone does not update notebook-style module globals.
Python callers can use `run_cv` in `11cross_validation.py` to retrieve out-of-fold predictions.

## Data-only rookie contextual targets

Prepare outcomes for future Combine-sequence/LSTM/attention work, without importing
tracking, training a model, or running evaluation:

```sh
.venv/bin/python code-section/06targets.py
# Use --output with a fresh directory for another run.
.venv/bin/python -m unittest discover -s tests -p test_rookie_context.py -v
```

This standalone path reads **only** `wr_only_play.csv`, `wr_only_players.csv`, and
`games.csv`. The reference is all regular-season WR routes from every available
season in the WR extract, including second/third seasons and the scored players.
Only regular-season plays with `season == draft_year` are scored. Unlike the
predictive evaluation path below, these are pooled descriptive benchmarks, not
fold-specific model labels. Future model evaluation must refit the reference using
its allowed training population; these full-population scores must not be reused
as if they had been fitted inside a split.

Context is route type × defensive coverage × starting cushion. Cushion buckets
are `[0,2)`, `[2,4)`, `[4,6)`, `[6,8)`, `[8,10)`, and `[10,infinity)` yards; unknown
cushion and coverage have explicit categories. Small buckets borrow from route ×
man/zone × cushion, route × cushion, and route alone. At each level the child
weight is `n/(n+100) * min(distinct_receivers/15, 1)` by default, separately for
separation and target observations. The route-only root has weight one.

Separation percentiles (0–100) use the resulting mixture empirical distribution
with midpoint ranks for ties. Z-scores use its mean and population standard
deviation; zero-variance references yield a missing z-score. Target probability is
the corresponding mixture of observed target rates. Its denominator includes all
routes with a known target flag, **even if separation is missing**. This probability
is a **context baseline**, not a receiver-specific prediction. Each scored route
retains its observed target flag and its raw separation.

Default outputs in `outputs/rookie_context/`:

Start with [the output guide](../outputs/rookie_context/README.md) for every column,
unit, denominator, eligibility mask and pooling level. The preparation script writes
this guide into every new output package. The filtered reference-row copy is not
exported because it is reproducible from the original CSVs.

- `context_buckets.csv`: counts, raw separation quantiles and moments, shrinkage
  weights, effective reference moments and expected target rates at every level.
- `rookie_routes.csv`: rookie routes with contextual z-scores, percentiles, target
  probabilities, bucket support, and reference levels.
- `rookie_receiver_summary.csv`: per-receiver/per-route and per-family averages,
  observed and expected target rates, their difference, counts and eligibility.
- `rookie_targets.npz`: numeric `y`, boolean `mask`, and integer `counts`, each shaped
  `(106 receivers, route/family outputs, 5 metrics)` for the current roster. Named
  `nfl_ids`, `output_labels` and `metric_names` arrays define alignment. Missing or
  insufficient targets are zero with `mask=False`; never train on those zeros.
- `metadata.json`: population definitions, parameters, versions, source hashes and
  an explicit record that no model evaluation was performed.

The five array metrics are mean separation z-score, mean separation percentile,
observed target rate, expected contextual target probability, and observed minus
expected target rate. Prefer separation z-score and target-rate-above-expected for
receiver-performance labels; the expected probability describes opportunity.
Percentile averages are averages over routes, not receiver percentile rankings.

The default eligibility threshold is 20 valid observations per output/metric,
configurable with `--min-routes`. Routes with missing separation still contribute
to target-rate summaries. All route types are retained in per-route outputs.
The short family includes HITCH, FLAT, and SCREEN. Earlier saved runs may use
HITCH alone for the short family. These
descriptive all-population targets are not used directly for predictive evaluation:
`evaluation.py` rebuilds targets using each fold's allowed training players.

## Data and evaluation contract

WR extracts live in `data/`. `games.csv` must be in `data/` or
`nfl-big-data-bowl-2027/`; its verified `season_type == "REG"` mapping filters the
outcomes before audit or training. Unknown game IDs and missing columns fail early.
The evaluation cohort requires at least three **route-drill** reps; rookie outcome
availability is not an inclusion requirement. Sprint reps do not count toward this
input threshold.

Each model predicts a three-element vector of empirical Bayes separation z-scores
in `break`, `short`, `vertical` order. The shared short family includes hitch,
flat, and screen routes. Training and held-out scoring both use the empirical
Bayes score. The observed context-adjusted average is exported for diagnostics.
Separation references are fitted from the fold's inner-training players only, using
all available regular-season seasons for those players. Each inner-training player's
own rows are excluded when building that player's separation target; validation and
outer-test targets use the common inner-training reference. Context construction
happens once per fold, before model training, and is shared by all models.
Empirical Bayes family priors are estimated on inner-training receivers and
shrink noisier averages toward their family's mean. The default eligibility
threshold is 20 valid separation observations per receiver and family.

Target scaling is fitted on observed inner-training labels only. Masked loss gives
each observed family output equal weight. Input imputation and scaling are also
training-only. Neural models early-stop on the inner-validation players and never
train on the outer-test players. Both feature sets and all pooling variants use the
same outer folds and target values. Metrics include MAE, RMSE and R² by family;
paired bootstrap intervals resample players with fixed out-of-fold predictions.
They do not measure uncertainty from retraining or experiment selection. Seed
scores are saved separately.

QC rejects short/gapped attempts, impossible peak speeds, invalid timestamps and
nonfinite kinematic channels. Reps are sorted and interpolated in actual elapsed
time; the last channel is duration in seconds. Route reps retain their moving
interval, while sprint rollout ends when speed falls below half the peak. Automatic
route-break/catch alignment and break-retention features remain deferred until
validated against labeled examples. Coverage and cushion are currently used to
construct rookie outcome context, not as Combine-sequence input features.

## Outputs

Each run writes resolved configuration, data hashes, software versions, cohort and
player folds; fold-specific rookie context buckets and target scalers; per-model
OOF CSVs; per-seed predictions and scores; metrics with paired
player-bootstrap 95% intervals; residual tables and an R² comparison plot;
and sampled rep traces. The output root keeps the run configuration, main metrics,
and plots. `folds/fold_XX/` contains each fold's membership, context buckets,
preprocessing state, training diagnostics, per-epoch histories, and (for weighted
or attention pooling) per-rep pooling weights. `analysis/` contains cohort and
OOF and seed-level inspection files, residuals, and prediction checkpoints. The
main evaluation modes also save model weights and preprocessing in each fold.
Prediction checkpoints retain completed predictions if a later fold fails.
`model_comparison.png` labels the route family on the x-axis, colors points by
pooling method, and brackets the LSTM-only and LSTM + Combine results groups.

Numbered filenames and `# %%` cell markers remain available for notebook-style
exploration. `run_sections.py` without `--evaluate` imports them in order and does
not launch experiments. The source notebooks in `legacy-code/` are unchanged.
Existing personal audit and trace-plot additions are preserved. AI-assisted code is
marked `[AI-SCAFFOLD]`; update the course disclosure to include these changes.

## File order

1. `01setup.py`
2. `02load_data.py`
3. `03data_audit.py`
4. `04cleaning_and_kinematics.py`
5. `05rep_tensors.py`
6. `06targets.py`
8. `08dataset_and_batching.py`
9. `09model.py`
10. `10training.py`
11. `11cross_validation.py` defines receiver splits and exposes `run_cv`.

- `evaluation.py` coordinates fold training, scoring, and artifacts.
- `head_visuals.py` draws the architecture and R² comparison.
- `run_sections.py` is the command-line entry point.

## Original notebook overview

# DS340 Final Project Scaffold: Combine Drill Sequences -> NFL WR Route Performance

**Question.** Does a learned representation of a WR's Combine drill movement (LSTM encoders + pooling) predict NFL route performance (e.g. separation at pass forward), and do official Combine measurements improve those predictions?

**Pipeline.**
```
reps in each drill family -> [LSTM encoder(s)] -> one vector per rep
        -> [pooling: mean | max | learned-weight | self-attention] -> player vector
        -> (+ optional attributes) -> [MLP head] -> one prediction per route family
```

**Feature sets compared:**
- **LSTM-only**: sequence representations from the Combine drill tracking.
- **LSTM + Combine**: the same sequence representations plus seven official test/body measurements.

Each feature set is evaluated with mean, max, learned-weight, or self-attention pooling.

**How the sections map to your milestones**
- Sections 1-7 (setup, audit, cleaning, tensors, targets, baseline utilities) = your **mid-project TA milestone** (aim for ~Nov 17).
- Sections 8-11 = the neural model and grouped cross-validation.
- Sections 12-13 = variations/ablations and interpretation (figures for the paper + lightning talk).

**Conventions.**
- Anything marked `VERIFY` is a column name or value I inferred from public descriptions of the data. Check it against your actual files.
- Anything marked `TODO` is yours to complete.
- **AI statement (course requirement):** this scaffold was generated with Claude. The syllabus requires you to disclose AI use and comment AI-written code. Keep the `# [AI-SCAFFOLD]` tags on lines you did not write yourselves, and delete the tag on code you rewrite. Update your written AI statement to match what you actually kept.

---
**Decisions locked in so far (from the data audit; revisit only with evidence)**
- **Population:** WRs only, using premade `wr_only_*.csv` files (106 WRs have Combine tracking).
- **Target:** average `separation_at_pass_forward` per route family (`vertical`, `break`, `short`), adjusted for route type. The short family includes HITCH, FLAT, and SCREEN.
- **Min routes per family:** The original experiments used 20 valid separation observations. The main two-headed pipeline now defaults to one and retains the empirical Bayes shrinkage.
- **Combine drills in the encoder:** the WR route drills (after merging name variants and mirroring left-side reps) plus the 40-yard dash. Left out: 3-cone and shuttle tracking (too sparse), ball tracking (about a third of attempts), `GAUNTLET_DRILL`, `OVER_SHOULDER_ADJUST`, and `CIRCUS` (2025 class only).
- **Channels:** `speed`, `acc_tan` (signed, along the path), `acc_cent` (signed, sideways). The sensor's `a` is the total acceleration magnitude, so it adds no new information. Raw channels are kept as an ablation.
