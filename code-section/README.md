# Code-section pipeline

Python 3.9+ is supported. Install the direct runtime dependencies in an isolated environment:

```sh
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
```

Run from the repository root:

```sh
# Load, audit, clean, and build inputs without starting training.
.venv/bin/python code-section/run_sections.py --through 7

# Compact comparison: LSTM-only and LSTM + official Combine measurements, mean pooling.
.venv/bin/python code-section/run_sections.py --evaluate neural --output outputs/neural

# Full 2 x 4 feature-set/pooling comparison; use small settings for a smoke test.
.venv/bin/python code-section/run_sections.py --evaluate ablations --folds 2 --epochs 2 --seeds 1 --bootstrap 20 --output outputs/smoke

# Secondary generalization check across held-out draft classes.
.venv/bin/python code-section/run_sections.py --evaluate ablations --mode draft_class --output outputs/draft_classes

# Focused correctness checks (requires local data).
.venv/bin/python -m unittest discover -s tests -v
```

Use a fresh output directory for each evaluation. The two neural feature sets are
LSTM sequence inputs alone and those same inputs plus the seven official Combine
results/body measurements (40-yard, three-cone, shuttle, vertical, broad jump,
height, and weight); draft pick is not an input. `--evaluate neural` runs these
sets with mean pooling. `--evaluate ablations` runs all four player-pooling methods
(mean, max, learned-weight, self-attention) for both sets and matches the cohort to
players with both sprint and route reps. Every model in a run uses identical outer
folds, inner validation players, seeds, and fold-specific target values.
`metrics.csv` includes model scores plus paired contrasts: augmented versus
sequence-only at the same pooler, and each non-mean pooler versus mean within a
feature set.

`evaluation.py --help` lists flags including `--min-routes` (15/20/25 sensitivity),
`--min-route-reps`, `--timesteps`, `--epochs`, and `--seeds`. Tracking channels stay
fixed to the default derived channel set in `01setup.py`.
Each invocation rebuilds reps, targets, the cohort, and splits from its configuration;
changing an imported `CFG` alone does not update notebook-style module globals.
Sections 11 and 12 expose Python wrappers around the same runner.

## Data-only rookie contextual targets

Prepare outcomes for future Combine-sequence/LSTM/attention work, without importing
tracking, training a model, or running evaluation:

```sh
.venv/bin/python code-section/prepare_rookie_context.py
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
to target-rate summaries. All route types are retained in per-route outputs;
FLAT/SCREEN remain excluded from the existing three family outputs. Combine
sequence inputs remain in section 5; join the prepared outcomes by `nfl_id`, not
by array row position. No evaluation/training commands run automatically.

## Join Combine sequences to rookie outcomes (data only)

```sh
.venv/bin/python code-section/join_rookie_inputs.py
# Use --output with a fresh directory to repeat the join.
.venv/bin/python -m unittest discover -s tests -p test_join_rookie_inputs.py -v
```

This joins section-5 Combine reps to `outputs/rookie_context/rookie_targets.npz`
by `nfl_id`. It retains players with at least `MIN_ROUTE_REPS` usable route-drill
reps, regardless of rookie outcome eligibility. Sprint reps are optional and do not
satisfy the route minimum. Missing performance outcomes remain masked. All prepared outcome labels, metrics, values, counts
and masks remain intact in the full outcome arrays. The selected first prediction
outputs are **separation z-score and recorded rookie route count** by family
(`break`, `short`, `vertical`), stored in `prediction_y` with `prediction_mask`.
This tensor has shape `(106, 3, 2)`: six predictions per receiver. Counts below 20
remain valid count targets; separation retains its existing eligibility rule.
No-record receivers remain masked for counts; a recorded zero in a family is
valid when other rookie routes establish the player's presence in the dataset.
`prediction_targets.csv` is the readable version of these chosen outputs.

The current result is **106 receivers, 1,389 reps**, with input shape `(1389, 100, 4)`
and outcome shape `(106, 15, 5)`. Reps are grouped by player and stored without global
padding. Offsets and rep-to-player indices link them to the matching outcome row.
All 43 receivers previously excluded for outcome availability are now retained:
16 have recorded rookie routes but no eligible performance outputs; 27 have no
recorded rookie regular-season routes. The report distinguishes these cases.
`participation_by_route.csv` and the target package add recorded route counts and
threshold indicators per receiver/output. No-record players have unknown-count
masks, and below-threshold full-season labels remain unknown because complete
rookie-season coverage has not been established. Recorded successes are confirmed
positives. Original performance values, masks and supporting counts are unchanged.
Use `--overwrite` to regenerate the existing joined outputs explicitly.

See [the joined-data guide](../outputs/lstm_inputs/README.md) for array definitions
and loading examples. This join step performs no splits, scaling, loss weighting,
training or evaluation. The single-run trainer and shared evaluation runner build
fold-safe targets from the raw rookie routes before training.

## First training run with the new outcomes

```sh
.venv/bin/python code-section/train_rookie_single.py
```

This is the new-outcome training entry point. It runs one seeded 60/20/20 player
split (64 train, 21 validation, 21 test), with a shared 32-unit LSTM and mean pooling,
six family/metric outputs and no official Combine attributes. Maximum 100 epochs,
validation patience 15, one seed, no hyperparameter sweep or cross-validation.
Use `--output` with a fresh directory to repeat the run.

The joined full-population descriptive separation labels are **not** passed directly
to evaluation. Context references are refitted using training players only, with
each training receiver excluded from his own reference. Validation/test separation
uses the shared training reference. All available seasons of allowed reference
players are pooled, so this is a random-player holdout, not a chronological or
next-draft-class evaluation. Rookie route-count labels remain unchanged.

Count targets use `log1p`; both metrics are standardized by family using observed
training labels only. Inputs are scaled on training-player reps only. Masked MSE
balances the six output dimensions; unknown labels never contribute. Count
predictions are transformed back to raw units and clipped to zero for reporting.
Training stops by validation loss and restores its best checkpoint before a single
test evaluation. A training arithmetic-mean predictor is reported for comparison.

Results, named test predictions, learning curves, held-out plots, reference/scaling
parameters, split membership and checkpoint are in
[outputs/lstm_single_run/README.md](../outputs/lstm_single_run/README.md).
The shared `--evaluate neural` and `--evaluate ablations` commands now use the same
rookie separation-z-score and recorded-route-count targets, rebuilt inside each fold.

## Data and evaluation contract

WR extracts live in `data/`. `games.csv` must be in `data/` or
`nfl-big-data-bowl-2027/`; its verified `season_type == "REG"` mapping filters the
outcomes before audit or training. Unknown game IDs and missing columns fail early.
The evaluation cohort requires at least three **route-drill** reps; rookie outcome
availability is not an inclusion requirement. Sprint reps do not count toward this
input threshold.

Each model predicts six outputs: separation z-score and recorded rookie route count
for `break`, `short`, and `vertical`. Separation references are fitted from the
fold's inner-training players only, using all available regular-season seasons for
those players. Each inner-training player's own rows are excluded when building
that player's separation targets; validation and outer-test targets use the common
inner-training reference. Context construction happens once per fold, before model
training, and is shared by all models in the comparison. Route counts are recorded
rookie-season counts, not confirmed full-season totals; players with no recorded
rookie routes have unknown counts, not zero labels.

Target scaling is fitted on observed inner-training labels only. Route counts use
`log1p`; masked loss gives each observed family/metric output equal weight. Input
imputation and scaling are also training-only. Neural models early-stop on the
inner-validation players and never train on the outer-test players. Both feature sets
and all pooling variants use the same outer folds and target values. Metrics include
MAE, RMSE, Spearman and R² by family and target; paired bootstrap intervals resample
players with fixed out-of-fold predictions. They do not measure uncertainty from
retraining or experiment selection. Seed scores are saved separately.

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
OOF CSVs; neural weights, per-seed predictions and scores; metrics with paired
player-bootstrap 95% intervals; residual tables and diagnostic/comparison plots;
and sampled rep traces. `training_diagnostics.csv` summarizes best epoch, train and
validation loss at that epoch, epochs run, and stopping reason for each model/fold/
seed. Each fit also saves its full per-epoch train/validation history. Weighted/
attention runs save held-out per-rep pooling weights, shared across outputs and
descriptive rather than causal. Fold checkpoints retain completed predictions if a
later fold fails; automatic resume is not implemented.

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
7. `07baselines.py`
8. `08dataset_and_batching.py`
9. `09model.py`
10. `10training.py`
11. `11cross_validation.py`
12. `12variations_and_ablations.py`
13. `13interpretation.py`
14. `14wrap_up_checklist.py`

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
- **Target:** average `separation_at_pass_forward` per route family (`vertical`, `break`, `short`), adjusted for route type. FLAT and SCREEN are excluded.
- **Min routes per family:** `MIN_ROUTES = 20` (split-half reliability plateaus there; 15 and 25 are sensitivity checks). Note: this is a **count of routes**, not a distance.
- **Combine drills in the encoder:** the WR route drills (after merging name variants and mirroring left-side reps) plus the 40-yard dash. Left out: 3-cone and shuttle tracking (too sparse), ball tracking (about a third of attempts), `GAUNTLET_DRILL`, `OVER_SHOULDER_ADJUST`, and `CIRCUS` (2025 class only).
- **Channels:** `speed`, `acc_tan` (signed, along the path), `acc_cent` (signed, sideways). The sensor's `a` is the total acceleration magnitude, so it adds no new information. Raw channels are kept as an ablation.
