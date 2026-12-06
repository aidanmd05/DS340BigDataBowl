# Code guide

The project's question, setup instructions, and quick start are in the
[main README](../README.md). This page explains the current code organization and
the evaluation choices.

## Evaluation modes

Run commands from the repository root in PowerShell. Install packages first using
the main README, then select a new output folder for each experiment:

```powershell
# Main two-headed model vs. tracking only, both with mean pooling.
.\.venv\Scripts\python.exe code-section\run_sections.py --evaluate neural --output outputs\neural

# Compare tracking-only, inputs-only, separate heads, and one shared head.
.\.venv\Scripts\python.exe code-section\run_sections.py --evaluate head-comparison --seeds 2 --output outputs\head_comparison

# Compare tracking-only and separate-head models with four pooling methods.
.\.venv\Scripts\python.exe code-section\run_sections.py --evaluate ablations --output outputs\ablations

# Add the ten-yard split and bench reps to the standard Combine measurements.
.\.venv\Scripts\python.exe code-section\run_sections.py --evaluate all-combine-scores --output outputs\all_combine_scores

# Compare all official Combine scores with those scores plus college production.
.\.venv\Scripts\python.exe code-section\run_sections.py --evaluate college-production --output outputs\college_production
```

The neural model trains the tracking encoder and both heads jointly. The nonlinear
tracking head and the linear head over 13 Combine and NGS inputs each produce
one score per route family. Their sum is the final prediction. The neural and
head-comparison modes save an architecture diagram, held-out R² chart, and fold
checkpoints.

By default, the ablations run uses the same player eligibility and target
threshold as the neural run. It compares tracking-only and separate-head models
across mean, max, learned-weight, and self-attention pooling; the separate-head
model uses all 13 Combine and NGS inputs. The two added-feature modes use mean
pooling. The default run uses five folds, three training seeds, up to 200 epochs,
and 500 player-bootstrap samples. Training can stop early based on validation
performance. Runs write metrics, plots, and fold-level details to the chosen output
folder; the folder must not already contain a run configuration.

To see all command-line options:

```powershell
.\.venv\Scripts\python.exe code-section\run_sections.py --help
```

## How the targets are made

The play data is limited to regular-season routes from each receiver's rookie year
for model outcomes. Separation is compared within route and defensive context,
including coverage and defender cushion. Context groups with little data borrow
information from broader groups.

For each fold, the evaluation builds a separation score from the inner-training
players. It then uses an empirical Bayes adjustment to pull uncertain player-family
scores toward that family's training average. This makes estimates from smaller
samples less extreme, while keeping held-out players out of the reference and the
adjustment. The neural and ablations modes both default to at least one valid rookie
separation observation per receiver and route family. The added-feature evaluation
modes default to 20; `--min-routes` can override the threshold in any evaluation.

The current route mapping groups **FLAT** and **SCREEN** with **short** routes.
This differs from earlier project versions that excluded them.

`06targets.py` can also be run on its own:

```powershell
.\.venv\Scripts\python.exe code-section\06targets.py
```

That command writes descriptive rookie-route summaries to
`outputs\rookie_context`. It does not train a model or run the held-out evaluation.

## Code map

- `01setup.py` — shared settings, drill groups, and route families.
- `02load_data.py` — loads the local CSVs and filters game data to regular season.
- `03data_audit.py` — checks data coverage and player eligibility.
- `04cleaning_and_kinematics.py` — checks tracking attempts and derives movement
  features.
- `05rep_tensors.py` — trims each drill and resamples it into a fixed-length
  sequence.
- `06targets.py` — prepares context-adjusted rookie outcomes and fold-specific
  empirical Bayes targets.
- `08dataset_and_batching.py` — prepares player examples and batches players with
  different numbers of drill reps.
- `09model.py` — defines the LSTM, pooling methods, and prediction layer.
- `10training.py` — trains models, applies early stopping, and scores predictions.
- `11cross_validation.py` defines receiver splits and exposes `run_cv()` for
  out-of-fold predictions from the two-headed model.
- `evaluation.py` — coordinates target construction, cross-validation, model
  comparisons, metrics, and plots.
- `head_visuals.py` draws the architecture and held-out R² comparison.
- `run_sections.py` — command-line entry point for the evaluation modes.
- `tests/` — focused checks for target construction, data handling, and model
  behavior; run them from the repository root with:

  ```powershell
  .\.venv\Scripts\python.exe -m unittest discover -s tests -v
  ```
