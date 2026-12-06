# Code guide

The project overview and main run instructions are in the
[repository README](../README.md). This guide describes what is in this folder and
how to run its scripts.

## Main evaluation

Run commands from the repository root in PowerShell. First install the packages as
described in the main README, then choose a new output folder for each run:

```powershell
# LSTM-only and LSTM + Combine models, using mean pooling.
.\.venv\Scripts\python.exe code-section\run_sections.py --evaluate neural --output outputs\neural

# Both feature sets with mean, max, learned-weight, and self-attention pooling.
.\.venv\Scripts\python.exe code-section\run_sections.py --evaluate ablations --output outputs\ablations
```

The default evaluation uses five folds, three training seeds, and up to 200 epochs
per model. Training stops early when validation scores stop improving. The run
creates metrics, model-comparison plots, and files for examining the folds and
predictions inside the output folder. Evaluation refuses to reuse a folder that
already contains a run configuration.

For options such as fold count, training length, and bootstrap samples, run:

```powershell
.\.venv\Scripts\python.exe code-section\run_sections.py --help
```

## Other scripts

- `baseline_model.py` trains a separate baseline using official Combine
  measurements, without the sequence model.
- `06targets.py` prepares descriptive rookie-season route and target summaries.
  This is a separate data-preparation path, not the cross-validation evaluation.
- `route_segment_sanity.py` contains checks for the tracking segments used as
  model inputs.
- `11cross_validation.py` provides a Python wrapper around the neural evaluation.

## What the numbered files do

- `01setup.py` — shared settings, route families, and drill categories.
- `02load_data.py` — loads the local CSVs and filters play data to regular-season
  games.
- `03data_audit.py` — checks data coverage and which players have usable drills
  and route outcomes.
- `04cleaning_and_kinematics.py` — checks tracking attempts and derives movement
  features.
- `05rep_tensors.py` — trims and resamples each drill into a fixed-length
  sequence.
- `06targets.py` — builds rookie-season outcomes and context-adjusted target
  summaries.
- `08dataset_and_batching.py` — prepares player-level examples and batches drills
  with different numbers of reps.
- `09model.py` — defines the LSTM sequence encoder, pooling choices, and
  prediction layer.
- `10training.py` — trains models, uses validation for early stopping, and scores
  predictions.
- `evaluation.py` — puts data preparation, cross-validation, model comparisons,
  and result files together.
- `run_sections.py` — command-line entry point for model evaluation.

The numbered filenames reflect the original section-based project organization;
the gaps are intentional in the current folder.
