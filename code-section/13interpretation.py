"""Held-out interpretation artifacts are produced by evaluation.interpretation.

[AI-SCAFFOLD] AI-assisted implementation.

Each evaluation saves model residuals, a comparison of the two feature sets, and
metrics with player-bootstrap intervals. Pooling experiments save held-out rep
weights. Weights are shared across route outputs and are descriptive, not causal
importance. Pooling ablations use a matched cohort and identical folds for every
feature-set/pooling combination.
"""
from evaluation import interpretation
