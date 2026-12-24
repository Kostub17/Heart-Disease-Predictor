"""Evaluation of saved model predictions: metrics, thresholds, calibration,
confidence intervals, and subgroup (fairness) analysis.

All choices (decision cutoff, calibration mapping) are fitted on out-of-fold
training predictions; the test set is only scored.
"""
