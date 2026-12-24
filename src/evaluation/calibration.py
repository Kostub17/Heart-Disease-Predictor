"""Calibrate model scores into real probabilities and measure calibration.

A model is calibrated if, among people it gives "30% risk", about 30% actually have
heart disease. Class weighting (used for all models except KNN) inflates scores, so
raw scores are not real probabilities.

Approach (same as scikit-learn's CalibratedClassifierCV with ensemble=False):
  1. Fit a calibrator on out-of-fold (OOF) training predictions vs. true labels.
  2. Apply it to the test-set predictions of the model refit on all training data.

Isotonic calibration learns a step-shaped, never-decreasing mapping from score to
probability. Because it never reverses the order of two people, ranking metrics
(ROC-AUC, PR-AUC) are essentially unchanged; it fixes the probability values.
"""

import numpy as np
import pandas as pd
from sklearn.isotonic import IsotonicRegression


def fit_calibrator(y_true, y_prob, method: str = "isotonic") -> IsotonicRegression:
    """Learn a mapping from raw scores to calibrated probabilities.

    Fit this on OOF predictions only, never on the test set.
    """
    if method != "isotonic":
        raise ValueError(f"Unknown calibration_method '{method}'. Available: ['isotonic']")
    # out_of_bounds="clip": scores outside the range seen in training map to the
    # nearest end of the learned curve instead of producing NaN.
    calibrator = IsotonicRegression(y_min=0.0, y_max=1.0, out_of_bounds="clip")
    calibrator.fit(np.asarray(y_prob), np.asarray(y_true))
    return calibrator


def calibrate(calibrator: IsotonicRegression, y_prob) -> np.ndarray:
    """Apply a fitted calibrator to raw scores."""
    return calibrator.predict(np.asarray(y_prob))


def reliability_table(y_true, y_prob, n_bins: int = 10) -> pd.DataFrame:
    """Group people into equal-width probability bins (0-10%, 10-20%, ...) and compare
    the average predicted probability with the actual heart disease rate in each bin.

    A perfectly calibrated model has mean_predicted == observed_rate in every bin.
    Empty bins are left out. This table is what a calibration plot draws.
    """
    y_true = np.asarray(y_true)
    y_prob = np.asarray(y_prob)
    edges = np.linspace(0, 1, n_bins + 1)
    # Bin index 0..n_bins-1; a score of exactly 1.0 goes in the last bin
    bins = np.clip(np.digitize(y_prob, edges[1:-1]), 0, n_bins - 1)

    rows = []
    for b in range(n_bins):
        in_bin = bins == b
        if not in_bin.any():
            continue
        rows.append({
            "bin_lower": edges[b],
            "bin_upper": edges[b + 1],
            "count": int(in_bin.sum()),
            "mean_predicted": float(y_prob[in_bin].mean()),
            "observed_rate": float(y_true[in_bin].mean()),
        })
    table = pd.DataFrame(rows)
    table["gap"] = table["mean_predicted"] - table["observed_rate"]  # + = overestimates risk
    return table


def expected_calibration_error(y_true, y_prob, n_bins: int = 10) -> float:
    """Average gap between predicted and observed rates, weighted by bin size.

    0 = perfectly calibrated. 0.05 means predictions are off by 5 percentage points
    on average.
    """
    table = reliability_table(y_true, y_prob, n_bins)
    weights = table["count"] / table["count"].sum()
    return float((weights * table["gap"].abs()).sum())
