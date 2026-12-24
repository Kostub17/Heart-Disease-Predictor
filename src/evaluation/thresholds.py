"""Choose each model's yes/no decision cutoff from out-of-fold (OOF) predictions.

The cutoff is chosen on OOF training predictions (each row predicted by a model that
did not train on it) and then applied unchanged to the test set. Choosing it on the
test set would tune to the exam answers and make test results look better than
they really are.
"""

import math

import numpy as np
import pandas as pd

from src.evaluation.metrics import threshold_metrics


def threshold_for_sensitivity(y_true, y_prob, target: float) -> float:
    """Highest cutoff that still catches at least `target` of the true cases.

    The highest such cutoff flags the fewest people, so it gives the fewest false
    alarms for that sensitivity.

    How: sort the scores of people who have the disease from high to low. To catch
    k = ceil(target * n_positive) of them, the cutoff must be at or below the k-th
    highest of those scores, so the k-th highest score is the answer.
    """
    if not 0 < target <= 1:
        raise ValueError(f"target sensitivity must be in (0, 1], got {target}")

    y_true = np.asarray(y_true).astype(bool)
    positive_scores = np.sort(np.asarray(y_prob)[y_true])[::-1]  # high -> low
    if len(positive_scores) == 0:
        raise ValueError("No positive cases: sensitivity is undefined")

    # Small tolerance for floating-point error: 0.55 * 100 = 55.00000000000001 must
    # round up to 55 cases, not 56
    k = math.ceil(target * len(positive_scores) - 1e-9)
    return float(positive_scores[k - 1])


def choose_threshold(y_true, y_prob, eval_config: dict) -> float:
    """Pick a cutoff using the strategy named in config.yaml's evaluation section."""
    strategy = eval_config["threshold_strategy"]
    if strategy == "target_sensitivity":
        return threshold_for_sensitivity(y_true, y_prob, eval_config["target_sensitivity"])
    raise ValueError(f"Unknown threshold_strategy '{strategy}'. Available: ['target_sensitivity']")


def operating_points(y_true, y_prob, targets=(0.70, 0.80, 0.90, 0.95)) -> pd.DataFrame:
    """Trade-off table: for several sensitivity targets, the cutoff and what it costs.

    Each row shows how many false alarms (specificity, precision, flagged rate) are
    needed to catch that share of true cases.
    """
    rows = []
    for target in targets:
        cutoff = threshold_for_sensitivity(y_true, y_prob, target)
        rows.append({"target_sensitivity": target, **threshold_metrics(y_true, y_prob, cutoff)})
    return pd.DataFrame(rows)
