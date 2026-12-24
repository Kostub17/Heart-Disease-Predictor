"""Metric functions for predicted probabilities of heart disease.

Three kinds of metrics answer three different questions:

  Ranking      Does the model give higher scores to people with heart disease?
               (ROC-AUC, PR-AUC). Unaffected by the cutoff or by calibration.
  Probability  Are the predicted probabilities themselves accurate?
               (Brier score, log loss). Improved by calibration.
  Cutoff       Once a yes/no cutoff is chosen, how good are the decisions?
               (sensitivity, specificity, precision, NPV, F1).

All functions take y_true (0/1 labels) and y_prob (predicted probability of 1).
"""

import numpy as np
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    log_loss,
    roc_auc_score,
)


def _safe_divide(numerator: float, denominator: float) -> float:
    """Return numerator / denominator, or NaN when the denominator is 0."""
    return numerator / denominator if denominator > 0 else float("nan")


def ranking_metrics(y_true, y_prob) -> dict:
    """ROC-AUC and PR-AUC (average precision).

    ROC-AUC: chance a random positive gets a higher score than a random negative
             (0.5 = random, 1.0 = perfect).
    PR-AUC:  average precision across all cutoffs; random = the positive rate (~0.09).
    """
    return {
        "roc_auc": roc_auc_score(y_true, y_prob),
        "pr_auc": average_precision_score(y_true, y_prob),
    }


def probability_metrics(y_true, y_prob) -> dict:
    """Brier score, Brier skill score, and log loss (lower Brier/log loss = better).

    Brier score: mean squared difference between probability and outcome.
    Brier skill: improvement over always predicting the positive rate
                 (1 = perfect, 0 = no better than that, < 0 = worse).
    Log loss:    heavily penalizes confident wrong predictions.
    """
    y_true = np.asarray(y_true)
    brier = brier_score_loss(y_true, y_prob)
    brier_reference = baseline_metrics(y_true)["brier"]
    return {
        "brier": brier,
        "brier_skill": 1 - brier / brier_reference,
        "log_loss": log_loss(y_true, y_prob, labels=[0, 1]),
    }


def confusion_counts(y_true, y_prob, threshold: float) -> dict:
    """Counts of true/false positives/negatives when flagging y_prob >= threshold."""
    y_true = np.asarray(y_true).astype(bool)
    flagged = np.asarray(y_prob) >= threshold
    return {
        "tp": int(np.sum(flagged & y_true)),     # has disease, flagged (caught)
        "fp": int(np.sum(flagged & ~y_true)),    # healthy, flagged (false alarm)
        "tn": int(np.sum(~flagged & ~y_true)),   # healthy, not flagged
        "fn": int(np.sum(~flagged & y_true)),    # has disease, not flagged (missed)
    }


def threshold_metrics(y_true, y_prob, threshold: float) -> dict:
    """Decision quality when everyone with y_prob >= threshold is flagged."""
    c = confusion_counts(y_true, y_prob, threshold)
    tp, fp, tn, fn = c["tp"], c["fp"], c["tn"], c["fn"]
    precision = _safe_divide(tp, tp + fp)
    sensitivity = _safe_divide(tp, tp + fn)
    return {
        "threshold": threshold,
        "sensitivity": sensitivity,                     # % of true cases caught
        "specificity": _safe_divide(tn, tn + fp),       # % of healthy correctly cleared
        "precision": precision,                         # % of flagged who have it (PPV)
        "npv": _safe_divide(tn, tn + fn),               # % of cleared who are healthy
        "f1": _safe_divide(2 * precision * sensitivity, precision + sensitivity),
        "flagged_rate": _safe_divide(tp + fp, tp + fp + tn + fn),  # % of people flagged
        **c,
    }


def baseline_metrics(y_true) -> dict:
    """Scores of a model with no information that always predicts the positive rate.

    Any useful model must beat these.
    """
    prevalence = float(np.mean(y_true))
    return {
        "prevalence": prevalence,
        "roc_auc": 0.5,
        "pr_auc": prevalence,
        "brier": prevalence * (1 - prevalence),
    }


def all_metrics(y_true, y_prob, threshold: float) -> dict:
    """Ranking, probability, and cutoff metrics in one flat dictionary."""
    return {
        **ranking_metrics(y_true, y_prob),
        **probability_metrics(y_true, y_prob),
        **threshold_metrics(y_true, y_prob, threshold),
    }
