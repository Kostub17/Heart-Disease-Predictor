"""Fairness check: does the model work equally well for different groups of people?

A model can look good overall but miss more true cases in one sex, race, or age
group, or over/under-estimate that group's risk. This module scores each group
separately, with bootstrap confidence intervals, at the SAME cutoff used for everyone.

Compared for each group:
  roc_auc              ranking quality within the group
  sensitivity          share of the group's true cases that are flagged
                       (equal across groups = "equal opportunity")
  false_positive_rate  share of the group's healthy people who are flagged
                       (equal sensitivity AND false positive rate = "equalized odds")
  precision            share of the group's flagged people who have heart disease
  flagged_rate         share of the group flagged at all
  calibration_gap      average calibrated risk minus actual heart disease rate
                       (+ = the model overestimates this group's risk)

How to read the results:
  - Small groups have wide intervals. A difference only counts if the group's
    interval excludes the overall value (differs_from_overall).
  - Groups with different heart disease rates will naturally have different flagged
    rates and precision; that alone is not unfairness. Sensitivity, false positive
    rate, and calibration are the fairer comparisons.
  - ROC-AUC within an age band is lower than overall: age is a strong predictor, and
    everyone in a band has a similar age.
  - PR-AUC is left out because its baseline is the group's own heart disease rate,
    so it can't be compared across groups.
"""

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from src.data.clean import AGE_ORDER
from src.evaluation.bootstrap import bootstrap_metrics
from src.evaluation.metrics import threshold_metrics

# The 13 five-year age categories are combined into wider bands so each group has
# enough heart disease cases for stable estimates.
AGE_BANDS = {
    "18-39": ["18-24", "25-29", "30-34", "35-39"],
    "40-54": ["40-44", "45-49", "50-54"],
    "55-64": ["55-59", "60-64"],
    "65-74": ["65-69", "70-74"],
    "75+": ["75-79", "80 or older"],
}
if [level for levels in AGE_BANDS.values() for level in levels] != AGE_ORDER:
    raise ValueError("AGE_BANDS must list every AgeCategory level once, in order")

# After cleaning, AgeCategory holds the position in AGE_ORDER (0 = "18-24", ...)
_AGE_CODE_TO_BAND = {
    AGE_ORDER.index(level): band for band, levels in AGE_BANDS.items() for level in levels
}


def group_labels(features: pd.DataFrame, column: str) -> pd.Series:
    """Group name for each person, as a categorical Series named after the column.

    AgeCategory codes are combined into AGE_BANDS (youngest first). Other columns
    keep their text values (largest group first).
    """
    if column == "AgeCategory":
        labels = features[column].map(_AGE_CODE_TO_BAND)
        order = list(AGE_BANDS)
    else:
        labels = features[column].astype(str)
        order = list(labels.value_counts().index)
    if labels.isna().any():
        raise ValueError(f"Column '{column}' has values that don't belong to any group")
    return pd.Series(pd.Categorical(labels, categories=order), index=features.index, name=column)


def _group_metric_fn(threshold: float):
    """Build the metric function applied to every group.

    It receives scores as two columns, [raw, calibrated], so the decision metrics and
    the calibration gap are computed on the same bootstrap resamples.
    """
    def metric_fn(y_true, scores) -> dict:
        raw, calibrated = scores[:, 0], scores[:, 1]
        decisions = threshold_metrics(y_true, raw, threshold)
        both_classes = 0 < y_true.sum() < len(y_true)
        mean_predicted = float(calibrated.mean())
        observed_rate = float(y_true.mean())
        return {
            "roc_auc": roc_auc_score(y_true, raw) if both_classes else np.nan,
            "sensitivity": decisions["sensitivity"],
            "false_positive_rate": 1 - decisions["specificity"],
            "precision": decisions["precision"],
            "flagged_rate": decisions["flagged_rate"],
            "mean_predicted": mean_predicted,
            "observed_rate": observed_rate,
            "calibration_gap": mean_predicted - observed_rate,
        }
    return metric_fn


def subgroup_metrics(
    y_true, y_raw, y_cal, groups: pd.Series, threshold: float,
    n_bootstrap: int = 1000, confidence: float = 0.95, seed: int = 42, n_jobs: int = -1,
) -> pd.DataFrame:
    """Metrics with confidence intervals for each group of one attribute (e.g. Race).

    Args:
        y_raw: raw model scores (used for ROC-AUC and the yes/no decisions).
        y_cal: calibrated probabilities (used for the calibration gap).
        groups: group name per person, in the same order as y_true (see group_labels).
        threshold: the single cutoff chosen on OOF predictions for everyone.

    Returns:
        One row per (group, metric): attribute, group, n, n_positive, metric,
        estimate, lower, upper, n_valid, overall (value for everyone), difference
        (estimate - overall), and differs_from_overall (overall value lies outside
        the group's interval).
    """
    y_true = np.asarray(y_true)
    scores = np.column_stack([np.asarray(y_raw), np.asarray(y_cal)])
    groups = pd.Series(groups).astype("category")  # keeps an existing category order
    if len(groups) != len(y_true):
        raise ValueError(f"groups has {len(groups)} rows but y_true has {len(y_true)}")
    labels = groups.to_numpy()

    metric_fn = _group_metric_fn(threshold)
    overall = metric_fn(y_true, scores)

    tables = []
    for group in groups.cat.categories:
        in_group = labels == group
        if not in_group.any():
            continue
        table = bootstrap_metrics(
            y_true[in_group], scores[in_group], metric_fn,
            n_bootstrap=n_bootstrap, confidence=confidence, seed=seed, n_jobs=n_jobs,
        )
        table.insert(0, "group", group)
        table.insert(1, "n", int(in_group.sum()))
        table.insert(2, "n_positive", int(y_true[in_group].sum()))
        tables.append(table)

    result = pd.concat(tables, ignore_index=True)
    result.insert(0, "attribute", groups.name)
    result["overall"] = result["metric"].map(overall)
    result["difference"] = result["estimate"] - result["overall"]
    # Approximate test: ignores the (much smaller) uncertainty in the overall value
    result["differs_from_overall"] = (
        (result["overall"] < result["lower"]) | (result["overall"] > result["upper"])
    )
    return result


def fairness_report(
    features: pd.DataFrame, y_true, y_raw, y_cal, threshold: float, columns: list[str],
    **bootstrap_kwargs,
) -> pd.DataFrame:
    """subgroup_metrics for every attribute in columns, stacked into one table.

    features must be in the same row order as y_true, y_raw, and y_cal.
    bootstrap_kwargs (n_bootstrap, confidence, seed, n_jobs) go to subgroup_metrics.
    """
    return pd.concat(
        [
            subgroup_metrics(y_true, y_raw, y_cal, group_labels(features, column),
                             threshold, **bootstrap_kwargs)
            for column in columns
        ],
        ignore_index=True,
    )
