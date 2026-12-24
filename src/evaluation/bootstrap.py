"""Bootstrap confidence intervals and paired model comparisons.

The test set is one sample of people. A different sample would give slightly
different scores. The bootstrap estimates how much: it builds many "alternative
test sets" by drawing people from the real test set at random WITH replacement
(some appear twice, some not at all), recomputes the metrics on each, and reports
the range that holds the middle 95% of results.

Paired comparison: to ask "is model A really better than model B?", both models are
scored on the SAME resampled people each time and the difference is recorded. If the
95% interval of the difference excludes 0, the gap is unlikely to be luck.

Decision cutoffs are fixed beforehand (chosen on OOF predictions); only the test
people are resampled. Resamples run in parallel; each has its own seed derived from
the main seed, so results are identical regardless of the number of CPU cores.
"""

import warnings
from typing import Callable

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

MetricFn = Callable[[np.ndarray, np.ndarray], dict]


def _quiet(metric_fn: MetricFn, y_true, y_prob) -> dict:
    """Run metric_fn without warnings; undefined metrics come back as NaN.

    In small subgroups a resample can contain no positive cases. scikit-learn then
    returns NaN (with a warning) or raises ValueError, depending on the metric.
    Both become NaN here and are excluded when computing intervals.
    """
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        try:
            return metric_fn(y_true, y_prob)
        except ValueError:
            return {}


def _run_resamples(task, n: int, n_bootstrap: int, seed: int, n_jobs: int) -> pd.DataFrame:
    """Run task(idx) on n_bootstrap resamples of row positions 0..n-1, in parallel."""
    seeds = np.random.SeedSequence(seed).spawn(n_bootstrap)

    def one(s):
        idx = np.random.default_rng(s).integers(0, n, size=n)
        return task(idx)

    results = Parallel(n_jobs=n_jobs)(delayed(one)(s) for s in seeds)
    return pd.DataFrame(results)


def _interval(values: pd.Series, confidence: float) -> tuple[float, float]:
    alpha = (1 - confidence) / 2
    return values.quantile(alpha), values.quantile(1 - alpha)  # NaN is skipped


def bootstrap_metrics(
    y_true, y_prob, metric_fn: MetricFn,
    n_bootstrap: int = 1000, confidence: float = 0.95, seed: int = 42, n_jobs: int = -1,
) -> pd.DataFrame:
    """Point estimate and confidence interval for every metric metric_fn returns.

    Args:
        metric_fn: function(y_true, y_prob) -> {metric_name: value}.

    Returns:
        One row per metric: estimate (on the full data), lower, upper, and n_valid
        (resamples where that metric could be computed).
    """
    y_true, y_prob = np.asarray(y_true), np.asarray(y_prob)
    estimate = _quiet(metric_fn, y_true, y_prob)
    samples = _run_resamples(
        lambda idx: _quiet(metric_fn, y_true[idx], y_prob[idx]),
        len(y_true), n_bootstrap, seed, n_jobs,
    )

    rows = []
    for m, value in estimate.items():
        lower, upper = _interval(samples[m], confidence)
        rows.append({"metric": m, "estimate": value, "lower": lower, "upper": upper,
                     "n_valid": int(samples[m].notna().sum())})
    return pd.DataFrame(rows)


def paired_bootstrap(
    y_true, prob_a, prob_b, metric_fn: MetricFn,
    n_bootstrap: int = 1000, confidence: float = 0.95, seed: int = 42, n_jobs: int = -1,
) -> pd.DataFrame:
    """Confidence interval for (model A metric - model B metric) on the same people.

    Returns:
        One row per metric: difference (A - B on the full data), lower, upper,
        share_a_better (fraction of valid resamples where A > B), significant
        (True if the interval excludes 0), and n_valid.
    """
    y_true, prob_a, prob_b = np.asarray(y_true), np.asarray(prob_a), np.asarray(prob_b)
    est_a, est_b = _quiet(metric_fn, y_true, prob_a), _quiet(metric_fn, y_true, prob_b)

    def task(idx):
        a = _quiet(metric_fn, y_true[idx], prob_a[idx])
        b = _quiet(metric_fn, y_true[idx], prob_b[idx])
        return {m: a.get(m, np.nan) - b.get(m, np.nan) for m in est_a}

    diffs = _run_resamples(task, len(y_true), n_bootstrap, seed, n_jobs)

    rows = []
    for m in est_a:
        valid = diffs[m].dropna()
        lower, upper = _interval(valid, confidence)
        rows.append({
            "metric": m,
            "difference": est_a[m] - est_b[m],
            "lower": lower,
            "upper": upper,
            "share_a_better": float((valid > 0).mean()) if len(valid) else np.nan,
            "significant": bool(lower > 0 or upper < 0),
            "n_valid": len(valid),
        })
    return pd.DataFrame(rows)
