"""Tests for the evaluation code (src/evaluation/ and src/evaluate.py).

Each test uses a small, made-up example with a known answer, so the suite runs in
seconds and needs neither the dataset nor trained models.

Run from the project root:  python -m pytest
"""

import math
import warnings
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from src.config import load_config
from src.evaluate import compare_models, resolve_settings
from src.evaluation.bootstrap import bootstrap_metrics, paired_bootstrap
from src.evaluation.calibration import (
    calibrate,
    expected_calibration_error,
    fit_calibrator,
    reliability_table,
)
from src.evaluation.fairness import AGE_BANDS, group_labels, subgroup_metrics
from src.evaluation.metrics import (
    baseline_metrics,
    confusion_counts,
    probability_metrics,
    ranking_metrics,
    threshold_metrics,
)
from src.evaluation.thresholds import choose_threshold, threshold_for_sensitivity

# Hand example: 6 people, 3 with heart disease. A cutoff of 0.5 flags people 0, 2, 4:
# two true cases caught (0, 4), one missed (1), one false alarm (2), two cleared (3, 5).
Y = np.array([1, 1, 0, 0, 1, 0])
P = np.array([0.9, 0.4, 0.6, 0.1, 0.7, 0.3])


def _random_scores(n, seed, prevalence=0.2, signal=0.3):
    """Random labels, and scores that are higher on average for true cases."""
    rng = np.random.default_rng(seed)
    y = (rng.random(n) < prevalence).astype(int)
    return y, rng.random(n) + signal * y


# ---------------------------------------------------------------- metrics.py

def test_confusion_counts_hand_example():
    assert confusion_counts(Y, P, 0.5) == {"tp": 2, "fp": 1, "tn": 2, "fn": 1}


def test_threshold_metrics_hand_example():
    m = threshold_metrics(Y, P, 0.5)
    assert m["sensitivity"] == pytest.approx(2 / 3)  # 2 of 3 cases caught
    assert m["specificity"] == pytest.approx(2 / 3)  # 2 of 3 healthy people cleared
    assert m["precision"] == pytest.approx(2 / 3)    # 2 of 3 flagged people have it
    assert m["npv"] == pytest.approx(2 / 3)          # 2 of 3 cleared people are healthy
    assert m["f1"] == pytest.approx(2 / 3)
    assert m["flagged_rate"] == pytest.approx(0.5)   # 3 of 6 flagged


def test_score_equal_to_cutoff_is_flagged():
    assert confusion_counts([1], [0.5], 0.5)["tp"] == 1


def test_no_one_flagged_gives_nan_precision_instead_of_error():
    m = threshold_metrics(Y, P, 2.0)
    assert math.isnan(m["precision"])
    assert m["sensitivity"] == 0


def test_perfect_ranking():
    m = ranking_metrics(Y, np.where(Y == 1, 0.75, 0.25))
    assert m["roc_auc"] == 1.0
    assert m["pr_auc"] == 1.0


def test_brier_skill_is_zero_without_skill_and_one_when_perfect():
    always_prevalence = np.full(len(Y), Y.mean())
    assert probability_metrics(Y, always_prevalence)["brier_skill"] == pytest.approx(0)
    assert probability_metrics(Y, Y.astype(float))["brier_skill"] == pytest.approx(1)
    assert baseline_metrics(Y)["pr_auc"] == pytest.approx(0.5)  # = heart disease rate


# ---------------------------------------------------------------- thresholds.py

def test_threshold_is_kth_highest_case_score():
    y = np.array([1] * 100 + [0] * 100)
    case_scores = np.arange(100, 0, -1) / 100  # 1.00, 0.99, ..., 0.01
    p = np.concatenate([case_scores, np.zeros(100)])
    cutoff = threshold_for_sensitivity(y, p, 0.80)
    assert cutoff == pytest.approx(0.21)  # 80th highest case score
    assert threshold_metrics(y, p, cutoff)["sensitivity"] == pytest.approx(0.80)


def test_threshold_handles_floating_point_error():
    y = np.array([1] * 100 + [0] * 100)
    p = np.concatenate([np.arange(100, 0, -1) / 100, np.zeros(100)])
    # 0.55 * 100 = 55.00000000000001 in floating point; it must mean 55 cases, not 56
    cutoff = threshold_for_sensitivity(y, p, 0.55)
    assert cutoff == pytest.approx(0.46)  # 55th highest case score
    assert threshold_metrics(y, p, cutoff)["sensitivity"] == pytest.approx(0.55)


def test_threshold_is_highest_cutoff_that_reaches_target():
    y, p = _random_scores(2000, seed=0, prevalence=0.1)
    cutoff = threshold_for_sensitivity(y, p, 0.8)
    assert threshold_metrics(y, p, cutoff)["sensitivity"] >= 0.8
    next_higher = p[p > cutoff].min()
    assert threshold_metrics(y, p, next_higher)["sensitivity"] < 0.8


@pytest.mark.parametrize("target", [0, -0.1, 1.5])
def test_invalid_target_raises(target):
    with pytest.raises(ValueError):
        threshold_for_sensitivity(Y, P, target)


def test_no_cases_raises():
    with pytest.raises(ValueError, match="No positive cases"):
        threshold_for_sensitivity([0, 0], [0.1, 0.2], 0.8)


def test_unknown_threshold_strategy_raises():
    with pytest.raises(ValueError, match="Unknown threshold_strategy"):
        choose_threshold(Y, P, {"threshold_strategy": "magic"})


# ---------------------------------------------------------------- calibration.py

def _inflated_scores(n, seed):
    """People with a known true risk, and scores that overstate it (like class weighting)."""
    rng = np.random.default_rng(seed)
    risk = rng.uniform(0, 0.4, n)
    y = (rng.random(n) < risk).astype(int)
    return y, np.sqrt(risk)  # same order as the true risk, but too high


def test_calibration_fixes_inflated_scores():
    y_fit, s_fit = _inflated_scores(20_000, seed=1)
    y, s = _inflated_scores(20_000, seed=2)  # new people, like the test set
    calibrated = calibrate(fit_calibrator(y_fit, s_fit), s)
    assert expected_calibration_error(y, s) > 0.1
    assert expected_calibration_error(y, calibrated) < 0.02


def test_calibration_keeps_order_and_valid_probabilities():
    y, s = _inflated_scores(5_000, seed=3)
    scores = np.linspace(-1, 2, 500)  # includes scores outside the fitted range
    out = calibrate(fit_calibrator(y, s), scores)
    assert np.all(np.diff(out) >= 0)  # a higher score never gets a lower risk
    assert not np.isnan(out).any()
    assert np.all((out >= 0) & (out <= 1))


def test_reliability_table_hand_example():
    y, p = [0, 0, 1, 1], [0.05, 0.05, 0.95, 0.95]
    table = reliability_table(y, p, n_bins=10)
    assert table["count"].tolist() == [2, 2]  # the 8 empty bins are left out
    assert table["observed_rate"].tolist() == [0.0, 1.0]
    assert table["gap"].tolist() == pytest.approx([0.05, -0.05])
    assert expected_calibration_error(y, p) == pytest.approx(0.05)


def test_unknown_calibration_method_raises():
    with pytest.raises(ValueError, match="Unknown calibration_method"):
        fit_calibrator(Y, P, method="platt")


# ---------------------------------------------------------------- bootstrap.py

def _rate(y_true, y_prob):
    return {"rate": float(np.mean(y_true))}


def test_bootstrap_interval_matches_textbook_formula():
    y = np.array([1] * 90 + [0] * 910)  # rate 0.09 among 1,000 people
    table = bootstrap_metrics(y, np.zeros(len(y)), _rate,
                              n_bootstrap=2000, seed=0, n_jobs=1).set_index("metric")
    half_width = 1.96 * np.sqrt(0.09 * 0.91 / 1000)  # normal-approximation interval
    assert table.loc["rate", "estimate"] == pytest.approx(0.09)
    assert table.loc["rate", "lower"] == pytest.approx(0.09 - half_width, abs=0.004)
    assert table.loc["rate", "upper"] == pytest.approx(0.09 + half_width, abs=0.004)


def test_bootstrap_gives_same_result_on_any_number_of_cores():
    y, p = _random_scores(500, seed=0)
    one_core = bootstrap_metrics(y, p, ranking_metrics, n_bootstrap=100, seed=7, n_jobs=1)
    two_cores = bootstrap_metrics(y, p, ranking_metrics, n_bootstrap=100, seed=7, n_jobs=2)
    pd.testing.assert_frame_equal(one_core, two_cores)


def test_undefined_metrics_in_tiny_groups_become_nan_without_warnings():
    y = np.array([1] + [0] * 19)  # one case: many resamples contain none
    p = np.linspace(0, 1, 20)
    with warnings.catch_warnings():
        warnings.simplefilter("error")  # any warning fails the test
        table = bootstrap_metrics(y, p, ranking_metrics, n_bootstrap=200, seed=0, n_jobs=1)
    # Chance a resample has no case = (19/20)^20 = 36%, so about 64% of 200 are valid
    assert 100 < table.set_index("metric").loc["roc_auc", "n_valid"] < 160


def test_model_compared_with_itself_has_zero_difference():
    y, p = _random_scores(500, seed=0)
    table = paired_bootstrap(y, p, p, ranking_metrics, n_bootstrap=100, n_jobs=1)
    assert (table[["difference", "lower", "upper"]] == 0).all().all()
    assert not table["significant"].any()


def test_better_model_wins_paired_comparison():
    rng = np.random.default_rng(0)
    y = (rng.random(1000) < 0.2).astype(int)
    good = y + rng.normal(0, 0.5, 1000)
    bad = y + rng.normal(0, 2.0, 1000)
    table = paired_bootstrap(y, good, bad, ranking_metrics,
                             n_bootstrap=200, n_jobs=1).set_index("metric")
    assert table.loc["roc_auc", "difference"] > 0
    assert table.loc["roc_auc", "significant"]
    assert table.loc["roc_auc", "share_a_better"] > 0.99


# ---------------------------------------------------------------- fairness.py

def test_age_codes_map_to_age_bands():
    labels = group_labels(pd.DataFrame({"AgeCategory": [0, 3, 4, 8, 12]}), "AgeCategory")
    assert labels.tolist() == ["18-39", "18-39", "40-54", "55-64", "75+"]
    assert list(labels.cat.categories) == list(AGE_BANDS)  # youngest first


def test_unknown_age_code_raises():
    with pytest.raises(ValueError):
        group_labels(pd.DataFrame({"AgeCategory": [13]}), "AgeCategory")


def test_text_groups_are_ordered_largest_first():
    labels = group_labels(pd.DataFrame({"Sex": ["Male", "Female", "Female"]}), "Sex")
    assert list(labels.cat.categories) == ["Female", "Male"]


def _two_groups(n=4000, seed=0):
    y, raw = _random_scores(n, seed, prevalence=0.15)
    rng = np.random.default_rng(seed + 1)
    groups = pd.Series(pd.Categorical(rng.choice(["A", "B"], n)), name="Group")
    return y, raw / raw.max(), groups


def test_group_results_add_up_to_overall():
    y, raw, groups = _two_groups()
    table = subgroup_metrics(y, raw, raw, groups, threshold=0.5, n_bootstrap=50, n_jobs=1)
    estimates = table.pivot(index="group", columns="metric", values="estimate")
    sizes = table.drop_duplicates("group").set_index("group")
    assert sizes["n"].sum() == len(y)
    # Overall sensitivity = each group's sensitivity weighted by its number of cases
    weighted = (estimates["sensitivity"] * sizes["n_positive"]).sum() / sizes["n_positive"].sum()
    assert weighted == pytest.approx(threshold_metrics(y, raw, 0.5)["sensitivity"])


def test_injected_bias_is_flagged():
    y, raw, groups = _two_groups()
    biased = np.where(groups == "B", raw + 0.2, raw)  # group B's scores pushed up
    table = subgroup_metrics(y, biased, raw, groups, threshold=0.5, n_bootstrap=200, n_jobs=1)
    b = table.set_index(["group", "metric"]).loc[("B", "false_positive_rate")]
    assert b["difference"] > 0
    assert b["differs_from_overall"]


# ---------------------------------------------------------------- evaluate.py

def test_subtracting_cutoff_gives_identical_decisions():
    """compare_models scores each model at its own cutoff by testing score - cutoff >= 0."""
    y, p = _random_scores(5000, seed=0, prevalence=0.1)
    for cutoff in [p[0], p[123], 0.5]:  # the first two equal a score exactly (a tie)
        assert confusion_counts(y, p - cutoff, 0.0) == confusion_counts(y, p, cutoff)


def test_compare_models_counts_lower_brier_as_a_win():
    rng = np.random.default_rng(0)
    y = (rng.random(3000) < 0.2).astype(int)
    noise = rng.normal(0, 0.05, (2, 3000))
    good = np.clip(np.where(y == 1, 0.6, 0.1) + noise[0], 0.001, 0.999)
    bad = np.clip(0.2 + noise[1], 0.001, 0.999)  # no information
    results = {
        "good": {"raw": good, "calibrated": good, "threshold": 0.35},
        "bad": {"raw": bad, "calibrated": bad, "threshold": 0.2},
    }
    settings = {"n_bootstrap": 100, "confidence_level": 0.95, "seed": 0, "n_jobs": 1}
    table = compare_models("good", ["bad"], results, y, settings).set_index("metric")
    assert table.loc["brier", "difference"] < 0       # good has the lower (better) Brier...
    assert table.loc["brier", "share_a_better"] == 1  # ...and is counted as the winner
    assert table.loc["roc_auc", "share_a_better"] == 1


def test_missing_predictions_fail_early_with_train_command():
    args = SimpleNamespace(quick=True, models=["not_a_model"], n_jobs=None)
    with pytest.raises(FileNotFoundError, match="python -m src.train --quick"):
        resolve_settings(load_config(), args)
