"""Tests for the figures (src/visualization/ and src/visualize.py).

Unit tests check the few calculations the charts do themselves (intervals, robust
standard errors, SHAP values, beeswarm layout). Smoke tests draw every figure from a
fake results folder: two small models are trained on made-up people and evaluated
with the project's own training and evaluation code, so the files the figures read
have exactly the real format. Neither the dataset nor the real results are needed.

Run from the project root:  python -m pytest
"""

import json
import math
import warnings
from pathlib import Path
from types import SimpleNamespace

import joblib
import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, train_test_split

from src.config import PROJECT_ROOT, load_config
from src.data.clean import AGE_ORDER, FEATURE_BINARY, GENHEALTH_ORDER
from src.evaluate import best_by_cv, compare_models, evaluate_model
from src.train import train_one_model, update_summary
from src.visualization.calibration import make_calibration_figures
from src.visualization.eda import make_eda_figures, wilson_interval
from src.visualization.fairness import _points, make_fairness_figures
from src.visualization.interpretability import (
    _swarm_offsets,
    odds_ratio_table,
    plot_odds_ratios,
    plot_shap_dependence,
    plot_shap_summary,
    robust_covariance,
    shap_values,
)
from src.visualization.performance import make_performance_figures
from src.visualization.style import save_figure
from src.visualize import parse_args, resolve_settings

matplotlib.use("Agg")  # draw to files only, no windows

CONFIG = load_config()
MODELS = ["xgboost", "logistic"]  # fewer than 4 models also checks smaller layouts
RACES = ["White", "Hispanic", "Black", "Other", "Asian", "American Indian/Alaskan Native"]
DIABETIC = ["No", "Yes", "No, borderline diabetes", "Yes (during pregnancy)"]
PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"


def _fake_people(n: int, seed: int = 0) -> tuple[pd.DataFrame, pd.Series]:
    """Made-up people with every column of the cleaned data. Heart disease depends on
    age, general health, stroke, smoking and sex, so the models have something to learn."""
    rng = np.random.default_rng(seed)
    X = pd.DataFrame({
        "BMI": rng.normal(28, 6, n).clip(15, 60).round(1),
        # Days in the past 30: mostly 0, with values in every band the charts use
        "PhysicalHealth": rng.choice([0, 0, 0, 0, 2, 5, 10, 20, 30], n),
        "MentalHealth": rng.choice([0, 0, 0, 0, 2, 5, 10, 20, 30], n),
        "SleepTime": rng.choice(np.arange(3, 13), n),
        "AgeCategory": rng.integers(0, len(AGE_ORDER), n),
        "GenHealth": rng.integers(0, len(GENHEALTH_ORDER), n),
        "Sex": rng.choice(["Female", "Male"], n),
        "Race": rng.choice(RACES, n, p=[0.5, 0.1, 0.1, 0.1, 0.1, 0.1]),
        "Diabetic": rng.choice(DIABETIC, n, p=[0.7, 0.1, 0.1, 0.1]),
        **{column: (rng.random(n) < 0.2).astype(int) for column in FEATURE_BINARY},
    }, index=pd.RangeIndex(1000, 1000 + n))  # row ids that don't start at 0, like real ones
    logit = (-3 + 0.3 * X["AgeCategory"] - 0.5 * X["GenHealth"] + 1.2 * X["Stroke"]
             + 0.5 * X["Smoking"] + 0.6 * (X["Sex"] == "Male"))
    y = (rng.random(n) < 1 / (1 + np.exp(-logit))).astype(int)
    return X, pd.Series(y, index=X.index, name="HeartDisease")


def _evaluate(results: Path, X_test: pd.DataFrame, models: list[str]) -> None:
    """Write <results>/evaluation/ with the real evaluation code, as src.evaluate does."""
    settings = {**CONFIG["evaluation"], "seed": 0, "n_jobs": 1, "n_bootstrap": 20}
    evaluated = {}
    for m in models:
        oof = pd.read_csv(results / "predictions" / f"{m}_oof.csv")
        test = pd.read_csv(results / "predictions" / f"{m}_test.csv")
        evaluated[m] = evaluate_model(m, oof, test, X_test.loc[test["row_id"]], settings)
    y = test["y_true"].to_numpy()
    best = best_by_cv(results, models)

    out = results / "evaluation"
    compare_models(best, [m for m in models if m != best], evaluated, y, settings) \
        .to_csv(out / "comparisons.csv", index=False)
    for key, name in [("metrics", "test_metrics"), ("operating_points", "operating_points"),
                      ("calibration", "calibration"), ("fairness", "fairness")]:
        pd.concat([r[key] for r in evaluated.values()]).to_csv(out / f"{name}.csv", index=False)
    (out / "thresholds.json").write_text(
        json.dumps({"models": {m: r["choice"] for m, r in evaluated.items()}}))
    (out / "run_info.json").write_text(json.dumps({"best_model_by_cv": best}))


@pytest.fixture(scope="module")
def fake_run(tmp_path_factory):
    """A complete results folder from the real training and evaluation code, on fake data."""
    X, y = _fake_people(3000)
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.4, stratify=y,
                                                        random_state=0)
    results = tmp_path_factory.mktemp("results")
    for sub in ["models", "cv_results", "predictions", "evaluation"]:
        (results / sub).mkdir()
    settings = {"results_dir": str(results), "seed": 0, "n_iter": 1,
                "scoring": "average_precision", "n_jobs": 1}
    cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=0)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # tiny fake data: convergence warnings are expected
        for name in MODELS:
            update_summary(train_one_model(name, X_train, y_train, X_test, y_test, settings, cv),
                           results)
        _evaluate(results, X_test, MODELS)
    return SimpleNamespace(results=results, X_train=X_train, y_train=y_train, X_test=X_test)


def _assert_saved(paths: list[Path], names: list[str]) -> None:
    """Each figure was saved as a real PNG under the expected name, and closed."""
    assert [p.stem for p in paths] == names
    for path in paths:
        assert path.read_bytes()[:8] == PNG_SIGNATURE
        assert path.stat().st_size > 10_000  # not blank
    assert plt.get_fignums() == []  # no figures left open (they would leak memory)


# ------------------------------------------------------------------ calculations

def test_wilson_interval_matches_published_values():
    lower, upper = wilson_interval(9, 100)
    assert (lower, upper) == (pytest.approx(0.0481, abs=1e-4), pytest.approx(0.1623, abs=1e-4))
    lower, upper = wilson_interval(0, 50)  # no cases seen: interval still has a width
    assert lower == 0
    assert upper == pytest.approx(0.0714, abs=1e-4)


def test_wilson_interval_always_contains_the_rate():
    # At 100% the upper end could round to just below 1, giving a negative error bar
    n = np.arange(1, 2001)
    for successes in [np.zeros_like(n), n, n // 3]:
        lower, upper = wilson_interval(successes, n)
        rate = successes / n
        assert (lower <= rate).all() and (rate <= upper).all()
        assert (lower >= 0).all() and (upper <= 1).all()


def test_percentage_point_labels():
    assert _points(0.005) == "+0.5"
    assert _points(-0.01) == "−1.0"  # typographic minus, as on matplotlib axes
    assert _points(0.0) == "0"


def test_swarm_offsets_stack_equal_values_inside_the_row():
    values = np.array([0.0] * 5 + [1.0] * 3 + [0.5])
    offsets = _swarm_offsets(values, np.random.default_rng(0), half_height=0.4)
    assert np.abs(offsets).max() == pytest.approx(0.4)  # tallest stack fills the row
    assert len(set(offsets[:5])) == 5                    # equal values get different heights
    assert offsets[-1] == 0                              # a lone value stays on the center line
    again = _swarm_offsets(values, np.random.default_rng(0), half_height=0.4)
    assert np.array_equal(offsets, again)                # same seed, same figure


def test_robust_covariance_matches_classic_errors_for_a_correct_unweighted_model():
    # When the model is correct and unweighted, the sandwich and the classic
    # inverse-information standard errors estimate the same thing
    rng = np.random.default_rng(0)
    X = rng.normal(size=(20_000, 3))
    y = (rng.random(len(X)) < 1 / (1 + np.exp(-(-1 + X @ [0.8, -0.5, 0.0])))).astype(int)
    model = LogisticRegression(C=1e6, max_iter=1000).fit(X, y)
    robust = np.sqrt(np.diag(robust_covariance(model, X, y)))
    design = np.column_stack([X, np.ones(len(X))])
    p = model.predict_proba(X)[:, 1]
    classic = np.sqrt(np.diag(np.linalg.inv((design.T * (p * (1 - p))) @ design)))
    np.testing.assert_allclose(robust, classic, rtol=0.05)


def test_odds_ratios_use_natural_units_and_reference_categories(fake_run):
    pipeline = joblib.load(fake_run.results / "models" / "logistic.joblib")
    table = odds_ratio_table(pipeline, fake_run.X_train, fake_run.y_train).set_index("label")
    preprocessor = pipeline.named_steps["preprocess"]
    coef = dict(zip(preprocessor.get_feature_names_out(), pipeline.named_steps["model"].coef_[0]))
    scaler = preprocessor.named_transformers_["scale"]
    age_std = dict(zip(scaler.feature_names_in_, scaler.scale_))["AgeCategory"]

    assert table.loc["Male vs. female", "odds_ratio"] == pytest.approx(
        math.exp(coef["Sex_Male"] - coef["Sex_Female"]))
    assert table.loc["Asian vs. White", "odds_ratio"] == pytest.approx(
        math.exp(coef["Race_Asian"] - coef["Race_White"]))
    assert table.loc["10 years older (two age bands)", "odds_ratio"] == pytest.approx(
        math.exp(coef["AgeCategory"] * 2 / age_std))
    assert table.loc["Ever had a stroke", "odds_ratio"] == pytest.approx(math.exp(coef["Stroke"]))
    assert (table["lower"] < table["odds_ratio"]).all()
    assert (table["odds_ratio"] < table["upper"]).all()


def test_shap_values_add_up_to_the_model_score(fake_run):
    pipeline = joblib.load(fake_run.results / "models" / "xgboost.joblib")
    X = fake_run.X_test.head(300)
    shap, base = shap_values(pipeline, X)
    assert set(shap.columns) == set(X.columns)  # one-hot columns combined per feature
    score = pipeline.named_steps["model"].predict(
        pipeline.named_steps["preprocess"].transform(X), output_margin=True)
    np.testing.assert_allclose(shap.sum(axis=1).to_numpy() + base, score, atol=1e-4)


# -------------------------------------------------------- figures (smoke tests)

@pytest.mark.filterwarnings("error::UserWarning")  # e.g. layout problems fail the test
def test_eda_figures(tmp_path):
    X, y = _fake_people(3000, seed=1)
    _assert_saved(make_eda_figures(X, y, tmp_path),
                  ["eda_age_health", "eda_risk_factors", "eda_numeric_features"])


@pytest.mark.filterwarnings("error::UserWarning")
@pytest.mark.parametrize("make, names", [
    (make_performance_figures,
     ["performance_roc_pr", "performance_model_comparison", "performance_tradeoff"]),
    (make_calibration_figures, ["calibration_reliability", "calibration_risk_distribution"]),
    (make_fairness_figures, ["fairness_error_rates", "fairness_calibration_models"]),
])
def test_figures_from_a_results_folder(make, names, fake_run, tmp_path):
    _assert_saved(make(fake_run.results, tmp_path), names)


@pytest.mark.filterwarnings("error::UserWarning")
def test_interpretability_figures(fake_run, tmp_path):
    inputs = {
        "logistic": joblib.load(fake_run.results / "models" / "logistic.joblib"),
        "X_fit": fake_run.X_train, "y_fit": fake_run.y_train,
        "xgboost": joblib.load(fake_run.results / "models" / "xgboost.joblib"),
        "shap_sample": fake_run.X_test,
    }
    shap, _ = shap_values(inputs["xgboost"], inputs["shap_sample"])
    paths = [
        save_figure(plot_odds_ratios(inputs), "interpretability_odds_ratios", tmp_path),
        save_figure(plot_shap_summary(inputs, shap), "interpretability_shap_summary", tmp_path),
        save_figure(plot_shap_dependence(inputs, shap), "interpretability_shap_dependence",
                    tmp_path),
    ]
    _assert_saved(paths, ["interpretability_odds_ratios", "interpretability_shap_summary",
                          "interpretability_shap_dependence"])


# ------------------------------------------------------------------- runner

def _config_with_results_in(folder: Path) -> dict:
    return {**CONFIG, "output": {"results_dir": str(folder)}}


def test_quick_figures_never_replace_the_committed_ones(tmp_path):
    for run in [tmp_path, tmp_path / "quick"]:
        (run / "evaluation").mkdir(parents=True)
        (run / "evaluation" / "run_info.json").write_text("{}")
        (run / "models").mkdir()
    config = _config_with_results_in(tmp_path)

    quick = resolve_settings(config, parse_args(["--quick"]))
    assert quick["results_dir"] == tmp_path / "quick"
    assert quick["out_dir"] == tmp_path / "quick" / "figures"  # inside git-ignored results/
    full = resolve_settings(config, parse_args([]))
    assert full["out_dir"] == PROJECT_ROOT / CONFIG["visualization"]["figures_dir"]
    assert full["groups"] == ["eda", "performance", "calibration", "fairness", "interpretability"]


def test_runner_explains_what_to_run_when_results_are_missing(tmp_path):
    config = _config_with_results_in(tmp_path)
    with pytest.raises(FileNotFoundError, match="python -m src.evaluate --quick"):
        resolve_settings(config, parse_args(["--quick"]))
    with pytest.raises(FileNotFoundError, match="python -m src.train"):
        resolve_settings(config, parse_args(["--only", "interpretability"]))
    # Data exploration needs only the dataset, not any results
    assert resolve_settings(config, parse_args(["--only", "eda"]))["groups"] == ["eda"]
