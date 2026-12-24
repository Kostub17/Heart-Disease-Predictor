"""Evaluate the trained models on the held-out test set.

Rule: every choice is made on out-of-fold (OOF) training predictions. The test set
is only scored, never used to choose anything.

For each model:
  1. Choose the yes/no cutoff on OOF predictions (config: threshold_strategy).
  2. Fit the calibrator on OOF predictions (config: calibration_method).
  3. Score the test set, with bootstrap confidence intervals:
       ranking metrics (ROC-AUC, PR-AUC)          on raw scores
       decision metrics at the OOF cutoff          on raw scores
       probability metrics (Brier, log loss, ECE)  on calibrated AND raw scores
  4. Fairness: decision, ranking, and calibration metrics per sex, race, and age band.
Then the best model by cross-validation score (so the test set does not pick it) is
compared with each other model using the paired bootstrap. Comparing only the best
model with the others keeps the number of tests small.

Saved to <results_dir>/evaluation/:
  test_metrics.csv      every test metric with its confidence interval
  comparisons.csv       best model minus each other model, with intervals
  thresholds.json       each model's cutoff and what it means
  operating_points.csv  cutoffs for 70/80/90/95% sensitivity: OOF vs. test results
  calibration.csv       reliability tables, raw and calibrated (for calibration plots)
  fairness.csv          per-group metrics with intervals
  run_info.json         settings used

Usage (from the project root):
    python -m src.evaluate                  # evaluate results/ (full training run)
    python -m src.evaluate --quick          # evaluate results/quick/ (fast check)
    python -m src.evaluate --models xgboost logistic
"""

import argparse
import json
import time
from datetime import datetime
from pathlib import Path

import pandas as pd

from src.config import PROJECT_ROOT, load_config
from src.data.preprocess import load_and_split
from src.evaluation.bootstrap import bootstrap_metrics, paired_bootstrap
from src.evaluation.calibration import (
    calibrate,
    expected_calibration_error,
    fit_calibrator,
    reliability_table,
)
from src.evaluation.fairness import fairness_report
from src.evaluation.metrics import (
    baseline_metrics,
    probability_metrics,
    ranking_metrics,
    threshold_metrics,
)
from src.evaluation.thresholds import choose_threshold, operating_points

DECISION_METRICS = ["sensitivity", "specificity", "precision", "npv", "f1", "flagged_rate"]
COMPARISON_DECISION_METRICS = ["sensitivity", "specificity", "precision"]
LOWER_IS_BETTER = {"brier", "log_loss"}
OPERATING_TARGETS = (0.70, 0.80, 0.90, 0.95)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate trained heart disease models.")
    parser.add_argument(
        "--quick", action="store_true",
        help="Evaluate the quick-run results (results/quick/) with fewer bootstrap resamples.",
    )
    parser.add_argument(
        "--models", nargs="+",
        help="Models to evaluate (default: training.models in config.yaml).",
    )
    parser.add_argument(
        "--n-jobs", type=int,
        help="CPU cores to use (default: training.n_jobs in config.yaml).",
    )
    return parser.parse_args()


def resolve_settings(config: dict, args: argparse.Namespace) -> dict:
    """Combine config.yaml's evaluation section with command-line overrides."""
    results_dir = PROJECT_ROOT / config["output"]["results_dir"]
    if args.quick:
        results_dir = results_dir / "quick"

    settings = {
        **config["evaluation"],
        "quick": args.quick,
        "seed": config["seed"],
        "models": args.models or config["training"]["models"],
        "n_jobs": args.n_jobs if args.n_jobs is not None else config["training"]["n_jobs"],
        "results_dir": str(results_dir),
    }
    if args.quick:
        settings["n_bootstrap"] = config["quick"]["n_bootstrap"]

    # Fail early, before any work, if a model has not been trained yet
    pred_dir = results_dir / "predictions"
    missing = [
        m for m in settings["models"]
        if not all((pred_dir / f"{m}_{split}.csv").exists() for split in ("oof", "test"))
    ]
    if missing:
        command = "python -m src.train" + (" --quick" if args.quick else "")
        raise FileNotFoundError(
            f"No saved predictions for {missing} in {pred_dir}. "
            f"Train first: {command} --models {' '.join(missing)}"
        )
    return settings


def _bootstrap_kwargs(settings: dict) -> dict:
    return {
        "n_bootstrap": settings["n_bootstrap"],
        "confidence": settings["confidence_level"],
        "seed": settings["seed"],
        "n_jobs": settings["n_jobs"],
    }


def match_test_features(row_ids: pd.Series, y_true: pd.Series) -> pd.DataFrame:
    """Test-set features (for fairness groups) in the same row order as the predictions.

    Also checks that the saved predictions still match the current train/test split.
    They would not if seed, test_size, or drop_duplicates changed after training.
    """
    _, X_test, _, y_test = load_and_split()
    if (
        len(row_ids) != len(X_test)
        or not row_ids.isin(X_test.index).all()
        or (y_test.loc[row_ids].to_numpy() != y_true.to_numpy()).any()
    ):
        raise ValueError(
            "Saved test predictions don't match the current train/test split. Were seed, "
            "test_size, or drop_duplicates changed after training? Re-run training."
        )
    return X_test.loc[row_ids]


def evaluate_model(name: str, oof: pd.DataFrame, test: pd.DataFrame,
                   features: pd.DataFrame, settings: dict) -> dict:
    """Make the OOF choices for one model, then score its test predictions."""
    y_oof, p_oof = oof["y_true"].to_numpy(), oof["y_prob"].to_numpy()
    y, raw = test["y_true"].to_numpy(), test["y_prob"].to_numpy()
    boot = _bootstrap_kwargs(settings)
    n_bins = settings["calibration_bins"]

    # --- Choices: made on OOF training predictions only ---
    threshold = choose_threshold(y_oof, p_oof, settings)
    calibrator = fit_calibrator(y_oof, p_oof, settings["calibration_method"])
    calibrated = calibrate(calibrator, raw)

    oof_at_cutoff = threshold_metrics(y_oof, p_oof, threshold)
    choice = {
        "threshold": threshold,
        "calibrated_risk_at_threshold": float(calibrate(calibrator, [threshold])[0]),
        "oof": {k: oof_at_cutoff[k] for k in DECISION_METRICS},
    }

    # --- Test metrics with confidence intervals (same resamples for every part) ---
    def decision_fn(y_true, y_prob):
        m = threshold_metrics(y_true, y_prob, threshold)
        return {k: m[k] for k in DECISION_METRICS}

    def probability_fn(y_true, y_prob):
        return {**probability_metrics(y_true, y_prob),
                "ece": expected_calibration_error(y_true, y_prob, n_bins)}

    parts = [
        ("ranking", "raw", bootstrap_metrics(y, raw, ranking_metrics, **boot)),
        ("decision", "raw", bootstrap_metrics(y, raw, decision_fn, **boot)),
        ("probability", "calibrated", bootstrap_metrics(y, calibrated, probability_fn, **boot)),
        ("probability", "raw", bootstrap_metrics(y, raw, probability_fn, **boot)),
    ]
    metrics = pd.concat(
        [table.assign(model=name, kind=kind, scores=scores) for kind, scores, table in parts],
        ignore_index=True,
    )[["model", "kind", "scores", "metric", "estimate", "lower", "upper", "n_valid"]]

    # --- Trade-off table: does a cutoff chosen on OOF give the same results on test? ---
    oof_ops = operating_points(y_oof, p_oof, OPERATING_TARGETS)
    test_ops = pd.DataFrame([threshold_metrics(y, raw, c) for c in oof_ops["threshold"]])
    ops = pd.concat([
        oof_ops[["target_sensitivity", "threshold"]],
        oof_ops[DECISION_METRICS].add_prefix("oof_"),
        test_ops[DECISION_METRICS].add_prefix("test_"),
    ], axis=1)
    ops.insert(0, "model", name)
    ops.insert(3, "calibrated_risk", calibrate(calibrator, ops["threshold"]))

    calibration = pd.concat(
        [reliability_table(y, s, n_bins).assign(model=name, scores=kind)
         for kind, s in [("raw", raw), ("calibrated", calibrated)]],
        ignore_index=True,
    )

    fairness = fairness_report(features, y, raw, calibrated, threshold,
                               settings["subgroup_columns"], **boot)
    fairness.insert(0, "model", name)

    return {
        "metrics": metrics, "choice": choice, "operating_points": ops,
        "calibration": calibration, "fairness": fairness,
        "raw": raw, "calibrated": calibrated, "threshold": threshold,
    }


def best_by_cv(results_dir: Path, models: list[str]) -> str:
    """Model with the highest cross-validation score from training.

    Picking by CV score instead of test score keeps the test set out of the decision.
    """
    summary = pd.read_csv(results_dir / "summary.csv")
    summary = summary[summary["model"].isin(models)]
    return summary.loc[summary["cv_score_mean"].idxmax(), "model"]


def compare_models(best: str, others: list[str], results: dict, y, settings: dict) -> pd.DataFrame:
    """Paired bootstrap: best model minus each other model, on the same test resamples."""
    boot = _bootstrap_kwargs(settings)

    def probability_fn(y_true, y_prob):
        m = probability_metrics(y_true, y_prob)
        return {"brier": m["brier"], "log_loss": m["log_loss"]}

    def decision_fn(y_true, shifted):
        m = threshold_metrics(y_true, shifted, 0.0)
        return {k: m[k] for k in COMPARISON_DECISION_METRICS}

    a = results[best]
    tables = []
    for other in others:
        b = results[other]
        parts = [
            ("ranking", "raw",
             paired_bootstrap(y, a["raw"], b["raw"], ranking_metrics, **boot)),
            ("probability", "calibrated",
             paired_bootstrap(y, a["calibrated"], b["calibrated"], probability_fn, **boot)),
            # Each model has its own cutoff. Subtracting it turns "score >= cutoff" into
            # "shifted score >= 0", so one metric function scores both models' decisions.
            ("decision", "raw",
             paired_bootstrap(y, a["raw"] - a["threshold"], b["raw"] - b["threshold"],
                              decision_fn, **boot)),
        ]
        tables += [t.assign(model_a=best, model_b=other, kind=k, scores=s) for k, s, t in parts]

    result = pd.concat(tables, ignore_index=True)
    # paired_bootstrap counts resamples where A is HIGHER; for these metrics lower wins
    lower = result["metric"].isin(LOWER_IS_BETTER)
    result.loc[lower, "share_a_better"] = 1 - result.loc[lower, "share_a_better"]
    return result[["model_a", "model_b", "kind", "scores", "metric", "difference",
                   "lower", "upper", "share_a_better", "significant", "n_valid"]]


def _wide(metrics: pd.DataFrame, columns: dict) -> pd.DataFrame:
    """One row per model; one 'estimate [lower, upper]' column per (scores, metric)."""
    table = {}
    for (scores, metric), label in columns.items():
        rows = metrics[(metrics["scores"] == scores) & (metrics["metric"] == metric)]
        table[label] = pd.Series(
            [f"{r.estimate:.3f} [{r.lower:.3f}, {r.upper:.3f}]" for r in rows.itertuples()],
            index=rows["model"].to_numpy(),
        )
    return pd.DataFrame(table)


def print_summary(settings, y, metrics, choices, comparisons, fairness, best) -> None:
    base = baseline_metrics(y)
    print(f"\n=== Test set results: {len(y):,} people, 95% intervals from "
          f"{settings['n_bootstrap']} bootstrap resamples ===")
    print(f"No-skill baseline: heart disease rate {base['prevalence']:.3f} -> "
          f"PR-AUC {base['pr_auc']:.3f}, ROC-AUC 0.500, Brier {base['brier']:.4f}")

    print("\nRanking (raw scores):")
    print(_wide(metrics, {("raw", "roc_auc"): "ROC-AUC", ("raw", "pr_auc"): "PR-AUC"}).to_string())

    print("\nProbability accuracy (calibration fit on OOF, applied to test):")
    print(_wide(metrics, {
        ("raw", "brier_skill"): "Brier skill (raw)",
        ("calibrated", "brier_skill"): "Brier skill (calibrated)",
        ("raw", "ece"): "ECE (raw)",
        ("calibrated", "ece"): "ECE (calibrated)",
    }).to_string())

    print(f"\nDecisions at each model's OOF cutoff "
          f"(target sensitivity {settings['target_sensitivity']:.2f}):")
    decisions = _wide(metrics, {
        ("raw", "sensitivity"): "Sensitivity",
        ("raw", "specificity"): "Specificity",
        ("raw", "precision"): "Precision",
        ("raw", "flagged_rate"): "Flagged",
    })
    decisions.insert(0, "Cutoff", pd.Series(
        {m: f"{c['threshold']:.4f}" for m, c in choices.items()}))
    decisions.insert(1, "Risk at cutoff", pd.Series(
        {m: f"{c['calibrated_risk_at_threshold']:.3f}" for m, c in choices.items()}))
    print(decisions.to_string())

    if not comparisons.empty:
        print(f"\nBest model by cross-validation: {best}. Paired differences "
              f"({best} minus other; * = interval excludes 0; for Brier, negative = {best} better):")
        shown = ["roc_auc", "pr_auc", "brier", "specificity"]
        c = comparisons[comparisons["metric"].isin(shown)].copy()
        c["cell"] = [
            f"{r.difference:+.4f} [{r.lower:+.4f}, {r.upper:+.4f}]{'*' if r.significant else ''}"
            for r in c.itertuples()
        ]
        print(c.pivot(index="model_b", columns="metric", values="cell")[shown].to_string())

    print(f"\nFairness ({best}, at its cutoff; * = overall value outside the group's interval):")
    f = fairness[fairness["model"] == best].copy()
    f["cell"] = [
        f"{r.estimate:.3f} [{r.lower:.3f}, {r.upper:.3f}]{'*' if r.differs_from_overall else ''}"
        for r in f.itertuples()
    ]
    shown = ["sensitivity", "false_positive_rate", "calibration_gap"]
    order = f.drop_duplicates(["attribute", "group"])[["attribute", "group", "n", "n_positive"]]
    table = f[f["metric"].isin(shown)].pivot(
        index=["attribute", "group", "n", "n_positive"], columns="metric", values="cell")[shown]
    print(table.reindex(pd.MultiIndex.from_frame(order)).to_string())


def main() -> None:
    args = parse_args()
    config = load_config()
    settings = resolve_settings(config, args)
    results_dir = Path(settings["results_dir"])
    out = results_dir / "evaluation"
    out.mkdir(parents=True, exist_ok=True)
    start = time.time()

    pred_dir = results_dir / "predictions"
    predictions = {
        m: (pd.read_csv(pred_dir / f"{m}_oof.csv"), pd.read_csv(pred_dir / f"{m}_test.csv"))
        for m in settings["models"]
    }
    reference = predictions[settings["models"][0]][1]
    for m, (_, test) in predictions.items():
        if not test["row_id"].equals(reference["row_id"]):
            raise ValueError(f"{m} test predictions are not in the same row order as the others")
    features = match_test_features(reference["row_id"], reference["y_true"])
    y_test = reference["y_true"].to_numpy()

    print(f"{'QUICK' if settings['quick'] else 'FULL'} EVALUATION of {results_dir}")
    print(f"Models: {settings['models']} | {settings['n_bootstrap']} bootstrap resamples\n")

    results = {}
    for name in settings["models"]:
        t = time.time()
        results[name] = evaluate_model(name, *predictions[name], features, settings)
        print(f"{name}: evaluated in {time.time() - t:.0f} s")

    best = best_by_cv(results_dir, settings["models"])
    others = [m for m in settings["models"] if m != best]
    t = time.time()
    comparisons = compare_models(best, others, results, y_test, settings) if others else pd.DataFrame()
    print(f"comparisons: {time.time() - t:.0f} s")

    # --- Save everything ---
    metrics = pd.concat([r["metrics"] for r in results.values()], ignore_index=True)
    fairness = pd.concat([r["fairness"] for r in results.values()], ignore_index=True)
    choices = {m: r["choice"] for m, r in results.items()}

    metrics.to_csv(out / "test_metrics.csv", index=False)
    comparisons.to_csv(out / "comparisons.csv", index=False)
    pd.concat([r["operating_points"] for r in results.values()]) \
        .to_csv(out / "operating_points.csv", index=False)
    pd.concat([r["calibration"] for r in results.values()]) \
        .to_csv(out / "calibration.csv", index=False)
    fairness.to_csv(out / "fairness.csv", index=False)
    with open(out / "thresholds.json", "w", encoding="utf-8") as f:
        json.dump({
            "strategy": settings["threshold_strategy"],
            "target_sensitivity": settings["target_sensitivity"],
            "chosen_on": "out-of-fold training predictions",
            "models": choices,
        }, f, indent=2)
    with open(out / "run_info.json", "w", encoding="utf-8") as f:
        json.dump({
            "finished": datetime.now().isoformat(timespec="seconds"),
            "minutes": round((time.time() - start) / 60, 2),
            "best_model_by_cv": best,
            "settings": settings,
        }, f, indent=2)

    print_summary(settings, y_test, metrics, choices, comparisons, fairness, best)
    print(f"\nResults saved to {out} ({(time.time() - start) / 60:.1f} min)")


if __name__ == "__main__":
    main()
