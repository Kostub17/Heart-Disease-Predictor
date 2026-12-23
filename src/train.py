"""Tune and train every model listed in config.yaml.

For each model:
  1. Randomized hyperparameter search with stratified k-fold cross-validation on the
     TRAINING set, maximizing the configured metric (PR-AUC by default).
  2. Refit the best settings on the full training set.
  3. Save the fitted model, all CV results, out-of-fold predictions on the training
     set, and predicted probabilities on the test set.

The test set is never used to choose anything here; its predictions are only saved.
Scoring them happens in the evaluation step.

Usage (from the project root):
    python -m src.train                          # full run, settings from config.yaml
    python -m src.train --quick                  # fast check on a small sample
    python -m src.train --models logistic knn    # only some models
"""

import argparse
import json
import time
from datetime import datetime
from pathlib import Path

import joblib
import pandas as pd
from sklearn.base import clone
from sklearn.model_selection import (
    RandomizedSearchCV,
    StratifiedKFold,
    cross_val_predict,
    train_test_split,
)

from src.config import PROJECT_ROOT, load_config
from src.data.preprocess import load_and_split
from src.models import get_model


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Tune and train heart disease models.")
    parser.add_argument(
        "--quick", action="store_true",
        help="Fast check: small training sample and few tries (settings in config 'quick').",
    )
    parser.add_argument(
        "--models", nargs="+",
        help="Models to run (default: training.models in config.yaml).",
    )
    parser.add_argument(
        "--n-jobs", type=int,
        help="CPU cores to use (default: training.n_jobs in config.yaml).",
    )
    return parser.parse_args()


def resolve_settings(config: dict, args: argparse.Namespace) -> dict:
    """Combine config.yaml with command-line overrides into one settings dict."""
    training = config["training"]
    settings = {
        "quick": args.quick,
        "seed": config["seed"],
        "models": args.models or training["models"],
        "scoring": training["scoring"],
        "cv_folds": training["cv_folds"],
        "n_iter": training["n_iter"],
        "n_jobs": args.n_jobs if args.n_jobs is not None else training["n_jobs"],
        "sample_size": None,
    }
    if args.quick:
        quick = config["quick"]
        settings.update(
            cv_folds=quick["cv_folds"],
            n_iter=quick["n_iter"],
            sample_size=quick["sample_size"],
        )

    results_dir = PROJECT_ROOT / config["output"]["results_dir"]
    # Quick runs go to their own folder so they never overwrite real results
    settings["results_dir"] = str(results_dir / "quick" if args.quick else results_dir)

    for name in settings["models"]:
        get_model(name)  # fail early on a typo, before any training starts
    return settings


def _to_plain(value):
    """Convert numpy numbers to plain Python so they can be saved as JSON."""
    return value.item() if hasattr(value, "item") else value


def train_one_model(name, X_train, y_train, X_test, y_test, settings, cv) -> dict:
    """Tune, refit, and save one model. Returns a summary row."""
    module = get_model(name)
    out = Path(settings["results_dir"])

    search = RandomizedSearchCV(
        estimator=module.build_pipeline(settings["seed"]),
        param_distributions=module.PARAM_DISTRIBUTIONS,
        n_iter=settings["n_iter"],
        scoring=settings["scoring"],
        cv=cv,
        n_jobs=settings["n_jobs"],
        refit=True,                    # retrain best settings on all training data
        random_state=settings["seed"],
        error_score="raise",           # a failing setting stops the run instead of hiding
        verbose=1,
    )
    start = time.time()
    search.fit(X_train, y_train)
    search_minutes = (time.time() - start) / 60

    # Out-of-fold predictions: every training row is predicted by a copy of the best
    # model that did NOT train on it. Used later to choose a decision threshold and to
    # calibrate probabilities without touching the test set.
    oof_prob = cross_val_predict(
        clone(search.best_estimator_), X_train, y_train,
        cv=cv, method="predict_proba", n_jobs=settings["n_jobs"],
    )[:, 1]

    test_prob = search.best_estimator_.predict_proba(X_test)[:, 1]

    # Save everything for this model
    joblib.dump(search.best_estimator_, out / "models" / f"{name}.joblib")
    pd.DataFrame(search.cv_results_).to_csv(out / "cv_results" / f"{name}.csv", index=False)
    pd.DataFrame({"row_id": X_train.index, "y_true": y_train.values, "y_prob": oof_prob}) \
        .to_csv(out / "predictions" / f"{name}_oof.csv", index=False)
    pd.DataFrame({"row_id": X_test.index, "y_true": y_test.values, "y_prob": test_prob}) \
        .to_csv(out / "predictions" / f"{name}_test.csv", index=False)

    best = search.best_index_
    return {
        "model": name,
        "cv_score_mean": search.best_score_,
        "cv_score_std": search.cv_results_["std_test_score"][best],
        "scoring": settings["scoring"],
        "best_params": json.dumps({k: _to_plain(v) for k, v in search.best_params_.items()}),
        "search_minutes": round(search_minutes, 2),
        "n_train": len(X_train),
    }


def update_summary(row: dict, results_dir: Path) -> pd.DataFrame:
    """Add/replace this model's row in summary.csv, so models can be run separately."""
    path = results_dir / "summary.csv"
    summary = pd.read_csv(path) if path.exists() else pd.DataFrame()
    if not summary.empty:
        summary = summary[summary["model"] != row["model"]]
    summary = pd.concat([summary, pd.DataFrame([row])], ignore_index=True)
    summary = summary.sort_values("cv_score_mean", ascending=False)
    summary.to_csv(path, index=False)
    return summary


def main() -> None:
    args = parse_args()
    config = load_config()
    settings = resolve_settings(config, args)

    results_dir = Path(settings["results_dir"])
    for sub in ["models", "cv_results", "predictions"]:
        (results_dir / sub).mkdir(parents=True, exist_ok=True)

    X_train, X_test, y_train, y_test = load_and_split()
    if settings["sample_size"]:
        X_train, _, y_train, _ = train_test_split(
            X_train, y_train, train_size=settings["sample_size"],
            stratify=y_train, random_state=settings["seed"],
        )

    # Same folds for every model, so their CV scores are directly comparable
    cv = StratifiedKFold(n_splits=settings["cv_folds"], shuffle=True, random_state=settings["seed"])

    print(f"{'QUICK RUN' if settings['quick'] else 'FULL RUN'}: "
          f"{len(X_train):,} training rows, {len(X_test):,} test rows")
    print(f"Models: {settings['models']} | {settings['n_iter']} tries x "
          f"{settings['cv_folds']} folds | scoring: {settings['scoring']}\n")

    # Record exactly what produced these results
    run_info = {
        "started": datetime.now().isoformat(timespec="seconds"),
        "settings": settings,
        "config": config,
    }
    with open(results_dir / "run_info.json", "w", encoding="utf-8") as f:
        json.dump(run_info, f, indent=2)

    for name in settings["models"]:
        print(f"=== {name} ===")
        row = train_one_model(name, X_train, y_train, X_test, y_test, settings, cv)
        summary = update_summary(row, results_dir)
        print(f"Best CV {row['scoring']}: {row['cv_score_mean']:.4f} "
              f"+/- {row['cv_score_std']:.4f} ({row['search_minutes']} min)")
        print(f"Best params: {row['best_params']}\n")

    print("=== Summary (cross-validation on training set) ===")
    print(summary[["model", "cv_score_mean", "cv_score_std", "search_minutes"]]
          .to_string(index=False))
    print(f"\nResults saved to {results_dir}")


if __name__ == "__main__":
    main()
