"""Make every figure: data exploration, model performance, calibration, fairness, and
model explanations.

Reads what src.train and src.evaluate saved, so run those first. Each group of
figures comes from one module in src/visualization/. Data exploration always uses
the full training set (it describes the data, not a model).

Saved to:
  full run   figures/                (committed to git, shown in the README)
  --quick    results/quick/figures/  (git-ignored: quick results come from a small
                                      sample and must not replace the real figures)

Usage (from the project root):
    python -m src.visualize                    # every figure from results/
    python -m src.visualize --quick            # every figure from results/quick/
    python -m src.visualize --only fairness interpretability
"""

import argparse
import time
from pathlib import Path

import matplotlib

from src.config import PROJECT_ROOT, load_config
from src.data.preprocess import load_and_split
from src.visualization.calibration import make_calibration_figures
from src.visualization.eda import make_eda_figures
from src.visualization.fairness import make_fairness_figures
from src.visualization.interpretability import make_interpretability_figures
from src.visualization.performance import make_performance_figures

GROUPS = ["eda", "performance", "calibration", "fairness", "interpretability"]
NEEDS_EVALUATION = {"performance", "calibration", "fairness"}  # read results/.../evaluation/
RESULTS_MAKERS = {
    "performance": make_performance_figures,
    "calibration": make_calibration_figures,
    "fairness": make_fairness_figures,
    "interpretability": make_interpretability_figures,
}


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Make every figure from saved results.")
    parser.add_argument(
        "--quick", action="store_true",
        help="Use the quick-run results (results/quick/); save to results/quick/figures/.",
    )
    parser.add_argument(
        "--only", nargs="+", choices=GROUPS, metavar="GROUP",
        help=f"Make only these groups of figures: {', '.join(GROUPS)} (default: all).",
    )
    return parser.parse_args(argv)


def resolve_settings(config: dict, args: argparse.Namespace) -> dict:
    """Where to read results from, where to save figures, and which groups to make."""
    results_dir = PROJECT_ROOT / config["output"]["results_dir"]
    if args.quick:
        results_dir = results_dir / "quick"
        out_dir = results_dir / "figures"
    else:
        out_dir = PROJECT_ROOT / config["visualization"]["figures_dir"]
    groups = [g for g in GROUPS if g in (args.only or GROUPS)]

    # Fail early, before any work, if the results these figures need don't exist yet
    flag = " --quick" if args.quick else ""
    if NEEDS_EVALUATION & set(groups) and not (results_dir / "evaluation" / "run_info.json").exists():
        raise FileNotFoundError(
            f"No evaluation results in {results_dir / 'evaluation'}. "
            f"Run first: python -m src.train{flag}, then python -m src.evaluate{flag}"
        )
    if "interpretability" in groups and not (results_dir / "models").is_dir():
        raise FileNotFoundError(
            f"No trained models in {results_dir / 'models'}. Run first: python -m src.train{flag}"
        )
    return {"results_dir": results_dir, "out_dir": out_dir, "groups": groups, "quick": args.quick}


def make_group(group: str, results_dir: Path, out_dir: Path) -> list[Path]:
    """Make one group of figures; returns the saved file paths."""
    if group == "eda":
        X_train, _, y_train, _ = load_and_split()
        return make_eda_figures(X_train, y_train, out_dir)
    return RESULTS_MAKERS[group](results_dir, out_dir)


def main(argv: list[str] | None = None) -> None:
    # Draw straight to files: no windows open, and it works on machines without a display
    matplotlib.use("Agg")
    settings = resolve_settings(load_config(), parse_args(argv))
    print(f"{'QUICK' if settings['quick'] else 'FULL'} FIGURES from {settings['results_dir']}")
    print(f"Saving to {settings['out_dir']}\n")

    start, total = time.time(), 0
    for group in settings["groups"]:
        t = time.time()
        paths = make_group(group, settings["results_dir"], settings["out_dir"])
        total += len(paths)
        print(f"{group}: {len(paths)} figures ({time.time() - t:.1f} s)")
        for path in paths:
            print(f"  {path.name}")
    print(f"\n{total} figures saved to {settings['out_dir']} ({time.time() - start:.0f} s)")


if __name__ == "__main__":
    main()
