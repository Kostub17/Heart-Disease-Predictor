"""Data exploration charts: how the heart disease rate differs across groups of people.

Uses the TRAINING set only, so nothing about the test set influences any decision,
not even through looking at charts.

Figures:
  eda_age_health        rate by age group and by self-rated general health
  eda_risk_factors      rate without vs. with each yes/no risk factor
  eda_numeric_features  rate by BMI, sleep, and days of poor physical/mental health

Every rate has a 95% Wilson interval (accurate even for small groups or rates near 0).
These are associations in survey data, not causes: e.g. heavy drinkers show a LOWER
rate, which likely reflects who drinks (people who become ill often stop), not a
protective effect.
"""

from pathlib import Path

import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.ticker import PercentFormatter

from src.data.clean import AGE_ORDER, GENHEALTH_ORDER
from src.visualization.style import (
    AFTER,
    BEFORE,
    INK,
    INK_SECONDARY,
    REFERENCE,
    SURFACE,
    new_figure,
    save_figure,
    set_titles,
)

Z = 1.96  # 95% interval
AGE_LABELS = [a.replace("80 or older", "80+") for a in AGE_ORDER]

# (column, label, value meaning "without", value meaning "with")
RISK_FACTORS = [
    ("Stroke", "Ever had a stroke", 0, 1),
    ("KidneyDisease", "Kidney disease", 0, 1),
    ("DiffWalking", "Difficulty walking", 0, 1),
    ("Diabetic", "Diabetes", "No", "Yes"),  # borderline / pregnancy-only left out
    ("Smoking", "Smoked 100+ cigarettes", 0, 1),
    ("SkinCancer", "Skin cancer", 0, 1),
    ("Asthma", "Asthma", 0, 1),
    ("Sex", "Male (vs. female)", "Female", "Male"),
    ("PhysicalActivity", "Exercised in past 30 days", 0, 1),
    ("AlcoholDrinking", "Heavy drinking", 0, 1),
]

# column: (panel title, bin edges [left-closed], bin labels)
NUMERIC_BINS = {
    "BMI": ("BMI", [0, 18.5, 25, 30, 35, 40, np.inf],
            ["<18.5", "18.5–25", "25–30", "30–35", "35–40", "40+"]),
    "SleepTime": ("Sleep (hours per night)", [0, 4.5, 5.5, 6.5, 7.5, 8.5, 9.5, np.inf],
                  ["≤4", "5", "6", "7", "8", "9", "10+"]),
    "PhysicalHealth": ("Days of poor physical health (past 30)",
                       [0, 0.5, 2.5, 7.5, 14.5, 29.5, np.inf],
                       ["0", "1–2", "3–7", "8–14", "15–29", "30"]),
    "MentalHealth": ("Days of poor mental health (past 30)",
                     [0, 0.5, 2.5, 7.5, 14.5, 29.5, np.inf],
                     ["0", "1–2", "3–7", "8–14", "15–29", "30"]),
}


def wilson_interval(successes, n):
    """95% Wilson interval for `successes` out of `n` (numbers or arrays): (lower, upper)."""
    successes, n = np.asarray(successes, dtype=float), np.asarray(n, dtype=float)
    p = successes / n
    denom = 1 + Z**2 / n
    center = (p + Z**2 / (2 * n)) / denom
    half = Z * np.sqrt(p * (1 - p) / n + Z**2 / (4 * n**2)) / denom
    # The interval always contains p and lies in [0, 1]; enforcing that removes rounding
    # noise (at p = 1 the upper end can come out as 0.9999999999999999, which would give
    # an error bar of negative length)
    return np.clip(np.minimum(center - half, p), 0, 1), np.clip(np.maximum(center + half, p), 0, 1)


def rate_with_ci(y) -> tuple[float, float, float]:
    """Heart disease rate with a 95% Wilson interval: (rate, lower, upper)."""
    y = np.asarray(y)
    if len(y) == 0:
        raise ValueError("Cannot compute a rate for an empty group")
    lower, upper = wilson_interval(y.sum(), len(y))
    return float(y.mean()), float(lower), float(upper)


def rates_by(y, groups, order) -> pd.DataFrame:
    """Rate and interval for each group, in the given order: group, n, rate, lower, upper."""
    y, groups = np.asarray(y), np.asarray(groups)
    rows = []
    for g in order:
        in_group = groups == g
        rate, lower, upper = rate_with_ci(y[in_group])
        rows.append({"group": g, "n": int(in_group.sum()), "rate": rate,
                     "lower": lower, "upper": upper})
    return pd.DataFrame(rows)


def risk_factor_table(X: pd.DataFrame, y) -> pd.DataFrame:
    """Rate without and with each risk factor, sorted by the gap (largest first)."""
    y = np.asarray(y)
    rows = []
    for column, label, without, with_ in RISK_FACTORS:
        values = X[column].to_numpy()
        row = {"factor": label, "share_with": float(np.mean(values == with_))}
        for name, value in [("without", without), ("with", with_)]:
            rate, lower, upper = rate_with_ci(y[values == value])
            row.update({f"rate_{name}": rate, f"lower_{name}": lower, f"upper_{name}": upper})
        row["difference"] = row["rate_with"] - row["rate_without"]
        rows.append(row)
    return pd.DataFrame(rows).sort_values("difference", ascending=False, ignore_index=True)


def _overall_line(ax, overall: float, vertical: bool = False, label: bool = True) -> None:
    """Gray reference line at the overall rate, labeled in secondary ink."""
    text = f"All people {overall:.1%}"
    if vertical:
        ax.axvline(overall, color=REFERENCE, lw=1, zorder=1)
        if label:
            ax.annotate(text, (overall, 1), xycoords=("data", "axes fraction"),
                        xytext=(4, 0), textcoords="offset points", ha="left", va="top",
                        fontsize=8.5, color=INK_SECONDARY)
    else:
        ax.axhline(overall, color=REFERENCE, lw=1, zorder=1)
        if label:
            ax.annotate(text, (0, overall), xycoords=("axes fraction", "data"),
                        xytext=(2, 3), textcoords="offset points", ha="left", va="bottom",
                        fontsize=8.5, color=INK_SECONDARY)


def _ordered_panel(ax, table: pd.DataFrame, labels, title: str, overall: float,
                   label_overall: bool = True) -> None:
    """Rates for ordered groups: dots with intervals, a faint connecting line, and
    the first and last values labeled."""
    x = np.arange(len(table))
    rate = table["rate"].to_numpy()
    ax.plot(x, rate, color=AFTER, lw=1, alpha=0.4, zorder=2)
    ax.errorbar(x, rate, yerr=[rate - table["lower"], table["upper"] - rate], fmt="o",
                color=AFTER, ecolor=AFTER, elinewidth=1, capsize=0, ms=6,
                mec=SURFACE, mew=1.5, zorder=3)
    for i in (0, len(table) - 1):
        ax.annotate(f"{rate[i]:.1%}", (x[i], table["upper"].iloc[i]), xytext=(0, 5),
                    textcoords="offset points", ha="center", va="bottom",
                    fontsize=8.5, color=INK)
    _overall_line(ax, overall, label=label_overall)
    ax.set_xticks(x, labels)
    ax.set_xlim(-0.5, len(table) - 0.5)  # room for the end labels at both edges
    ax.set_title(title)
    ax.grid(axis="x", visible=False)
    ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))


def plot_rate_by_age_and_health(X: pd.DataFrame, y):
    overall = float(np.mean(y))
    age = rates_by(y, X["AgeCategory"], range(len(AGE_ORDER)))
    health = rates_by(y, X["GenHealth"], range(len(GENHEALTH_ORDER)))

    fig, (ax_age, ax_health) = new_figure(1, 2, width=11, height=4.2, sharey=True,
                                          gridspec_kw={"width_ratios": [2.4, 1]})
    _ordered_panel(ax_age, age, AGE_LABELS, "Age group", overall)
    _ordered_panel(ax_health, health, GENHEALTH_ORDER, "Self-rated general health", overall,
                   label_overall=False)
    ax_age.set_ylabel("Has heart disease")
    ax_age.set_ylim(0, 1.12 * max(age["upper"].max(), health["upper"].max()))  # label headroom
    set_titles(fig, "Heart disease rate by age and self-rated health",
               f"Share of people with heart disease in each group, with 95% intervals "
               f"· training set, {len(y):,} people")
    return fig


def plot_risk_factors(X: pd.DataFrame, y):
    table = risk_factor_table(X, y)
    overall = float(np.mean(y))
    fig, ax = new_figure(width=8.5, height=5.2)
    ypos = np.arange(len(table))[::-1]  # largest gap at the top

    for yp, r in zip(ypos, table.itertuples()):
        ax.plot([r.rate_without, r.rate_with], [yp, yp], color=BEFORE, lw=2, alpha=0.6, zorder=2)
    for name, color in [("without", BEFORE), ("with", AFTER)]:
        rate = table[f"rate_{name}"].to_numpy()
        ax.errorbar(rate, ypos, xerr=[rate - table[f"lower_{name}"], table[f"upper_{name}"] - rate],
                    fmt="o", color=color, ecolor=color, elinewidth=1, capsize=0, ms=8,
                    mec=SURFACE, mew=1.5, zorder=3)

    # One number per row: the rate WITH the factor, on the outer side of the dark dot
    for yp, r in zip(ypos, table.itertuples()):
        if r.rate_with >= r.rate_without:
            xy, offset, ha = (r.upper_with, yp), 7, "left"
        else:
            xy, offset, ha = (r.lower_with, yp), -7, "right"
        ax.annotate(f"{r.rate_with:.0%}", xy, xytext=(offset, 0), textcoords="offset points",
                    ha=ha, va="center", fontsize=8.5, color=INK)

    _overall_line(ax, overall, vertical=True)
    share = [f"{s:.0%}" if s >= 0.01 else f"{s:.1%}" for s in table["share_with"]]
    ax.set_yticks(ypos, [f"{f}  ({s} of people)" for f, s in zip(table["factor"], share)])
    ax.set_ylim(-0.7, len(table) - 0.3)
    ax.set_xlim(left=0)
    ax.xaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    ax.set_xlabel("Has heart disease")
    ax.grid(axis="y", visible=False)
    ax.tick_params(axis="y", length=0)
    ax.legend(handles=[
        Line2D([], [], ls="", marker="o", ms=8, color=BEFORE, mec=SURFACE, label="Without the factor"),
        Line2D([], [], ls="", marker="o", ms=8, color=AFTER, mec=SURFACE, label="With the factor"),
    ], loc="lower right")
    set_titles(fig, "Heart disease rate without vs. with each risk factor",
               f"Dots: rate among people without (light) and with (dark) the factor, 95% intervals; "
               f"number = rate with it\nSorted by the gap · training set, {len(y):,} people "
               f"· diabetes compares “Yes” with “No”")
    return fig


def plot_numeric_features(X: pd.DataFrame, y):
    overall = float(np.mean(y))
    fig, axes = new_figure(2, 2, width=10, height=6.6, sharey=True)
    top = 0.0
    for ax, (column, (title, edges, labels)) in zip(axes.flat, NUMERIC_BINS.items()):
        table = rates_by(y, pd.cut(X[column], edges, labels=labels, right=False), labels)
        # No in-panel label for the overall line: no spot is free in every panel,
        # so the subtitle explains it instead
        _ordered_panel(ax, table, labels, title, overall, label_overall=False)
        top = max(top, table["upper"].max())
    for ax in axes[:, 0]:
        ax.set_ylabel("Has heart disease")
    axes[0, 0].set_ylim(0, 1.12 * top)  # label headroom
    set_titles(fig, "Heart disease rate by BMI, sleep, and days of poor health",
               f"Share of people with heart disease in each range, with 95% intervals; "
               f"gray line = all people ({overall:.1%}) · training set, {len(y):,} people")
    return fig


def make_eda_figures(X: pd.DataFrame, y, out_dir: str | Path | None = None) -> list[Path]:
    """Create and save every data exploration figure. Pass the TRAINING set."""
    return [
        save_figure(plot_rate_by_age_and_health(X, y), "eda_age_health", out_dir),
        save_figure(plot_risk_factors(X, y), "eda_risk_factors", out_dir),
        save_figure(plot_numeric_features(X, y), "eda_numeric_features", out_dir),
    ]


if __name__ == "__main__":
    from src.data.preprocess import load_and_split

    X_train, _, y_train, _ = load_and_split()
    for path in make_eda_figures(X_train, y_train):
        print(f"Saved {path}")
