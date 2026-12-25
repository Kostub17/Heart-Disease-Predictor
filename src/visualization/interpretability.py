"""Model explanations: which features drive the predictions, and in which direction?

Figures:
  interpretability_odds_ratios      logistic regression: odds ratio of each feature in
                                    natural units (10 years older, Yes vs. No, ...), each
                                    adjusted for all other features, with 95% intervals
  interpretability_shap_summary     XGBoost: average impact of each feature (mean |SHAP|)
                                    and the impact for each person, colored by the value
  interpretability_shap_dependence  XGBoost: how the impact changes with age, general
                                    health, sleep and BMI (can be non-linear, unlike LR)

Odds-ratio intervals use robust (sandwich) standard errors, computed on exactly the
rows the model was trained on (found through the row ids in its out-of-fold
predictions, so quick runs on a sample work too). The usual formula would be wrong
here because the model is trained with class weights.

SHAP values come from XGBoost itself (pred_contribs=True: exact TreeSHAP, no extra
package), on a random sample of test-set people. For each person they add up to the
model's raw score in log-odds. The model was trained with class weights, so the raw
score is not a calibrated risk: SHAP values show which features push a person's score
up or down and by how much, relative to each other.

Everything here describes associations the models learned from survey data, not causes.
"""

from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import xgboost as xgb
from matplotlib.cm import ScalarMappable
from matplotlib.colors import LinearSegmentedColormap, Normalize
from matplotlib.lines import Line2D
from matplotlib.ticker import FixedLocator, FuncFormatter, NullLocator
from scipy.stats import norm
from sklearn.utils.class_weight import compute_sample_weight

from src.config import load_config
from src.data.clean import FEATURE_CATEGORICAL, FEATURE_NUMERIC, GENHEALTH_ORDER
from src.data.preprocess import load_and_split
from src.visualization.eda import AGE_LABELS
from src.visualization.fairness import GROUP_LABELS
from src.visualization.performance import default_results_dir
from src.visualization.style import (
    BLUE_RAMP,
    CONTEXT,
    GRID,
    INK,
    INK_SECONDARY,
    REFERENCE,
    dot,
    dot_handle,
    model_color,
    new_figure,
    save_figure,
    set_titles,
)

_CONFIG = load_config()
SEED = _CONFIG["seed"]
SHAP_SAMPLE_SIZE = _CONFIG["visualization"]["shap_sample_size"]
Z = norm.ppf(0.5 + _CONFIG["evaluation"]["confidence_level"] / 2)  # 1.96 for 95%

HEADER_GAP = 0.5         # extra space before each section header row
MIN_AVERAGE_PEOPLE = 30  # dependence plots: average line only where this many people

# Light end starts one step in, so low values stay visible on white
VALUE_CMAP = LinearSegmentedColormap.from_list("feature_value", BLUE_RAMP[1:])

# Row labels for the SHAP charts; the note says what a dark (high) value means
FEATURE_LABELS = {
    "AgeCategory": "Age",
    "GenHealth": "General health (dark = excellent)",
    "Sex": "Sex (dark = male)",
    "Diabetic": "Diabetes (dark = yes, mid = borderline)",
    "Smoking": "Smoker",
    "Stroke": "Ever had a stroke",
    "DiffWalking": "Difficulty walking",
    "PhysicalHealth": "Days of poor physical health",
    "KidneyDisease": "Kidney disease",
    "SleepTime": "Sleep (hours per night)",
    "BMI": "BMI",
    "Asthma": "Asthma",
    "Race": "Race / ethnicity (gray: no order)",
    "MentalHealth": "Days of poor mental health",
    "AlcoholDrinking": "Heavy drinking",
    "SkinCancer": "Skin cancer",
    "PhysicalActivity": "Physically active",
}
# Diabetes colored by severity; borderline and pregnancy-only sit in the middle
DIABETES_LEVEL = {"No": 0.0, "No, borderline diabetes": 0.5, "Yes (during pregnancy)": 0.5,
                  "Yes": 1.0}
DIABETES_LABELS = {"Yes": "Diabetes", "No, borderline diabetes": "Borderline diabetes",
                   "Yes (during pregnancy)": "Diabetes only during pregnancy"}

# (feature, panel title, tick labels for codes 0..n or None, (low, high) range shown or None)
DEPENDENCE = [
    ("AgeCategory", "Age", AGE_LABELS, None),
    ("GenHealth", "General health", GENHEALTH_ORDER, None),
    ("SleepTime", "Sleep (hours per night)", None, (3, 12)),
    ("BMI", "BMI", None, (15, 50)),
]
BMI_BIN_WIDTH = 2.5  # BMI is continuous: averages per 2.5-point band


# --------------------------------------------------------------------------- inputs

def load_interpretability_inputs(results_dir: str | Path | None = None) -> dict:
    """Saved models, the rows the logistic regression was trained on, and a SHAP sample.

    Models that are missing from the results folder are left out.
    """
    results_dir = Path(results_dir) if results_dir is not None else default_results_dir()
    X_train, X_test, y_train, _ = load_and_split()
    inputs = {"shap_sample": X_test.sample(min(SHAP_SAMPLE_SIZE, len(X_test)),
                                           random_state=SEED)}
    models = results_dir / "models"
    if (models / "logistic.joblib").exists():
        # The final model was refit on exactly the rows that have out-of-fold predictions
        fit_rows = pd.read_csv(results_dir / "predictions" / "logistic_oof.csv")
        y_fit = y_train.loc[fit_rows["row_id"]]
        if not np.array_equal(y_fit.to_numpy(), fit_rows["y_true"].to_numpy()):
            raise ValueError("Training rows do not match the saved predictions; "
                             "re-run src.train with the current data and config.")
        inputs.update(logistic=joblib.load(models / "logistic.joblib"),
                      X_fit=X_train.loc[fit_rows["row_id"]], y_fit=y_fit)
    if (models / "xgboost.joblib").exists():
        inputs["xgboost"] = joblib.load(models / "xgboost.joblib")
    return inputs


# --------------------------------------------------------- logistic regression odds ratios

def robust_covariance(model, X: np.ndarray, y) -> np.ndarray:
    """Sandwich covariance of [coefficients..., intercept] of a fitted LogisticRegression.

    scikit-learn solves: minimize 0.5*|w|^2 + C * sum_i s_i * logloss_i, with sample
    weights s_i from class_weight and an unpenalized intercept. For this estimator
    Cov = H^-1 B H^-1, where H is the Hessian of the objective and B the sum of the
    outer products of each row's gradient. With class weights, B != H, so the usual
    inverse-Hessian standard errors would be wrong.
    """
    y = np.asarray(y, dtype=float)
    design = np.column_stack([X, np.ones(len(X))])
    p = model.predict_proba(X)[:, 1]
    s = (compute_sample_weight(model.class_weight, y) if model.class_weight is not None
         else np.ones(len(y)))
    penalty = np.ones(design.shape[1])
    penalty[-1] = 0.0  # intercept is not penalized
    hessian = model.C * (design.T * (s * p * (1 - p))) @ design + np.diag(penalty)
    meat = model.C ** 2 * (design.T * (s * (p - y)) ** 2) @ design
    h_inv = np.linalg.inv(hessian)
    return h_inv @ meat @ h_inv


def _contrasts(preprocessor) -> list[tuple[str, str, dict]]:
    """(section, label, {transformed column: weight}) for each odds ratio shown.

    Scaled columns are converted back to natural units (weight = step / std), and
    one-hot categories are compared with a reference category (Female, White, no
    diabetes). Category differences are well defined even though no category was
    dropped during encoding.
    """
    scaler = preprocessor.named_transformers_["scale"]
    std = dict(zip(scaler.feature_names_in_, scaler.scale_))
    onehot = preprocessor.named_transformers_["onehot"]
    levels = dict(zip(FEATURE_CATEGORICAL, onehot.categories_))

    def per(column, step):
        return {column: step / std[column]}

    def versus(feature, level, reference):
        return {f"{feature}_{level}": 1.0, f"{feature}_{reference}": -1.0}

    rows = [
        ("Demographics", "10 years older (two age bands)", per("AgeCategory", 2)),
        ("Demographics", "Male vs. female", versus("Sex", "Male", "Female")),
    ]
    rows += [("Demographics", f"{GROUP_LABELS.get(r, r)} vs. White", versus("Race", r, "White"))
             for r in levels["Race"] if r != "White"]
    rows += [
        ("Medical history", "Ever had a stroke", {"Stroke": 1.0}),
        ("Medical history", "Kidney disease", {"KidneyDisease": 1.0}),
        ("Medical history", "Asthma", {"Asthma": 1.0}),
        ("Medical history", "Skin cancer", {"SkinCancer": 1.0}),
    ]
    rows += [("Medical history", f"{DIABETES_LABELS.get(d, d)} vs. none",
              versus("Diabetic", d, "No")) for d in levels["Diabetic"] if d != "No"]
    rows += [
        ("Health status", "General health one level worse (e.g. Good → Fair)",
         per("GenHealth", -1)),
        ("Health status", "Difficulty walking", {"DiffWalking": 1.0}),
        ("Health status", "10 more days of poor physical health", per("PhysicalHealth", 10)),
        ("Health status", "10 more days of poor mental health", per("MentalHealth", 10)),
        ("Health status", "BMI 5 points higher", per("BMI", 5)),
        ("Lifestyle", "Smoker", {"Smoking": 1.0}),
        ("Lifestyle", "Heavy drinking", {"AlcoholDrinking": 1.0}),
        ("Lifestyle", "Physically active", {"PhysicalActivity": 1.0}),
        ("Lifestyle", "One more hour of sleep", per("SleepTime", 1)),
    ]
    return rows


def odds_ratio_table(pipeline, X: pd.DataFrame, y) -> pd.DataFrame:
    """Odds ratios with confidence intervals from a fitted preprocess + LR pipeline."""
    preprocessor, model = pipeline.named_steps["preprocess"], pipeline.named_steps["model"]
    names = list(preprocessor.get_feature_names_out())
    cov = robust_covariance(model, preprocessor.transform(X), y)[:-1, :-1]
    coef = model.coef_[0]
    rows = []
    for section, label, contrast in _contrasts(preprocessor):
        c = np.zeros(len(names))
        for column, weight in contrast.items():
            c[names.index(column)] = weight
        log_or, se = c @ coef, np.sqrt(c @ cov @ c)
        rows.append({"section": section, "label": label, "log_odds_ratio": log_or, "se": se,
                     "odds_ratio": np.exp(log_or), "lower": np.exp(log_or - Z * se),
                     "upper": np.exp(log_or + Z * se)})
    return pd.DataFrame(rows)


def plot_odds_ratios(inputs: dict, table: pd.DataFrame | None = None):
    if table is None:
        table = odds_ratio_table(inputs["logistic"], inputs["X_fit"], inputs["y_fit"])
    color = model_color("logistic")

    # Rows top to bottom: a header per section, then its odds ratios from largest down
    rows, headers, y = [], [], 0.0
    for section in table["section"].unique():
        if headers:
            y += HEADER_GAP
        headers.append((y, section))
        y += 1
        for r in table[table["section"] == section].sort_values(
                "odds_ratio", ascending=False).itertuples():
            rows.append((y, r))
            y += 1

    fig, ax = new_figure(width=9.0, height=8.5)
    for y, r in rows:
        ax.axhline(y, color=GRID, lw=0.8, zorder=0)
        ax.plot([r.lower, r.upper], [y, y], color=color, lw=2, zorder=2)
        dot(ax, r.odds_ratio, y, color, filled=r.lower > 1 or r.upper < 1)
        below = r.odds_ratio < 1  # label on the side away from the line at 1
        ax.annotate(f"{r.odds_ratio:.2f}", (r.lower if below else r.upper, y),
                    xytext=(-6 if below else 6, 0), textcoords="offset points",
                    ha="right" if below else "left", va="center", fontsize=8.5,
                    color=INK_SECONDARY)

    ax.axvline(1, color=REFERENCE, lw=1, zorder=1)
    ax.annotate("No association", (1, 0), xycoords=("data", "axes fraction"), xytext=(4, 3),
                textcoords="offset points", ha="left", va="bottom", fontsize=8.5,
                color=INK_SECONDARY)
    ax.set_xscale("log")
    low = min(table["lower"].min(), 1) / 1.25  # room for the value labels
    high = max(table["upper"].max(), 1) * 1.25
    ax.set_xlim(low, high)
    ax.xaxis.set_major_locator(FixedLocator(
        [t for t in (0.25, 0.5, 0.75, 1, 1.5, 2, 3, 4, 6, 8) if low <= t <= high]))
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
    ax.xaxis.set_minor_locator(NullLocator())
    ax.set_xlabel("Odds ratio (log scale): above 1 = higher odds of heart disease")

    ax.set_yticks([h for h, _ in headers] + [y for y, _ in rows],
                  [t for _, t in headers] + [r.label for _, r in rows])
    for label in ax.get_yticklabels()[:len(headers)]:
        label.set_fontweight("semibold")
        label.set_color(INK)
    ax.set_ylim(rows[-1][0] + 0.7, -0.7)
    ax.tick_params(axis="y", length=0)
    ax.grid(axis="y", visible=False)

    fig.legend(handles=[dot_handle(color, True, "Interval excludes 1"),
                        dot_handle(color, False, "Consistent with no association")],
               loc="outside lower center", ncols=2)
    by_label = table.set_index("label")["odds_ratio"]
    set_titles(fig, f"Logistic regression: a past stroke multiplies the odds of heart disease "
                    f"by {by_label['Ever had a stroke']:.1f},\nbeing male by "
                    f"{by_label['Male vs. female']:.1f}",
               f"Odds ratios from the trained model ({len(inputs['y_fit']):,} training rows), "
               f"each holding all other features fixed, with 95% intervals\n(robust standard "
               f"errors). Associations in survey data, not causes.")
    return fig


# ------------------------------------------------------------------------ XGBoost SHAP

def shap_values(pipeline, X: pd.DataFrame) -> tuple[pd.DataFrame, float]:
    """Exact SHAP values from XGBoost, one column per original feature.

    One-hot columns are added back together (Race_Asian + Race_Black + ... -> Race),
    which is valid because SHAP values are additive.

    Returns:
        (SHAP values in log-odds: rows = people, columns = features; base value)
    """
    preprocessor, model = pipeline.named_steps["preprocess"], pipeline.named_steps["model"]
    names = preprocessor.get_feature_names_out()
    contributions = model.get_booster().predict(
        xgb.DMatrix(preprocessor.transform(X)), pred_contribs=True)
    per_column = pd.DataFrame(contributions[:, :-1], columns=names, index=X.index)
    feature_of = {n: next((c for c in FEATURE_CATEGORICAL if n.startswith(f"{c}_")), n)
                  for n in names}
    combined = per_column.T.groupby(feature_of, sort=False).sum().T
    return combined, float(contributions[0, -1])


def _color_values(X: pd.DataFrame, feature: str) -> np.ndarray | None:
    """Feature value scaled to 0..1 for coloring; None if the categories have no order."""
    if feature == "Race":
        return None
    if feature == "Sex":
        return (X["Sex"] == "Male").to_numpy(dtype=float)
    if feature == "Diabetic":
        return X["Diabetic"].map(DIABETES_LEVEL).to_numpy(dtype=float)
    values = X[feature].to_numpy(dtype=float)
    # Numeric features have long tails: clip to the 2nd-98th percentile for coloring
    low, high = (np.percentile(values, [2, 98]) if feature in FEATURE_NUMERIC
                 else (values.min(), values.max()))
    if high <= low:
        low, high = values.min(), values.max()
    if high <= low:
        return np.zeros_like(values)
    return np.clip((values - low) / (high - low), 0, 1)


def _swarm_offsets(values: np.ndarray, rng: np.random.Generator, n_bins: int = 120,
                   half_height: float = 0.38) -> np.ndarray:
    """Vertical offsets that stack people with similar values (a beeswarm).

    Values are put into n_bins bins; within a bin, points go 0, +1, -1, +2, -2, ...
    in random order, scaled so the tallest stack fills the row.
    """
    span = values.max() - values.min()
    bins = np.zeros(len(values), dtype=int) if span == 0 else np.round(
        (values - values.min()) / span * n_bins).astype(int)
    order = np.lexsort((rng.permutation(len(values)), bins))
    sorted_bins = bins[order]
    starts = np.r_[0, np.flatnonzero(np.diff(sorted_bins)) + 1]
    within = np.arange(len(values)) - np.repeat(starts, np.diff(np.r_[starts, len(values)]))
    offsets = np.empty(len(values))
    offsets[order] = np.where(within % 2 == 1, (within + 1) // 2, -(within // 2))
    return offsets / max(np.abs(offsets).max(), 1) * half_height


def plot_shap_summary(inputs: dict, shap: pd.DataFrame | None = None):
    X = inputs["shap_sample"]
    if shap is None:
        shap, _ = shap_values(inputs["xgboost"], X)
    importance = shap.abs().mean().sort_values(ascending=False)
    features = list(importance.index)
    color = model_color("xgboost")
    rng = np.random.default_rng(SEED)

    fig, (ax_bar, ax_swarm) = new_figure(1, 2, width=12.5, height=7.5, sharey=True,
                                         gridspec_kw={"width_ratios": [1, 2.4]})
    positions = np.arange(len(features))
    ax_bar.barh(positions, importance.to_numpy(), height=0.6, color=color)
    for i, value in enumerate(importance):
        ax_bar.annotate(f"{value:.2f}", (value, i), xytext=(4, 0), textcoords="offset points",
                        va="center", fontsize=8.5, color=INK_SECONDARY)
    ax_bar.set_xlim(0, importance.max() * 1.2)
    ax_bar.set_yticks(positions, [FEATURE_LABELS.get(f, f) for f in features])
    ax_bar.set_ylim(len(features) - 0.5, -0.5)
    ax_bar.tick_params(axis="y", length=0)
    ax_bar.grid(axis="y", visible=False)
    ax_bar.set_title("Average impact")
    ax_bar.set_xlabel("Mean |SHAP value| (log-odds)")

    for i, feature in enumerate(features):
        values = shap[feature].to_numpy()
        y = i + _swarm_offsets(values, rng)
        draw = rng.permutation(len(values))  # random drawing order: no color hides another
        colors = _color_values(X, feature)
        if colors is None:
            ax_swarm.scatter(values[draw], y[draw], s=3, color=CONTEXT, linewidths=0)
        else:
            ax_swarm.scatter(values[draw], y[draw], s=3, c=colors[draw], cmap=VALUE_CMAP,
                             vmin=0, vmax=1, linewidths=0)
    ax_swarm.axvline(0, color=REFERENCE, lw=1, zorder=1)
    ax_swarm.tick_params(axis="y", length=0)
    ax_swarm.grid(axis="y", visible=False)
    ax_swarm.set_title("Impact for each person (one dot each)")
    ax_swarm.set_xlabel("SHAP value (log-odds): right = pushes the score toward heart disease")
    bar = fig.colorbar(ScalarMappable(Normalize(0, 1), VALUE_CMAP), ax=ax_swarm, ticks=[0, 1],
                       fraction=0.025, pad=0.01, shrink=0.5, aspect=25)
    bar.set_ticklabels(["Low", "High"])
    bar.set_label("Feature value")
    bar.outline.set_visible(False)
    bar.ax.tick_params(length=0)

    set_titles(fig, "Age and general health drive XGBoost's predictions far more than any "
                    "other feature",
               f"Exact SHAP values from XGBoost for {len(X):,} random test-set people; one-hot "
               f"columns are combined per feature. Older age and worse general health\npush "
               f"the score up. Values are in the model's raw log-odds (it was trained with "
               f"class weights), so compare them with each other, not as risks.")
    return fig


def _dependence_panel(ax, x: np.ndarray, values: np.ndarray, color: str,
                      rng: np.random.Generator, labels=None, shown=None) -> None:
    """One dot per person (feature value vs. SHAP value) plus the average line."""
    inside = np.ones(len(x), dtype=bool) if shown is None else (x >= shown[0]) & (x <= shown[1])
    continuous = labels is None and len(np.unique(x)) > 40
    jitter = 0.0 if continuous else rng.uniform(-0.25, 0.25, len(x))  # spread equal values
    ax.scatter((x + jitter)[inside], values[inside], s=4, color=color, alpha=0.18,
               linewidths=0, zorder=2)

    key = (np.floor(x / BMI_BIN_WIDTH) if continuous else x)
    average = (pd.DataFrame({"key": key, "x": x, "shap": values})[inside]
               .groupby("key").agg(x=("x", "mean"), shap=("shap", "mean"), n=("shap", "size")))
    average = average[average["n"] >= MIN_AVERAGE_PEOPLE]
    ax.plot(average["x"], average["shap"], color=INK, lw=1.5, marker="o", ms=4.5, zorder=3)
    ax.axhline(0, color=REFERENCE, lw=1, zorder=1)

    if labels is not None:
        step = 2 if len(labels) > 8 else 1
        ax.set_xticks(range(0, len(labels), step), labels[::step])
    if shown is not None:
        ax.set_xlim(shown[0] - 0.5, shown[1] + 0.5)
        hidden = int((~inside).sum())
        if hidden:
            ax.annotate(f"{hidden} people outside {shown[0]}–{shown[1]} not shown", (1, 1),
                        xycoords="axes fraction", xytext=(0, -2), textcoords="offset points",
                        ha="right", va="top", fontsize=8.5, color=INK_SECONDARY)


def plot_shap_dependence(inputs: dict, shap: pd.DataFrame | None = None):
    X = inputs["shap_sample"]
    if shap is None:
        shap, _ = shap_values(inputs["xgboost"], X)
    color = model_color("xgboost")
    rng = np.random.default_rng(SEED)

    fig, axes = new_figure(2, 2, width=11.0, height=7.5)
    for ax, (feature, title, labels, shown) in zip(axes.flat, DEPENDENCE):
        _dependence_panel(ax, X[feature].to_numpy(dtype=float), shap[feature].to_numpy(),
                          color, rng, labels, shown)
        ax.set_title(title)
    for ax in axes[:, 0]:
        ax.set_ylabel("SHAP value (log-odds)")

    fig.legend(handles=[
        Line2D([], [], ls="", marker="o", ms=5, mfc=color, mec=color, alpha=0.5,
               label="One person"),
        Line2D([], [], color=INK, lw=1.5, marker="o", ms=4.5,
               label=f"Average (values with {MIN_AVERAGE_PEOPLE}+ people)"),
    ], loc="outside lower center", ncols=2)
    set_titles(fig, "XGBoost learned curved effects: sleep pushes the score least at 7 hours "
                    "and more on either side",
               f"SHAP value of each feature for {len(X):,} test-set people (above 0 = pushes the "
               f"score toward heart disease). Each panel has its own vertical scale;\nage and "
               f"general health matter far more than sleep or BMI. A logistic regression can "
               f"only fit one straight slope per feature.")
    return fig


# ---------------------------------------------------------------------------- runner

def make_interpretability_figures(results_dir: str | Path | None = None,
                                  out_dir: str | Path | None = None) -> list[Path]:
    """Create and save every interpretability figure (skips models that were not trained)."""
    inputs = load_interpretability_inputs(results_dir)
    paths = []
    if "logistic" in inputs:
        paths.append(save_figure(plot_odds_ratios(inputs), "interpretability_odds_ratios",
                                 out_dir))
    if "xgboost" in inputs:
        shap, _ = shap_values(inputs["xgboost"], inputs["shap_sample"])
        paths.append(save_figure(plot_shap_summary(inputs, shap),
                                 "interpretability_shap_summary", out_dir))
        paths.append(save_figure(plot_shap_dependence(inputs, shap),
                                 "interpretability_shap_dependence", out_dir))
    return paths


if __name__ == "__main__":
    for path in make_interpretability_figures():
        print(f"Saved {path}")
