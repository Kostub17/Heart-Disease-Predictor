"""Shared look for every chart: colors, fonts, line widths, titles, and saving.

Keeping these in one place makes all figures consistent, and means a color is
changed in one line instead of in every plot.

Color rules:
  - Each model always has the same color, in every figure (color follows the model,
    not its rank). The four colors were checked with a color-vision-deficiency
    validator: every pair stays distinguishable for common types of color blindness.
  - Three of the four colors (orange, aqua, yellow) are light against white, so lines
    are also labeled directly with the model name. Color is never the only clue.
  - Text is always dark or gray ink, never the series color.
  - "Before -> after" comparisons (e.g. raw -> calibrated) use two shades of one
    hue: light for before, dark for after.
  - Reference lines (no-skill baseline, perfect calibration, overall value) are gray.
"""

from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.lines import Line2D
from matplotlib.transforms import ScaledTranslation

from src.config import PROJECT_ROOT, load_config

_VIZ = load_config()["visualization"]
FIGURES_DIR = PROJECT_ROOT / _VIZ["figures_dir"]
DPI = _VIZ["dpi"]

# --- Ink and chrome (text, axes, gridlines) ---
SURFACE = "#ffffff"
INK = "#191919"            # titles, labels, values
INK_SECONDARY = "#666666"  # subtitles, axis labels, tick labels, legend
GRID = "#e7e7e7"           # gridlines
AXIS = "#c2c2c2"           # axis lines and ticks
REFERENCE = "#9c9c9c"      # baseline / "perfect" / overall reference LINES only;
                           # label them in INK_SECONDARY (this gray is too faint for text)
CONTEXT = "#9c9c9c"        # a de-emphasized data series shown behind the one that matters

# --- One fixed color per model (validated categorical palette, slots 1-4 in order) ---
MODEL_COLORS = {
    "xgboost": "#257de0",        # blue
    "logistic": "#f47230",       # orange
    "random_forest": "#00b894",  # aqua
    "knn": "#f2a600",            # yellow
}
MODEL_LABELS = {
    "xgboost": "XGBoost",
    "logistic": "Logistic regression",
    "random_forest": "Random forest",
    "knn": "KNN",
}

# --- Blue ramp: magnitudes (light = low, dark = high) and before/after pairs ---
BLUE_RAMP = ["#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"]
BEFORE = "#84b9f3"  # light blue (lightest step still visible on white)
AFTER = "#1b64be"   # dark blue
SEQUENTIAL_CMAP = LinearSegmentedColormap.from_list("blue_ramp", BLUE_RAMP)

STYLE = {
    "figure.facecolor": SURFACE,
    "axes.facecolor": SURFACE,
    "savefig.facecolor": SURFACE,
    # System sans-serif fonts, first one available is used
    "font.family": "sans-serif",
    "font.sans-serif": ["Segoe UI", "Helvetica Neue", "Arial", "DejaVu Sans"],
    "font.size": 10,
    "text.color": INK,
    "axes.titlesize": 11,
    "axes.titlelocation": "left",
    "axes.titlecolor": INK,
    "axes.titlepad": 8,
    "axes.labelsize": 10,
    "axes.labelcolor": INK_SECONDARY,
    # Recessive chrome: thin solid gridlines behind the data, no top/right box
    "axes.edgecolor": AXIS,
    "axes.linewidth": 0.75,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "axes.axisbelow": True,
    "grid.color": GRID,
    "grid.linewidth": 0.75,
    "grid.linestyle": "-",
    "xtick.color": AXIS,
    "ytick.color": AXIS,
    "xtick.labelcolor": INK_SECONDARY,
    "ytick.labelcolor": INK_SECONDARY,
    "xtick.labelsize": 9,
    "ytick.labelsize": 9,
    "xtick.major.size": 3,
    "ytick.major.size": 3,
    "xtick.major.width": 0.75,
    "ytick.major.width": 0.75,
    # Thin lines with round ends; markers get a white ring so overlaps stay readable
    "lines.linewidth": 1.5,
    "lines.solid_capstyle": "round",
    "lines.solid_joinstyle": "round",
    "lines.markersize": 6,
    "lines.markeredgewidth": 1.5,
    "lines.markeredgecolor": SURFACE,
    "legend.frameon": False,
    "legend.fontsize": 9,
    "legend.labelcolor": INK_SECONDARY,
}


def apply_style() -> None:
    """Apply the shared look to all figures created afterwards."""
    plt.rcParams.update(STYLE)


def model_color(name: str) -> str:
    return MODEL_COLORS[name]


def model_label(name: str) -> str:
    return MODEL_LABELS.get(name, name)


def dot(ax, x, y, color: str, filled: bool) -> None:
    """Estimate marker for interval charts: filled = the interval excludes the reference
    line (a real difference), hollow = consistent with it."""
    ax.plot(x, y, "o", ms=7, zorder=3, mfc=color if filled else SURFACE,
            mec=SURFACE if filled else color, mew=1.0 if filled else 1.5)


def dot_handle(color: str, filled: bool, label: str) -> Line2D:
    """Legend entry that matches dot()."""
    return Line2D([], [], ls="", marker="o", ms=7, mfc=color if filled else SURFACE,
                  mec=SURFACE if filled else color, mew=1.0 if filled else 1.5, label=label)


def new_figure(nrows: int = 1, ncols: int = 1, width: float = 7.0, height: float = 4.5, **kwargs):
    """Create a figure in the shared style. Returns (fig, axes) like plt.subplots."""
    apply_style()
    return plt.subplots(nrows, ncols, figsize=(width, height), layout="constrained", **kwargs)


def set_titles(fig, title: str, subtitle: str | None = None) -> None:
    """Left-aligned title (dark, semibold) with an optional subtitle (gray) above the plot.

    The subtitle says what the reader is looking at (data, units, sample size).
    """
    def above_top(points: float):
        # Figure's top edge, shifted up by a fixed number of points
        return fig.transFigure + ScaledTranslation(0, points / 72, fig.dpi_scale_trans)

    offset = 4.0
    if subtitle:
        fig.text(0, 1, subtitle, transform=above_top(offset), ha="left", va="bottom",
                 fontsize=9.5, color=INK_SECONDARY, linespacing=1.4)
        offset += 9.5 * 1.4 * (subtitle.count("\n") + 1) + 3
    fig.text(0, 1, title, transform=above_top(offset), ha="left", va="bottom",
             fontsize=13, fontweight="semibold", color=INK)


def save_figure(fig, name: str, out_dir: str | Path | None = None) -> Path:
    """Save as <out_dir>/<name>.png (default: the figures folder in config.yaml) and close."""
    out_dir = Path(out_dir) if out_dir is not None else FIGURES_DIR
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"{name}.png"
    fig.savefig(path, dpi=DPI, bbox_inches="tight", pad_inches=0.2)
    plt.close(fig)
    return path
