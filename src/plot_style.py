"""
plot_style.py - one consistent look for every figure in the project.

Colours come from a colour-blind-safe palette:
  * blue   = repaid / good loan
  * orange = default / bad loan
Charts with many models colour a few key models and draw the rest in grey,
so no chart ever needs more than ~6 colours.
"""
import os
import warnings

import matplotlib.pyplot as plt
import seaborn as sns

from prep import FIG_DIR

GOOD = "#2a78d6"      # repaid
BAD = "#eb6834"       # defaulted
GREY = "#b5b3ac"
INK = "#0b0b0b"
MUTED = "#898781"

# fixed categorical order (never cycled)
PALETTE = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100",
           "#e87ba4", "#008300", "#6250d6", "#e34948"]

# models that get their own colour in multi-model line charts
KEY_MODELS = {
    "Logistic Regression": PALETTE[0],
    "Decision Tree": PALETTE[1],
    "Random Forest": PALETTE[2],
    "XGBoost": PALETTE[6],
    "LightGBM": PALETTE[5],
    "CatBoost": PALETTE[7],
}


def model_color(name):
    return KEY_MODELS.get(name, GREY)


def setup():
    # hide harmless library warnings so the notebooks stay readable
    warnings.filterwarnings("ignore", category=FutureWarning)
    warnings.filterwarnings("ignore", category=DeprecationWarning)
    warnings.filterwarnings("ignore", message="Could not find the number of physical cores")
    os.environ.setdefault("LOKY_MAX_CPU_COUNT", str(os.cpu_count()))
    sns.set_theme(style="whitegrid", context="notebook")
    plt.rcParams.update({
        "figure.dpi": 110,
        "axes.edgecolor": "#c3c2b7",
        "axes.labelcolor": INK,
        "axes.titleweight": "bold",
        "axes.titlesize": 12,
        "grid.color": "#e1e0d9",
        "grid.linewidth": 0.6,
        "lines.linewidth": 2,
        "legend.frameon": False,
        "axes.prop_cycle": plt.cycler(color=PALETTE),
    })


def save(name, fig=None):
    """Save the current figure to figures/<name>.png (used by the report)."""
    (fig or plt.gcf()).savefig(FIG_DIR / f"{name}.png", dpi=150,
                               bbox_inches="tight")
