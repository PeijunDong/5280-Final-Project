"""Shared names, colors and fonts for all analysis figures.

Categorical colors use the documented default palette in its fixed slot order
(blue, orange, aqua, yellow, magenta, green); methods are listed in that order so
adjacent bars always use adjacent slots. Scatter plots use only slots 1-3.
References (not methods) are neutral gray / black.
"""
import matplotlib as mpl

METHODS = [  # key, display name, color (slot order)
    ("baseline", "Baseline (yesterday's price)", "#257de0"),
    ("m1", "M1: 7-day mean + Ridge", "#f47230"),
    ("m2", "M2: blend (submitted)", "#00b894"),
    ("spo", "SPO+ (single model)", "#f2a600"),
    ("ridge", "Ridge (MSE)", "#ee7fac"),
    ("mean7", "7-day mean", "#008a17"),
]
NAME = {k: n for k, n, _ in METHODS}
COLOR = {k: c for k, _, c in METHODS}
REF_PERFECT = ("perfect_daily", "Perfect daily forecast (reference)", "#9a9a9a")
REF_ORACLE = ("window_oracle", "Window oracle (upper bound)", "#191919")
NAME[REF_PERFECT[0]], COLOR[REF_PERFECT[0]] = REF_PERFECT[1], REF_PERFECT[2]
NAME[REF_ORACLE[0]], COLOR[REF_ORACLE[0]] = REF_ORACLE[1], REF_ORACLE[2]
TEXT, TEXT2, GRID = "#191919", "#666666", "#e6e6e6"
BATTERY = {"lossless": "Lossless (η = 1.0)", "lossy": "Lossy (η = 0.95)"}


def apply():
    mpl.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 9, "axes.titlesize": 10, "axes.labelsize": 9,
        "legend.fontsize": 8, "xtick.labelsize": 8, "ytick.labelsize": 8,
        "text.color": TEXT, "axes.labelcolor": TEXT, "xtick.color": TEXT2, "ytick.color": TEXT2,
        "axes.edgecolor": "#bdbdbd", "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
        "axes.axisbelow": True, "axes.spines.top": False, "axes.spines.right": False,
        "lines.linewidth": 2.0, "legend.frameon": False, "figure.dpi": 100,
        "savefig.bbox": "tight", "pdf.fonttype": 42,
    })


def save(fig, path_stem):
    fig.savefig(f"{path_stem}.png", dpi=300)
    fig.savefig(f"{path_stem}.pdf")
