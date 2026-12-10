"""Stand-alone figure of the 24 x 81 hourly feature matrix for one day (2024-09-10, out-of-sample).

Same day, scaler and colours as panel 2 of docs/pipeline/figure.html.
    .venv/bin/python docs/figures/make_feature_matrix.py
Writes docs/figures/fig_feature_matrix.{png,pdf,svg}.
"""
import sys
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import Rectangle

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from src.data.loader import load_all, daily_inputs  # noqa: E402
from src.data import features as Fe  # noqa: E402

d = load_all()
idx = next(i for i in range(7, d.n_days) if (d.month[i], d.day[i]) == (9, 10))
inp = daily_inputs(d, idx)
args = Fe.clean(inp.month, inp.day, inp.weekday, inp.net_load_forecast, inp.past_net_load_forecasts,
                inp.past_realized_net_load, inp.past_realized_da_prices)
X = Fe.hourly_features(*args)
zm = np.load(ROOT / "submission/models/lossless.npz")
Xs = np.clip((X - zm["x_mean"]) / zm["x_scale"], -3, 3)
assert Xs.shape == (24, 81), Xs.shape

GROUPS = [  # name, columns, colour, description lines
    ("Calendar", 36, "#8f84d8", ["month, day-of-year sin/cos;", "weekday, weekend, hour one-hot"]),
    ("Load", 13, "#6ea6e6", [r"$f$, $f-\bar f$, ramp, rank;", "daily peak, valley, spread"]),
    ("Price", 20, "#d9b84a", [r"$\Lambda$ lags, hourly mean / std;", r"level $\ell$, trend, share $\lambda < 0$"]),
    ("Load history", 8, "#5dbb85", ["realised load, forecast errors"]),
    ("Implied", 4, "#ee9a66", [r"$\hat{\lambda} = a + b\cdot f$ on the past week"]),
]
assert sum(g[1] for g in GROUPS) == 81
CMAP = LinearSegmentedColormap.from_list("div", ["#257de0", "#f3f3f3", "#f47230"])
INK, MUTE = "#1a1a1a", "#6b6b6b"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 11, "axes.edgecolor": "#999999"})

fig = plt.figure(figsize=(13.0, 5.6))
ax = fig.add_axes([0.055, 0.08, 0.43, 0.72])
im = ax.imshow(Xs, cmap=CMAP, vmin=-3, vmax=3, aspect="auto", interpolation="nearest",
               extent=(0, 81, 24, 0))
ax.set_yticks([0.5, 5.5, 11.5, 17.5, 23.5]); ax.set_yticklabels(["1", "6", "12", "18", "24"])
ax.set_ylabel("hour of day", color=MUTE)
ax.set_xticks([]); ax.tick_params(axis="y", colors=MUTE, length=3)
for s in ax.spines.values():
    s.set_linewidth(0.8)

# group bars above the matrix, with labels
c0 = 0
for name, n, col, _ in GROUPS:
    ax.add_patch(Rectangle((c0 + 0.15, -1.35), n - 0.3, 0.75, color=col, clip_on=False))
    if n >= 8:
        ax.text(c0 + n / 2, -1.75, f"{name} {n}" if n > 8 else f"{n}", ha="center", va="bottom", fontsize=9.5, color=INK)
    else:
        ax.text(c0 + n / 2, -1.75, f"{n}", ha="center", va="bottom", fontsize=9.5, color=INK)
    if c0:
        ax.axvline(c0, color="white", lw=0.8)
    c0 += n
ax.set_xlim(0, 81); ax.set_ylim(24, 0)
ax.set_title(r"$X \in \mathbb{R}^{24\times 81}$, one row per hour  (2024-09-10, standardised)",
             fontsize=12, color=INK, pad=46)

# colour bar
cax = fig.add_axes([0.497, 0.08, 0.012, 0.72])
cb = fig.colorbar(im, cax=cax, ticks=[-3, -1.5, 0, 1.5, 3])
cb.set_label(r"$\tilde X = (X-\bar x)/\sigma$  (clipped at ±3)", color=MUTE, fontsize=10)
cb.ax.tick_params(labelsize=9, colors=MUTE); cb.outline.set_edgecolor("#999999")

# legend
y = 0.74
for name, n, col, desc in GROUPS:
    fig.patches.append(Rectangle((0.585, y - 0.016), 0.0125, 0.029, transform=fig.transFigure, color=col))
    fig.text(0.605, y, f"{name} {n}", fontsize=12.5, weight="bold", color=INK, va="center")
    for k, line in enumerate(desc):
        fig.text(0.765, y - k * 0.048, line, fontsize=11.5, color=MUTE, va="center")
    y -= 0.048 * len(desc) + 0.04

out = ROOT / "docs/figures/fig_feature_matrix"
for ext in ("png", "pdf", "svg"):
    fig.savefig(f"{out}.{ext}", dpi=300, facecolor="white")
print("wrote", out)
