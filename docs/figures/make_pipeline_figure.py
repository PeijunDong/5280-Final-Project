"""Journal-style pipeline figure of the submitted scheduler (inputs, workflow, outputs).

Double-column width (183 mm), Arial, 5.5-7 pt text, panel letters a-c. Every number and shape on the
figure was checked against the code (src/data/features.py, src/models/linear_dfl.py,
src/optimization/solvers.py, src/battery/model.py, scripts/export_submission.py) and
results/method2/run1_full/selection_blend.json.

    .venv/bin/python docs/figures/make_pipeline_figure.py
    -> docs/figures/fig_pipeline.pdf (vector) and fig_pipeline.png (600 dpi)
"""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyBboxPatch, Rectangle  # noqa: E402

OUT = Path(__file__).resolve().parent
W, H = 183.0, 209.0                                   # mm

plt.rcParams.update({"font.family": "Arial", "mathtext.fontset": "stixsans", "pdf.fonttype": 42,
                     "svg.fonttype": "none"})
INK, MUTE = "#191919", "#555555"
C = {  # fill, edge
    "data": ("#f2f2f2", "#8a8a8a"),
    "inf": ("#e8f1fc", "#257de0"),
    "train": ("#fdeee6", "#f47230"),
    "out": ("#e0f6f1", "#00a888"),
    "eval": ("#ffffff", "#191919"),
    "sub": ("#ffffff", "#c9c9c9"),
}
BODY, TITLE, DY = 5.6, 6.4, 2.42                      # pt, pt, mm line step

fig = plt.figure(figsize=(W / 25.4, H / 25.4))
ax = fig.add_axes([0, 0, 1, 1])
ax.set_xlim(0, W)
ax.set_ylim(0, H)
ax.axis("off")


def box(x, y, w, h, kind, lw=0.7, ls="-", r=1.2, z=1):
    fc, ec = C[kind]
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0,rounding_size={r}", fc=fc, ec=ec, lw=lw,
                                ls=ls, zorder=z))


def text(x, y, s, size=BODY, weight="normal", color=INK, ha="left", va="baseline", z=5, **kw):
    return ax.text(x, y, s, fontsize=size, fontweight=weight, color=color, ha=ha, va=va, zorder=z, **kw)


def block(x, y, w, h, kind, title, lines, sub=None, ls="-"):
    """Box with a bold title and body lines; returns the y of the next free line."""
    box(x, y, w, h, kind, ls=ls)
    text(x + 1.6, y + h - 3.6, title, size=TITLE, weight="bold")
    yy = y + h - 3.6
    if sub:
        yy -= 2.5
        text(x + 1.6, yy, sub, size=BODY - 0.4, color=MUTE)
    yy -= 1.0
    for s in lines:
        yy -= DY
        if s:
            text(x + 1.6, yy, s, color=MUTE if s.startswith("·") is False and s.startswith("(") else INK)
    return yy


def arrow(pts, color=INK, ls="-", lw=0.7, halo=False):
    xs, ys = zip(*pts)
    if halo:
        ax.plot(xs, ys, color="white", lw=3.2, solid_capstyle="butt", zorder=3)
    ax.plot(xs[:-1] + (xs[-1],), ys[:-1] + (ys[-1],), color=color, lw=lw, ls=ls, zorder=4,
            solid_joinstyle="miter")
    ax.annotate("", xy=pts[-1], xytext=pts[-2], zorder=4,
                arrowprops=dict(arrowstyle="-|>,head_length=0.45,head_width=0.22", color=color, lw=lw,
                                shrinkA=0, shrinkB=0))


def panel(x, y, letter, title):
    text(x, y, letter, size=8, weight="bold", va="baseline")
    text(x + 4.2, y, title, size=7, weight="bold")


# =========================================================================================== panel a
panel(1, 204.5, "a", "Data and evaluation protocol")
ya, ha = 167, 33
block(2, ya, 58, ha, "data", "Supplied data (hourly CSV files)", [
    "initial_history.csv:  7 d × 24 h, 25–31 Dec 2023",
    "training_data.csv:  366 d × 24 h, 1 Jan–31 Dec 2024",
    "Columns per row (one hour):",
    "  month, day_of_month, day_of_week (1 = Sun), hour",
    r"  da_net_load_forecast_mw  →  $f$  (MW)",
    r"  realized_net_load_mw  →  $L$  (MW)",
    r"  da_price_usd_per_mwh  →  $\lambda$  (\$/MWh)",
    "Calendar fields are constant within a day.",
    "No external data are used.",
])
arrow([(60.4, ya + ha / 2), (63.6, ya + ha / 2)])
block(64, ya, 52, ha, "data", "Daily records (src/data/loader.py)", [
    "373 days × 24 h  →  arrays of shape (n, 24)",
    r"Day $i \geq 8$ is schedulable; its inputs use",
    r"days $i-1, \ldots, i-7$ only (column 1 = yesterday)",
    r"Target: true prices $\lambda_i \in \mathbb{R}^{24}$, never an",
    r"input on day $i$ (history from day $i+1$ on)",
    r"Reference: perfect-foresight plan $p^\ast(\lambda_i)$",
    "from the same optimizer (for loss and regret)",
    "Day 8 = 1 Jan 2024 uses 25–31 Dec 2023.",
])
arrow([(116.4, ya + ha / 2), (119.6, ya + ha / 2)])
box(120, ya, 61, ha, "data")
text(121.6, ya + ha - 3.6, "Expanding-window folds (chronological)", size=TITLE, weight="bold")
rows = [("Fold 1  (selection)", 6, 2, 0), ("Fold 2  (selection)", 8, 2, 0), ("Test  (reported once)", 10, 0, 2),
        ("Final refit  (submission)", 12, 0, 0)]
gx, cw, cg = 147.5, 2.55, 0.25
for k, (lab, tr, va, te) in enumerate(rows):
    y = ya + ha - 9.6 - k * 4.4
    text(121.6, y + 0.5, lab, size=BODY - 0.2)
    for m in range(12):
        col = "#bdbdbd" if m < tr else "#257de0" if m < tr + va else "#191919" if m < tr + va + te else None
        ax.add_patch(Rectangle((gx + m * (cw + cg), y - 0.4), cw, 2.6, fc=col or "white",
                               ec="none" if col else "#cfcfcf", lw=0.4, zorder=3))
for m, ch in enumerate("JFMAMJJASOND"):
    text(gx + m * (cw + cg) + cw / 2, ya + 6.6, ch, size=BODY - 0.6, color=MUTE, ha="center")
for k, (lab, col) in enumerate((("train", "#bdbdbd"), ("validation", "#257de0"), ("test", "#191919"))):
    lx = 121.6 + k * 17
    ax.add_patch(Rectangle((lx, ya + 1.6), 2.2, 2.2, fc=col, ec="none", zorder=3))
    text(lx + 3.0, ya + 2.0, lab, size=BODY - 0.4, color=MUTE)

# =========================================================================================== panel b
panel(1, 159.5, "b", "Daily inference: the submitted scheduler, called once per trading day by the evaluator")
yb, hb = 80, 71
yt = yb + hb
block(2, yb, 34, hb, "inf", "Inputs (PDF §3)", [
    r"month $\in \{1, \ldots, 12\}$",
    r"day $\in \{1, \ldots, 31\}$",
    r"weekday $\in \{1, \ldots, 7\}$, 1 = Sun",
    r"initial_energy $s_0 \in [0, 5]$ MWh",
    r"days_remaining $D - i$ *",
    r"net_load_forecast $f \in \mathbb{R}^{24}$, MW",
    "past_net_load_forecasts",
    r"    $F \in \mathbb{R}^{24 \times 7}$, MW",
    "past_realized_net_load",
    r"    $L \in \mathbb{R}^{24 \times 7}$, MW",
    "past_realized_da_prices",
    r"    $\Lambda \in \mathbb{R}^{24 \times 7}$, \$/MWh",
    "(columns: yesterday … 7 days ago)",
    "",
    "clean(): cast to int, (24,), (24, 7)",
    "* used only by cross-day terminal",
    "   values; inactive (mode none)",
])
arrow([(36.4, yb + hb / 2), (39.6, yb + hb / 2)])

# features: one box holding five group boxes
box(40, yb, 42, hb, "inf")
text(41.6, yt - 3.6, "Features (src/data/features.py)", size=TITLE, weight="bold")
groups = [
    ("Calendar", 36, [r"sin/cos of month, day of year (4)", "weekday one-hot (7), weekend (1)",
                      "hour one-hot (24)"]),
    ("Load", 13, [r"per hour: $f$, $f-\bar f$, $f-F_{\cdot 1}$, ramp, next-", r"hour change, rank (6); daily mean,",
                  "max, min, std, range, argmax, argmin (7)"]),
    ("Price", 20, [r"lags $\Lambda$ (7); hourly mean, std, mean $-\ \ell$,", "yesterday − mean, share < 0 (5);",
                   r"level $\ell$, trend, std, extremes, … (8)"]),
    ("Load history", 8, [r"$L_{\cdot 1}$, $f - L_{\cdot 1}$, forecast error $L - F$", "(last, mean, std) (5 + 3)"]),
    ("Implied price", 4, [r"$\hat\lambda = a + b f$ from a price–load fit", r"on the past week (2); $a$, $b$ (2)"]),
]
gy = yt - 6.0
for name, n, ls_ in groups:
    h = 2.6 + DY * len(ls_) + 0.6
    gy -= h
    box(41.4, gy, 39.2, h, "sub", lw=0.5, r=0.8, z=2)
    text(42.6, gy + h - 2.4, name, size=BODY, weight="bold")
    text(79.6, gy + h - 2.4, f"{n}", size=BODY, weight="bold", ha="right")
    for j, s in enumerate(ls_):
        text(42.6, gy + h - 2.4 - DY * (j + 1), s, size=BODY - 0.4)
    gy -= 0.9
text(41.6, yb + 4.6, r"$X \in \mathbb{R}^{24 \times 81}$ (one row per hour)", size=BODY, weight="bold")
text(41.6, yb + 1.9, r"$\tilde X = (X - \bar x)\,/\,\sigma_x$  (training-set scaler)", size=BODY)
arrow([(82.4, yb + hb / 2), (85.6, yb + hb / 2)])

block(86, yb, 31, hb, "inf", "Price model", [
    "one linear model, shared",
    "by all 24 hours",
    "",
    r"$\ell = \mathrm{mean}(\Lambda)$  (past-week level)",
    r"$\hat c = \ell\,\mathbf{1} + \tilde X w + b \in \mathbb{R}^{24}$",
    "",
    r"$w = a_1 w_{\mathrm{m7}} + a_2 w_{\mathrm{R}} + a_3 w_{\mathrm{SPO+}}$",
    "(same for b; members in c)",
    "",
    r"lossless  $a = (0.6,\ 0.1,\ 0.3)$",
    r"lossy      $a = (0.5,\ 0.4,\ 0.1)$",
    "",
    "Fallback: if the model file",
    r"is missing or $\hat c$ is not finite,",
    r"$\hat c = \Lambda_{\cdot 1}$ (yesterday's prices)",
    "",
    "Output:",
    r"$\hat c \in \mathbb{R}^{24}$, \$/MWh",
])
arrow([(117.4, yb + hb / 2), (120.6, yb + hb / 2)])

block(121, yb, 35, hb, "inf", "Scheduler (src/optimization)", [
    r"maximise $-\hat c^{\top} p$ over $p$; for $t = 1..24$:",
    r"$-2.5 \leq p_t \leq 2.5$ MWh",
    r"$0 \leq s_{t+1} \leq 5$ MWh,  $s_1 = s_0$",
    "",
    "Lossless: LP (SciPy linprog, HiGHS)",
    r"$s_{t+1} = s_t + p_t$",
    "",
    "Lossy: MILP (SciPy milp, HiGHS)",
    r"$p_t = c_t - d_t$,  $c_t, d_t \geq 0$",
    r"$s_{t+1} = s_t + 0.95\,c_t - d_t / 0.95$",
    r"binary $z_t$ only where $\hat c_t < 0$:",
    r"$c_t \leq 2.5 z_t$,  $d_t \leq 2.5 (1 - z_t)$",
    r"(for $\hat c_t \geq 0$ the LP never needs",
    "simultaneous charge and discharge)",
    "",
    "Terminal value 0: plan today only",
    "Fallback: LP relaxation, then p = 0",
    "",
    r"Output: plan $p \in \mathbb{R}^{24}$, MWh",
])
arrow([(156.4, yb + hb / 2 + 12), (159.6, yb + hb / 2 + 12)])

# column 5: repair, output, evaluator
block(160, yb + 47, 21, 24, "inf", "Repair", [
    r"clip each $p_t$",
    "in time order",
    "under the exact",
    "dynamics",
    "(margin 1e−9)",
    "→ always feasible",
])
arrow([(170.5, yb + 46.6), (170.5, yb + 43.4)])
block(160, yb + 28, 21, 15, "out", "Output", [
    "battery_schedule",
    r"$p \in \mathbb{R}^{24 \times 1}$, MWh",
    "+ = charge",
])
arrow([(170.5, yb + 27.6), (170.5, yb + 24.4)])
block(160, yb, 21, 24, "eval", "Evaluator", [
    "course-provided (§5)",
    r"checks $|p_t| \leq 2.5$,",
    r"$0 \leq s_t \leq 5$",
    r"$r_i = -\lambda_i^{\top} p_i$",
    "with true prices",
    r"$s_{i+1,1} = s_{i,25}$",
], ls=(0, (3, 1.5)))
# loop back to inputs along the top
ly = yt + 3.0
arrow([(181, yb + 12), (182.4, yb + 12), (182.4, ly), (19.5, ly), (19.5, yt + 0.4)], color=MUTE)
text(100, ly + 0.9, r"next trading day: $s_0 \leftarrow s_{i,25}$, days_remaining − 1, 7-day history shifted by one day",
     size=BODY - 0.2, color=MUTE, ha="center", bbox=dict(fc="white", ec="none", pad=0.6))

# =========================================================================================== panel c
panel(1, 69.5, "c", "Offline training and selection (training_code/; run once, nothing is fitted at inference)")
yc, hc = 2, 63
block(2, yc, 35, hc, "train", "Training tensors", [
    "built per fold from training",
    "days only",
    "",
    r"$\tilde X_i \in \mathbb{R}^{24 \times 81}$; scaler $\bar x, \sigma_x$",
    "fitted on training days",
    "",
    r"level $\ell_i$, target $y_i = \lambda_i - \ell_i$",
    r"true prices $\lambda_i \in \mathbb{R}^{24}$",
    "",
    r"oracle plans $p^\ast(\lambda_i;\, s_0)$ for",
    r"$s_0 \in \{0,\ 2.5,\ 5\}$ MWh",
    "",
    "hold-out: last 15 % of the",
    "training days (by date)",
])
arrow([(37.4, yc + hc / 2), (40.6, yc + hc / 2)])

box(41, yc, 81, hc, "train")
text(42.6, yc + hc - 3.6, "Three members, same features (src/models/linear_dfl.py)", size=TITLE, weight="bold")


def member(y, h, name, lines):
    box(42.4, y, 78.2, h, "sub", lw=0.5, r=0.8, z=2)
    text(43.6, y + h - 2.6, name, size=BODY + 0.2, weight="bold")
    for j, s in enumerate(lines):
        text(43.6, y + h - 2.6 - DY * (j + 1), s, size=BODY)


member(yc + 45.6, 11.2, "(i)  7-day mean", [
    r"$\hat c_t = \mathrm{mean}_k\, \Lambda_{t,k}$: an exact linear map of the lag and level features,",
    r"so it is written as $(w_{\mathrm{m7}}, b_{\mathrm{m7}})$ with no fitting"])
member(yc + 33.4, 11.2, "(ii)  Ridge (MSE)", [
    r"minimise over $w, b$:  $\Sigma_i\, \| \tilde X_i w + b - y_i \|^2 + \alpha \|w\|^2$,  $\alpha = 1000$ (closed form)",
    "trained for price accuracy"])
member(yc + 1.4, 30.8, "(iii)  SPO+ (decision-focused, Elmachtoub & Grigas 2022)", [
    r"initialise $\theta_0 = (w_{\mathrm{R}}, b_{\mathrm{R}})$;  $\hat c_i = \ell_i \mathbf{1} + \tilde X_i w + b$",
    r"cost form: minimise $c^{\top} p$ over the battery's feasible set (same LP / MILP as b):",
    r"$\ell_{\mathrm{SPO+}} = -(2\hat c - \lambda)^{\top} \tilde p + 2 \hat c^{\top} p^\ast - \lambda^{\top} p^\ast$,"
    r"  $\tilde p = \mathrm{argmin}_p\, (2 \hat c - \lambda)^{\top} p$",
    r"subgradient $2 (p^\ast - \tilde p)$; one day at a time, averaged over days and $s_0$",
    r"objective $J(\theta) = \bar\ell_{\mathrm{SPO+}}(\theta)\, /\, \bar\ell_{\mathrm{SPO+}}(\theta_0) + (\kappa/2)\, \| \theta - \theta_0 \|^2$",
    "Adam, learning rate 0.02, 16 days per batch, ≤ 40 epochs, patience 8",
    r"epochs and $\kappa \in \{0,\ 0.01,\ 0.1,\ 1\}$ chosen by realized regret on the hold-out",
    r"→ $\kappa = 0$ for both batteries; refit on all training days for that many epochs",
    "",
    r"regret$_i$ = revenue of $p^\ast(\lambda_i)$ − revenue of the plan made from $\hat c_i$ (\$/day)",
    "the loss is per day, not the yearly profit",
])
arrow([(122.4, yc + 8), (125.6, yc + 8)])

block(126, yc, 28, hc, "train", "Selection", [
    "on validation folds only",
    "",
    "blend weights a on the",
    "simplex, step 0.1",
    "(66 candidates)",
    "",
    "for each: simulate the",
    "evaluator on Fold 1 and",
    "Fold 2 (start full)",
    "pick max total revenue",
    "",
    "terminal value mode",
    "(none, fixed, adaptive,",
    "48-h lookahead) → none",
    "",
    "validation / test revenue",
    "lossless  \\$43,675 / \\$13,449",
    "lossy      \\$38,963 / \\$11,075",
    "(test fold: reported once)",
])
arrow([(154.4, yc + hc / 2), (157.6, yc + hc / 2)])

block(158, yc, 23, hc, "out", "Export", [
    "scripts/",
    "export_submission.py",
    "",
    "refit members on all",
    "366 days of 2024",
    r"$w = \Sigma_j\, a_j w_j$",
    "",
    "models/lossless.npz",
    "models/lossy.npz:",
    "  coef (81)",
    "  intercept",
    "  x_mean (81)",
    "  x_scale (81)",
    "  layout = hourly",
    "  target_mode = level",
    "",
    "submission_config.json",
    "(weights, terminal",
    "value = none)",
])

# cross-panel links: model file -> price model; scheduler reused as SPO+ oracle
arrow([(169.5, yc + hc + 0.4), (169.5, 75.2), (101.5, 75.2), (101.5, yb - 0.4)], color="#00a888", halo=True)
text(137, 76.0, "loaded on first call", size=BODY - 0.3, color="#00a888", ha="center",
     bbox=dict(fc="white", ec="none", pad=0.4), z=6)
arrow([(138.5, yb - 0.4), (138.5, 72.4), (123.6, 72.4), (123.6, yc + 17), (121.0, yc + 17)], color="#f47230",
      ls=(0, (2.4, 1.4)))
text(138.0, 72.9, "oracle", size=BODY - 0.3, color="#f47230", ha="right")

for ext, kw in (("pdf", {}), ("png", {"dpi": 600})):
    fig.savefig(OUT / f"fig_pipeline.{ext}", **kw)
print("saved", OUT / "fig_pipeline.pdf", OUT / "fig_pipeline.png")
