"""Slide-sized figures and LaTeX-style equation images for the final presentation.

Run: .venv/bin/python docs/slides/make_slide_figures.py
Outputs: docs/slides/figures/*.png (white background, Cornell red accent).
All numbers are read from files under data/ and results/; nothing is typed in.
"""
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import csv

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "docs" / "slides" / "figures"
OUT.mkdir(parents=True, exist_ok=True)

RED, INK, GRAY, LIGHT, SLATE = "#B31B1B", "#222222", "#8C8C8C", "#E6E6E6", "#4D6A8A"

mpl.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 15, "axes.titlesize": 15, "axes.labelsize": 15,
    "xtick.labelsize": 13, "ytick.labelsize": 13, "legend.fontsize": 13,
    "text.color": INK, "axes.labelcolor": INK, "xtick.color": "#555555", "ytick.color": "#555555",
    "axes.edgecolor": "#BBBBBB", "axes.grid": True, "grid.color": LIGHT, "grid.linewidth": 0.8,
    "axes.axisbelow": True, "axes.spines.top": False, "axes.spines.right": False,
    "legend.frameon": False, "savefig.bbox": "tight", "savefig.facecolor": "white",
    "mathtext.fontset": "cm",
})


def rows(path):
    with open(ROOT / path, newline="") as fh:
        return list(csv.DictReader(fh))


def save(fig, name):
    fig.savefig(OUT / f"{name}.png", dpi=220)
    plt.close(fig)


# ---------------------------------------------------------------- EDA -> features
def eda():
    d = rows("data/training_data.csv")
    hour = np.array([int(r["hour"]) for r in d])
    month = np.array([int(r["month"]) for r in d])
    price = np.array([float(r["da_price_usd_per_mwh"]) for r in d])
    f = np.array([float(r["da_net_load_forecast_mw"]) for r in d]) / 1000
    smap = {12: "Winter", 1: "Winter", 2: "Winter", 3: "Spring", 4: "Spring", 5: "Spring",
            6: "Summer", 7: "Summer", 8: "Summer", 9: "Fall", 10: "Fall", 11: "Fall"}
    season = np.array([smap[m] for m in month])
    hrs = np.arange(1, 25)
    fig, ax = plt.subplots(1, 3, figsize=(17, 4.8), gridspec_kw={"wspace": 0.34})

    cols = {"Winter": SLATE, "Spring": "#5B8C5A", "Summer": RED, "Fall": "#C08A2B"}
    for s, c in cols.items():
        prof = [price[(season == s) & (hour == h)].mean() for h in hrs]
        ax[0].plot(hrs, prof, color=c, lw=2.6, label=s)
    ax[0].axhline(0, color="#999999", lw=1)
    ax[0].set(title="(a) Daily shape: midday valley, evening peak", xlabel="hour", ylabel="mean price ($/MWh)",
              xticks=[1, 6, 12, 18, 24])
    ax[0].legend(ncol=2, loc="lower left", fontsize=12, handlelength=1.2, columnspacing=0.8)
    ax[0].set_ylim(-45, 100)

    r = np.corrcoef(price, f)[0, 1]
    ax[1].scatter(f, price, s=4, alpha=0.18, color=SLATE, edgecolors="none")
    ax[1].set(title="(b) Price follows net-load forecast", xlabel="net-load forecast (GW)",
              ylabel="price ($/MWh)", ylim=(-80, 320))
    ax[1].text(0.04, 0.92, f"corr = {r:.2f}", transform=ax[1].transAxes, color=RED, fontsize=15, weight="bold")

    neg = [100 * (price[hour == h] < 0).mean() for h in hrs]
    ax[2].bar(hrs, neg, color=RED, width=0.75)
    ax[2].set(title="(c) Negative prices cluster at midday", xlabel="hour", ylabel="hours with price < 0 (%)",
              xticks=[1, 6, 12, 18, 24])
    save(fig, "eda_features")


# ---------------------------------------------------------------- accuracy vs revenue
OFF = {"Yesterday's price": (12, -16, "left"), "7-day mean": (0, -22, "center"), "Ridge": (12, 0, "left"),
       "Boosted trees": (0, -22, "center"), "MLP": (12, 0, "left"), "M1: 7-day mean + Ridge": (0, 22, "center"),
       "M2: blend (submitted)": (14, 0, "left"), "SPO+ alone": (14, 8, "left")}


def accuracy():
    m = {r["predictor"]: float(r["RMSE"]) for r in rows("results/method1/run4_pruned/forecast_metrics_selection_mean.csv")}
    rev = {}
    for r in rows("results/method1/run4_pruned/revenue_runs.csv"):
        if r["tv"] == "none" and r["role"] == "selection":
            k = (r["kind"], r["predictor"])
            rev[k] = rev.get(k, 0.0) + float(r["total_revenue"])
    fc = {(r["variant"], r["kind"]): r for r in rows("results/method2/run1_full/final_comparison.csv")}
    names = {"persist_yesterday": "Yesterday's price", "persist_mean7": "7-day mean", "ridgeA_a1000": "Ridge",
             "hgbA_l15_raw": "Boosted trees", "mlpA_64x32": "MLP", "ens_mean7+ridge1000": "M1: 7-day mean + Ridge"}
    fig, axes = plt.subplots(1, 2, figsize=(15, 5.4), gridspec_kw={"wspace": 0.22})
    for ax, kind in zip(axes, ["lossless", "lossy"]):
        for p, lab in names.items():
            x, y = m[p], rev[(kind, p)] / 1000
            hl = p == "ens_mean7+ridge1000"
            ax.scatter(x, y, s=110, color=RED if hl else SLATE, zorder=3)
            dx, dy, ha = OFF[lab]
            ax.annotate(lab, (x, y), xytext=(dx, dy), textcoords="offset points", fontsize=13, ha=ha,
                        va="center", color=RED if hl else INK, weight="bold" if hl else "normal")
        for v, lab in [("blend|simplex_best", "M2: blend (submitted)"), ("member|spo", "SPO+ alone")]:
            row = fc[(v, kind)]
            x, y = float(row["sel_RMSE"]), float(row["selection_total"]) / 1000
            hl = v.startswith("blend")
            ax.scatter(x, y, s=150, marker="D", color=RED if hl else "#C08A2B", zorder=4)
            dx, dy, ha = OFF[lab]
            ax.annotate(lab, (x, y), xytext=(dx, dy), textcoords="offset points", fontsize=13, ha=ha,
                        va="center", color=RED if hl else INK, weight="bold" if hl else "normal")
        lo, hi = ax.get_ylim()
        ax.set_ylim(lo, hi + 0.08 * (hi - lo))
        ax.set(title=f"{kind.capitalize()} battery", xlabel="forecast RMSE ($/MWh), lower = more accurate",
               ylabel="revenue, Jul–Oct (k$)", xlim=(18.5, 31))
    save(fig, "accuracy_vs_revenue")


# ---------------------------------------------------------------- headline results
def capture():
    fc = {(r["variant"], r["kind"]): r for r in rows("results/method2/run1_full/final_comparison.csv")}
    items = [("member|persist_yesterday", "Baseline: yesterday's price"),
            ("member|ens_mean7_ridge", "Method 1: 7-day mean + Ridge"),
            ("member|spo", "SPO+ alone"),
            ("blend|simplex_best", "Method 2: blend (submitted)")]
    fig, axes = plt.subplots(1, 2, figsize=(15, 4.6), sharey=True, gridspec_kw={"wspace": 0.08})
    for ax, (col, title) in zip(axes, [("selection_pct_truth", "Validation (Jul–Oct)"),
                                       ("test_pct_truth", "Test (Nov–Dec), never used to choose")]):
        for i, (v, lab) in enumerate(items):
            y = len(items) - 1 - i
            for kind, c, dy in [("lossless", RED, 0.14), ("lossy", SLATE, -0.14)]:
                val = float(fc[(v, kind)][col])
                ax.plot([92, val], [y + dy, y + dy], color=LIGHT, lw=3, zorder=1)
                ax.scatter(val, y + dy, s=120, color=c, zorder=3, label=kind if i == 0 else None)
                ax.text(val + 0.12, y + dy, f"{val:.1f}%", va="center", fontsize=13, color=c)
        ax.set(title=title, xlim=(92, 99.4), xlabel="% of revenue with perfect daily price forecast")
        ax.set_yticks(range(len(items)))
        ax.set_yticklabels([lab for _, lab in items][::-1])
        ax.grid(axis="y", visible=False)
    fig.legend(*axes[0].get_legend_handles_labels(), loc="upper center", ncol=2, bbox_to_anchor=(0.6, 1.08))
    save(fig, "capture")


# ---------------------------------------------------------------- equations
def eq(name, lines, width=9.0, size=24):
    fig = plt.figure(figsize=(width, 0.62 * len(lines) + 0.2))
    for i, s in enumerate(lines):
        fig.text(0.0, 1 - (i + 0.6) / len(lines), s, fontsize=size, color=INK, va="center", ha="left")
    fig.savefig(OUT / f"{name}.png", dpi=240, transparent=False, facecolor="white", bbox_inches="tight", pad_inches=0.08)
    plt.close(fig)


def equations():
    eq("eq_lp", [
        r"$\max_{p}\;\; -\sum_{t=1}^{24} \hat{\lambda}_t\, p_t$",
        r"$\mathrm{s.t.}\;\; s_{t+1} = s_t + p_t, \qquad s_1 = s_{\mathrm{init}}$",
        r"$\qquad -2.5 \leq p_t \leq 2.5, \qquad 0 \leq s_t \leq 5$",
    ])
    eq("eq_milp", [
        r"$p_t = c_t - d_t, \qquad c_t,\, d_t \geq 0$",
        r"$s_{t+1} = s_t + 0.95\, c_t - d_t / 0.95$",
        r"$c_t \leq 2.5\, z_t, \quad d_t \leq 2.5\,(1 - z_t), \quad z_t \in \{0,1\}$",
        r"$\mathrm{binaries\ only\ where}\ \hat{\lambda}_t < 0$",
    ])
    eq("eq_forecast", [
        r"$\hat{\lambda} = \ell\,\mathbf{1} + \tilde{X} w + b, \qquad \tilde{X} \in \mathbb{R}^{24 \times 81}$",
        r"$w = a_1 w_{\mathrm{7d}} + a_2 w_{\mathrm{Ridge}} + a_3 w_{\mathrm{SPO+}}$",
    ], width=9.5)
    eq("eq_spo", [
        r"$\ell_{\mathrm{SPO+}}(\hat{\lambda}, \lambda) = \max_{p \in \mathcal{P}} (\lambda - 2\hat{\lambda})^{\top} p"
        r" + 2\hat{\lambda}^{\top} p^{*}(\lambda) - \lambda^{\top} p^{*}(\lambda)$",
        r"$\mathrm{regret} = \mathrm{rev}(p^{*}(\lambda)) - \mathrm{rev}(p^{*}(\hat{\lambda}))\ \ [\$/\mathrm{day}]$",
    ], width=11.5, size=22)


if __name__ == "__main__":
    eda()
    accuracy()
    capture()
    equations()
    print(sorted(p.name for p in OUT.glob("*.png")))
