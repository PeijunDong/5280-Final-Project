"""Calendar supplement to the RQ1-RQ4 analysis: weekday cycle, public holidays, full-year season prices.

Reads the teacher data (data/*.csv) and analysis/results/daily_records.csv (written by run_analysis.py);
nothing is trained or re-optimised here. Run after run_analysis.py:

    .venv/bin/python analysis/run_calendar.py

Outputs (analysis/results/):
    calendar_weekday.csv            prices / net load by weekday (raw and month-adjusted)
    calendar_weekday_revenue.csv    revenue, shortfall vs perfect daily forecast and capture by weekday
    calendar_holidays.csv           each 2024 US holiday vs same-weekday comparison days
    calendar_season_prices.csv      full-year price statistics for all four seasons
    calendar_tests.json             weekend-vs-weekday tests and the hourly-profile similarity of holidays
    figures/figS1_season_prices.*   figures/figS2_weekday.*   figures/figS3_holidays.*
"""
import csv
import datetime as dt
import json
import sys
from pathlib import Path

import numpy as np
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

import style  # noqa: E402
from src.data.loader import load_all, N_HISTORY  # noqa: E402

OUT = ROOT / "analysis" / "results"
FIG = OUT / "figures"
WD = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
SEASONS = ["Spring", "Summer", "Fall", "Winter"]
SEASON_MONTHS = {"Spring": (3, 4, 5), "Summer": (6, 7, 8), "Fall": (9, 10, 11), "Winter": (12, 1, 2)}
SEASON_COLOR = {"Spring": "#008a17", "Summer": "#f2a600", "Fall": "#f47230", "Winter": "#257de0"}
DAYTYPE_COLOR = {"Mon–Fri": "#6a4ce2", "Sat": "#f2a600", "Sun": "#ec4647", "holiday": "#191919"}

# 2024 US holidays. The data set does not name its market; prices are in USD and the load pattern is a US
# grid's, so the US calendar is assumed. "NERC" = the six NERC off-peak holidays used by US power markets.
HOLIDAYS = {
    dt.date(2024, 1, 1): ("New Year's Day", "NERC"),
    dt.date(2024, 1, 15): ("Martin Luther King Jr. Day", "federal"),
    dt.date(2024, 2, 19): ("Presidents' Day", "federal"),
    dt.date(2024, 5, 27): ("Memorial Day", "NERC"),
    dt.date(2024, 6, 19): ("Juneteenth", "federal"),
    dt.date(2024, 7, 4): ("Independence Day", "NERC"),
    dt.date(2024, 9, 2): ("Labor Day", "NERC"),
    dt.date(2024, 10, 14): ("Columbus Day", "federal"),
    dt.date(2024, 11, 11): ("Veterans Day", "federal"),
    dt.date(2024, 11, 28): ("Thanksgiving", "NERC"),
    dt.date(2024, 11, 29): ("Day after Thanksgiving", "informal"),
    dt.date(2024, 12, 24): ("Christmas Eve", "informal"),
    dt.date(2024, 12, 25): ("Christmas Day", "NERC"),
}


def season_of(m):
    return next(s for s, ms in SEASON_MONTHS.items() if m in ms)


def nanmean(v):
    v = [x for x in v if not np.isnan(x)]
    return float(np.mean(v)) if v else np.nan


def write_csv(path, rows):
    with open(path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        for r in rows:
            w.writerow({k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items()})


# ======================================================================= data
def load_days():
    d = load_all()
    idx = np.arange(N_HISTORY, d.n_days)
    dates = [dt.date(2024, int(d.month[i]), int(d.day[i])) for i in idx]
    wd = np.array([x.weekday() for x in dates])                      # 0 = Mon
    assert all((int(d.weekday[i]) - 2) % 7 == w for i, w in zip(idx, wd)), "weekday column mismatch"
    P, L = d.price[idx], d.load[idx]
    month = np.array([x.month for x in dates])
    hol = np.array([x in HOLIDAYS for x in dates])
    return dict(dates=dates, wd=wd, month=month, P=P, L=L, hol=hol, idx=idx)


def read_records():
    with open(OUT / "daily_records.csv") as fh:
        return [r for r in csv.DictReader(fh) if r["variant"] == "main"]


def month_adjust(x, month, keep):
    """x minus the mean of the same month's ordinary days (holidays excluded from the mean)."""
    out = np.empty_like(x)
    for m in range(1, 13):
        s = month == m
        out[s] = x[s] - x[s & keep].mean()
    return out


# ======================================================================= weekday
def weekday_tables(D):
    P, L, wd, hol, month = D["P"], D["L"], D["wd"], D["hol"], D["month"]
    pm, lm = P.mean(1), L.mean(1) / 1000
    sd, spread, neg = P.std(1), P.max(1) - P.min(1), (P < 0).sum(1)
    ordinary = ~hol
    pa, la = month_adjust(pm, month, ordinary), month_adjust(lm, month, ordinary)
    rows = []
    for k, name in enumerate(WD):
        s = (wd == k) & ordinary
        rows.append(dict(weekday=name, n_days=int(s.sum()), price_mean=pm[s].mean(), price_mean_month_adj=pa[s].mean(),
                         price_volatility=sd[s].mean(), price_spread=spread[s].mean(), negative_price_hours=neg[s].mean(),
                         net_load_gw=lm[s].mean(), net_load_gw_month_adj=la[s].mean(),
                         price_mean_month_adj_ci95=1.96 * pa[s].std(ddof=1) / np.sqrt(s.sum()),
                         net_load_month_adj_ci95=1.96 * la[s].std(ddof=1) / np.sqrt(s.sum())))
    wk, we = (wd < 5) & ordinary, (wd >= 5) & ordinary
    tests = {}
    for name, x in (("price_mean_month_adj", pa), ("net_load_gw_month_adj", la), ("price_volatility", sd),
                    ("price_spread", spread)):
        tests[name] = dict(weekday_mean=float(x[wk].mean()), weekend_mean=float(x[we].mean()),
                           difference=float(x[we].mean() - x[wk].mean()),
                           mann_whitney_p=float(stats.mannwhitneyu(x[we], x[wk]).pvalue),
                           kruskal_7_days_p=float(stats.kruskal(*[x[(wd == k) & ordinary] for k in range(7)]).pvalue))
    # hourly profiles (ordinary days, full year)
    prof = {"Mon–Fri": wk, "Sat": (wd == 5) & ordinary, "Sun": (wd == 6) & ordinary, "holiday": hol}
    profiles = {k: (P[s].mean(0), L[s].mean(0) / 1000) for k, s in prof.items()}
    # month-adjusted hourly price profile -> which day type do holidays resemble?
    Pa = P - np.array([P[(month == m) & ordinary].mean(0) for m in month])
    hp = Pa[hol].mean(0)
    tests["holiday_profile_correlation"] = {k: float(np.corrcoef(hp, Pa[prof[k]].mean(0))[0, 1])
                                            for k in ("Mon–Fri", "Sat", "Sun")}
    tests["note"] = ("Days are autocorrelated, so p-values are indicative only. Month-adjusted = daily value minus the "
                     "mean of the same month's non-holiday days. Holidays are excluded from the weekday groups.")
    return rows, tests, profiles


def weekday_revenue(D, R):
    hol_dates = {x.isoformat() for x in HOLIDAYS}
    out = []
    groups = [("full_year_training_free", ("baseline", "mean7")), ("jul_dec", ("baseline", "mean7", "m1", "m2"))]
    for period, methods in groups:
        for kind in ("lossless", "lossy"):
            ref = {r["date"]: float(r["daily_revenue"]) for r in R
                   if r["period"] == period and r["method"] == "perfect_daily" and r["battery"] == kind}
            for m in methods:
                rows = [r for r in R if r["period"] == period and r["method"] == m and r["battery"] == kind]
                for k, name in enumerate(WD):
                    sel = [r for r in rows if dt.date.fromisoformat(r["date"]).weekday() == k and r["date"] not in hol_dates]
                    rev = np.array([float(r["daily_revenue"]) for r in sel])
                    pr = np.array([ref[r["date"]] for r in sel])
                    out.append(dict(period=period, battery=kind, method=m, weekday=name, n_days=len(sel),
                                    revenue_mean=rev.mean(), perfect_daily_mean=pr.mean(),
                                    shortfall_mean=(pr - rev).mean(),
                                    shortfall_ci95=1.96 * (pr - rev).std(ddof=1) / np.sqrt(len(sel)),
                                    capture_pct=100 * rev.sum() / pr.sum()))
    return out


# ======================================================================= holidays
def holiday_table(D, R):
    dates, wd, P, L, hol = D["dates"], D["wd"], D["P"], D["L"], D["hol"]
    pos = {x: i for i, x in enumerate(dates)}
    recs = {}
    for r in R:
        if r["battery"] == "lossless":
            recs[(r["period"], r["method"], r["date"])] = float(r["daily_revenue"])

    def shortfall(period, m, day):
        k = day.isoformat()
        if (period, m, k) not in recs:
            return np.nan
        return recs[(period, "perfect_daily", k)] - recs[(period, m, k)]

    rows = []
    for h, (name, kind) in sorted(HOLIDAYS.items()):
        i = pos[h]
        comp = [pos[h + dt.timedelta(weeks=w)] for w in (-2, -1, 1, 2)
                if h + dt.timedelta(weeks=w) in pos and not hol[pos[h + dt.timedelta(weeks=w)]]]
        nxt = h + dt.timedelta(days=1)
        comp_next = [c + 1 for c in comp if c + 1 < len(dates) and not hol[c + 1]]
        row = dict(date=h.isoformat(), holiday=name, type=kind, weekday=WD[wd[i]], n_comparison_days=len(comp),
                   price_mean=P[i].mean(), price_mean_comparison=P[comp].mean(),
                   price_diff=P[i].mean() - P[comp].mean(),
                   net_load_gw=L[i].mean() / 1000, net_load_gw_comparison=L[comp].mean() / 1000,
                   net_load_diff_pct=100 * (L[i].mean() / L[comp].mean() - 1),
                   spread=P[i].max() - P[i].min(), spread_comparison=float(np.mean([P[c].max() - P[c].min() for c in comp])))
        for m in ("baseline", "mean7"):
            row[f"shortfall_{m}_holiday"] = shortfall("full_year_training_free", m, h)
            row[f"shortfall_{m}_comparison"] = nanmean(([shortfall("full_year_training_free", m, dates[c]) for c in comp]))
            row[f"shortfall_{m}_day_after"] = shortfall("full_year_training_free", m, nxt)
            row[f"shortfall_{m}_day_after_comparison"] = nanmean((
                [shortfall("full_year_training_free", m, dates[c]) for c in comp_next]))
        row["shortfall_m2_holiday"] = shortfall("jul_dec", "m2", h)
        row["shortfall_m2_comparison"] = nanmean(([shortfall("jul_dec", "m2", dates[c]) for c in comp]))
        row["shortfall_m2_day_after"] = shortfall("jul_dec", "m2", nxt)
        rows.append(row)
    return rows


# ======================================================================= seasons
def season_table(D):
    P, month = D["P"], D["month"]
    rows, prof = [], {}
    for s in SEASONS:
        sel = np.isin(month, SEASON_MONTHS[s])
        X = P[sel]
        rows.append(dict(season=s, months="Dec+Jan–Feb" if s == "Winter" else
                         {"Spring": "Mar–May", "Summer": "Jun–Aug", "Fall": "Sep–Nov"}[s],
                         n_days=int(sel.sum()), price_mean=X.mean(), price_volatility=X.std(1).mean(),
                         price_spread=(X.max(1) - X.min(1)).mean(), negative_price_hours=(X < 0).sum(1).mean(),
                         min_price=X.min(), max_price=X.max(),
                         out_of_sample_for_trained_models="no" if s == "Spring" else
                         {"Summer": "Jul–Aug only", "Fall": "yes", "Winter": "Dec only"}[s]))
        prof[s] = (X.mean(0), np.percentile(X, 25, 0), np.percentile(X, 75, 0), (X < 0).mean(0) * 100)
    return rows, prof


# ======================================================================= figures
def fig_seasons(rows, prof):
    fig = plt.figure(figsize=(12, 7.6))
    gs = fig.add_gridspec(2, 4, height_ratios=[1.25, 1], hspace=0.45, wspace=0.35)
    a = fig.add_subplot(gs[0, :2])
    b = fig.add_subplot(gs[0, 2:])
    h = np.arange(1, 25)
    for s in SEASONS:
        mean, q1, q3, neg = prof[s]
        a.fill_between(h, q1, q3, color=SEASON_COLOR[s], alpha=0.12, lw=0)
        a.plot(h, mean, color=SEASON_COLOR[s], label=s)
        b.plot(h, neg, color=SEASON_COLOR[s], label=s, marker="o", ms=3)
    a.axhline(0, color="#999999", lw=0.8)
    a.set(xlim=(1, 24), xticks=[1, 6, 12, 18, 24], xlabel="hour of day", ylabel="price ($/MWh)")
    a.set_title("Mean hourly price by season, 2024 (band = 25–75 % of days)", loc="left")
    a.legend(loc="upper left", ncol=4)
    b.set(xlim=(1, 24), xticks=[1, 6, 12, 18, 24], xlabel="hour of day", ylabel="share of days with price < 0 (%)")
    b.set_title("How often each hour has a negative price", loc="left")
    b.legend(loc="upper right")
    keys = [("price_mean", "mean price ($/MWh)"), ("price_volatility", "mean daily σ ($/MWh)"),
            ("price_spread", "mean daily spread max−min ($/MWh)"), ("negative_price_hours", "negative-price hours per day")]
    for j, (k, lab) in enumerate(keys):
        ax = fig.add_subplot(gs[1, j])
        v = [r[k] for r in rows]
        ax.bar(range(4), v, 0.65, color=[SEASON_COLOR[s] for s in SEASONS])
        for x, y in enumerate(v):
            ax.text(x, y, f"{y:.1f}", ha="center", va="bottom", fontsize=7.5, color=style.TEXT)
        ax.set_xticks(range(4))
        ax.set_xticklabels([f"{r['season']}\n{r['n_days']} d" for r in rows], fontsize=7.5)
        ax.set_title(lab, loc="left", fontsize=9)
        ax.grid(axis="x", visible=False)
        ax.set_ylim(0, max(v) * 1.18)
    fig.suptitle("Full-year prices by season, all 366 days of 2024 (Spring Mar–May, Summer Jun–Aug, Fall Sep–Nov, "
                 "Winter Dec+Jan–Feb).\nSpring is in the trained models' training data, "
                 "so no out-of-sample forecasts exist for it)", x=0.01, ha="left", fontsize=9, color=style.TEXT2)
    style.save(fig, FIG / "figS1_season_prices")
    plt.close(fig)


def fig_weekday(wrows, profiles, rev):
    fig, ax = plt.subplots(2, 3, figsize=(13, 7.8))
    h = np.arange(1, 25)
    for k, (pp, ll) in profiles.items():
        if k == "holiday":   # 13 days, mostly in winter: raw profile is dominated by season, see figS3 instead
            continue
        ax[0, 0].plot(h, pp, label=k, color=DAYTYPE_COLOR[k])
        ax[0, 1].plot(h, ll, label=k, color=DAYTYPE_COLOR[k])
    ax[0, 0].set(xticks=[1, 6, 12, 18, 24], xlabel="hour of day", ylabel="price ($/MWh)")
    ax[0, 0].set_title("Mean hourly price, full year (holidays excluded)", loc="left")
    ax[0, 1].set(xticks=[1, 6, 12, 18, 24], xlabel="hour of day", ylabel="realized net load (GW)")
    ax[0, 1].set_title("Mean hourly net load, full year (holidays excluded)", loc="left")
    for a in ax[0, :2]:
        a.legend(loc="upper left")
    x = np.arange(7)
    cols = [DAYTYPE_COLOR["Mon–Fri"]] * 5 + [DAYTYPE_COLOR["Sat"], DAYTYPE_COLOR["Sun"]]
    for a, key, ci, lab in ((ax[0, 2], "net_load_gw_month_adj", "net_load_month_adj_ci95", "net load vs month mean (GW)"),
                            (ax[1, 0], "price_mean_month_adj", "price_mean_month_adj_ci95", "daily mean price vs month mean ($/MWh)")):
        v = [r[key] for r in wrows]
        a.bar(x, v, 0.65, color=cols, yerr=[r[ci] for r in wrows], ecolor="#555555", capsize=2, error_kw=dict(lw=0.8))
        a.axhline(0, color="#999999", lw=0.8)
        a.set_xticks(x)
        a.set_xticklabels([f"{r['weekday']}\n{r['n_days']} d" for r in wrows])
        a.set_ylabel(lab)
        a.grid(axis="x", visible=False)
    ax[0, 2].set_title("Net load by weekday (month-adjusted, 95 % CI)", loc="left")
    ax[1, 0].set_title("Daily price by weekday (month-adjusted, 95 % CI)", loc="left")
    for c, kind in enumerate(("lossless", "lossy")):
        a = ax[1, 1 + c]
        series = [("full_year_training_free", "baseline", "Baseline (yesterday's price), full year"),
                  ("full_year_training_free", "mean7", "7-day mean, full year"),
                  ("jul_dec", "m2", "M2 blend (submitted), Jul–Dec")]
        w = 0.27
        for j, (period, m, lab) in enumerate(series):
            rr = [r for r in rev if r["period"] == period and r["method"] == m and r["battery"] == kind]
            a.bar(x + (j - 1) * w, [r["shortfall_mean"] for r in rr], w * 0.92, color=style.COLOR[m], label=lab,
                  yerr=[r["shortfall_ci95"] for r in rr], ecolor="#555555", capsize=1.5, error_kw=dict(lw=0.7))
        a.set_xticks(x)
        a.set_xticklabels(WD)
        a.set_ylabel("shortfall vs perfect daily forecast ($/day)")
        a.set_title(f"{style.BATTERY[kind]}: revenue lost to forecast error", loc="left")
        a.grid(axis="x", visible=False)
        a.set_ylim(0, a.get_ylim()[1] * 1.25)
        a.legend(loc="upper right", fontsize=7)
    fig.tight_layout()
    style.save(fig, FIG / "figS2_weekday")
    plt.close(fig)


def fig_holidays(hrows):
    fig, ax = plt.subplots(1, 3, figsize=(13, 5.2), sharey=True, gridspec_kw={"width_ratios": [1, 1, 1.3]})
    y = np.arange(len(hrows))
    labels = [f"{r['holiday']} ({r['date'][5:]}, {r['weekday']})" for r in hrows]
    col = {"NERC": "#191919", "federal": "#6a4ce2", "informal": "#9a9a9a"}
    for a, key, lab in ((ax[0], "net_load_diff_pct", "net load vs same weekday ±1–2 weeks (%)"),
                        (ax[1], "price_diff", "daily mean price vs same weekday ±1–2 weeks ($/MWh)")):
        v = [r[key] for r in hrows]
        a.hlines(y, 0, v, color="#cccccc", lw=1.5)
        a.scatter(v, y, s=36, color=[col[r["type"]] for r in hrows], zorder=3)
        a.axvline(0, color="#999999", lw=0.8)
        a.set_xlabel(lab)
        a.grid(axis="y", visible=False)
    ax[0].set_yticks(y)
    ax[0].set_yticklabels(labels, fontsize=7.5)
    ax[0].invert_yaxis()
    ax[0].set_title("Net load on the holiday", loc="left")
    ax[1].set_title("Price on the holiday (MLK Day = outlier)", loc="left")
    from matplotlib.lines import Line2D
    ax[0].legend(handles=[Line2D([], [], marker="o", lw=0, color=c, label={"NERC": "NERC holiday", "federal":
                 "other federal holiday", "informal": "informal (no federal holiday)"}[k]) for k, c in col.items()],
                 loc="upper center", bbox_to_anchor=(0.5, -0.13), ncol=3, fontsize=7)
    a = ax[2]
    w = 0.38
    for j, (key, lab, c) in enumerate((("shortfall_baseline_day_after", "Baseline, day after holiday",
                                        style.COLOR["baseline"]),
                                       ("shortfall_baseline_day_after_comparison", "Baseline, same weekday ±1–2 weeks",
                                        "#9dc8f7"))):
        a.barh(y + (j - 0.5) * w, [r[key] for r in hrows], w * 0.92, color=c, label=lab)
    a.set_xlabel("lossless shortfall vs perfect daily forecast ($/day)")
    a.set_title("Baseline forecast error, day after a holiday", loc="left")
    a.grid(axis="y", visible=False)
    a.legend(loc="lower right", fontsize=7)
    fig.tight_layout()
    style.save(fig, FIG / "figS3_holidays")
    plt.close(fig)


# ======================================================================= main
def main():
    style.apply()
    D = load_days()
    R = read_records()
    # consistency with daily_records (same truth prices)
    ref = {r["date"]: float(r["price_volatility"]) for r in R
           if r["period"] == "full_year_training_free" and r["method"] == "perfect_daily" and r["battery"] == "lossless"}
    assert max(abs(ref[x.isoformat()] - D["P"][i].std()) for i, x in enumerate(D["dates"])) < 1e-6

    wrows, tests, profiles = weekday_tables(D)
    rev = weekday_revenue(D, R)
    hrows = holiday_table(D, R)
    srows, sprof = season_table(D)
    write_csv(OUT / "calendar_weekday.csv", wrows)
    write_csv(OUT / "calendar_weekday_revenue.csv", rev)
    write_csv(OUT / "calendar_holidays.csv", hrows)
    write_csv(OUT / "calendar_season_prices.csv", srows)
    (OUT / "calendar_tests.json").write_text(json.dumps(tests, indent=2))
    fig_seasons(srows, sprof)
    fig_weekday(wrows, profiles, rev)
    fig_holidays(hrows)
    print("calendar supplement done ->", OUT)


if __name__ == "__main__":
    main()
