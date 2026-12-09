"""Performance analysis of the existing methods: season, battery efficiency, cross-day planning,
price volatility (RQ1-RQ4). No model is trained here.

    .venv/bin/python analysis/run_analysis.py            # ~2-4 min, writes analysis/results/

Inputs (all produced earlier, nothing refit):
  results/method2/run2_blend_grid/member_predictions.npz   out-of-sample forecasts per fold:
      7-day mean, Ridge(alpha=1000), SPO+ (kappa chosen on the fold's inner hold-out); each fold's
      models were trained only on days before the fold (Jan-Jun -> Jul-Aug, Jan-Aug -> Sep-Oct,
      Jan-Oct -> Nov-Dec).
  results/method2/run1_full/selection_blend.json            blend weights of the submitted model
  configs/method1.json                                      terminal-value grid (cross-day planning)

Evaluation protocol:
  * main period: Jul 1 - Dec 31 2024 (184 days), every day forecast by the model of its fold;
    ONE continuous run per method and battery: starts at 5 MWh on Jul 1, energy carried over
    every day including fold boundaries (Sep 1, Nov 1), never reset.
    split: Jul-Oct = validation (used for every choice), Nov-Dec = test (reported only).
  * supplement: Jan 1 - Dec 31 2024 (366 days) for the training-free rules only (yesterday's
    price, 7-day mean, perfect daily forecast), the only methods that are out-of-sample on Jan-Jun.
  * the day's true prices are used only for revenue, for the reference rows and for post-hoc
    grouping (season / volatility); never as a scheduler input.
"""
import csv
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import style
from src.battery.model import LOSSLESS, LOSSY, S_MAX, simulate, violation
from src.data.loader import load_all
from src.evaluation.evaluator import TOL, daily_true_price, oracle, run
from src.methods.traditional_pto.experiment import cached_scheduler, resolve_fold, tv_name

OUT = ROOT / "analysis" / "results"
FIG = OUT / "figures"
KINDS = {"lossless": LOSSLESS, "lossy": LOSSY}
SEASON_OF = {12: "Winter", 1: "Winter", 2: "Winter", 3: "Spring", 4: "Spring", 5: "Spring",
             6: "Summer", 7: "Summer", 8: "Summer", 9: "Fall", 10: "Fall", 11: "Fall"}
SEASONS = ["Spring", "Summer", "Fall", "Winter"]
MAIN_METHODS = [k for k, _, _ in style.METHODS]
EPS = 1e-6

data = load_all()
CFG2 = json.loads((ROOT / "configs" / "method2.json").read_text())
CFG1 = json.loads((ROOT / "configs" / "method1.json").read_text())
FOLDS = CFG2["folds"]


# ======================================================================= forecasts
def build_forecasts():
    Z = np.load(ROOT / "results/method2/run2_blend_grid/member_predictions.npz")
    sel = json.loads((ROOT / "results/method2/run1_full/selection_blend.json").read_text())
    F = {k: {} for k in KINDS}
    days_all = []
    for f in FOLDS:
        fn = f["name"]
        days = [int(i) for i in Z[f"days__{fn}"]]
        assert days == resolve_fold(data, f)[1]
        days_all += days
        for k in KINDS:
            m7, r, s = Z[f"{k}__{fn}__mean7"], Z[f"{k}__{fn}__ridge"], Z[f"{k}__{fn}__spo"]
            w = sel[k]["predictor_config"]["weights"]
            P = {"baseline": data.price[np.array(days) - 1], "mean7": m7, "ridge": r, "spo": s,
                 "m1": 0.5 * m7 + 0.5 * r, "m2": w["mean7"] * m7 + w["ridge"] * r + w["spo"] * s,
                 "perfect_daily": data.price[days]}
            for m, arr in P.items():
                F[k].setdefault(m, {}).update(dict(zip(days, np.asarray(arr, float))))
    # controlled RQ2 check: the same blend forecasts on both batteries
    F["lossy"]["m2_lossless_model"] = dict(F["lossless"]["m2"])
    F["lossless"]["m2_lossy_model"] = dict(F["lossy"]["m2"])
    return F, days_all, sel


def full_year_forecasts():
    days = list(range(7, data.n_days))
    F = {"baseline": {i: data.price[i - 1] for i in days},
         "mean7": {i: data.price[i - 7:i].mean(axis=0) for i in days},
         "perfect_daily": {i: data.price[i] for i in days}}
    return F, days


# ======================================================================= runs -> daily records
def split_of(i):
    m = int(data.month[i])
    if i < 189:
        return "jan_jun"
    return "validation" if m <= 10 else "test"


def run_method(pred, days, kind, tv=None):
    tv = tv or {"mode": "none"}
    st = []
    r = run(cached_scheduler(pred, days, data, KINDS[kind], tv, solve_times=st), data, days, KINDS[kind], kind)
    if r.failed:
        raise RuntimeError(r.failed)
    return r.schedules, r.soc, np.array(st)


def to_records(sched, soc, solve_t, days, kind, period, method, variant, tv):
    spec, rows = KINDS[kind], []
    for k, i in enumerate(days):
        p, pr = sched[k], data.price[i]
        ch, dis = float(np.maximum(p, 0).sum()), float(np.maximum(-p, 0).sum())
        v = violation(p, soc[k, 0], spec)
        rows.append(dict(
            date=f"2024-{int(data.month[i]):02d}-{int(data.day[i]):02d}", day_index=i, month=int(data.month[i]),
            weekday=int(data.weekday[i]), season=SEASON_OF[int(data.month[i])], split=split_of(i), period=period,
            method=method, variant=variant, terminal_value=tv, battery=kind,
            daily_revenue=-float(pr @ p), price_mean=float(pr.mean()), price_volatility=float(pr.std()),
            price_spread=float(pr.max() - pr.min()), negative_price_hours=int((pr < 0).sum()),
            initial_soc=float(soc[k, 0]), final_soc=float(soc[k, -1]), charging_mwh=ch, discharging_mwh=dis,
            throughput_mwh=ch + dis, active_hours=int((np.abs(p) > EPS).sum()),
            buy_cost=float(pr @ np.maximum(p, 0)), sell_income=float(pr @ np.maximum(-p, 0)),
            feasible=bool(v <= TOL), max_violation=float(v),
            solve_time_s=float(solve_t[k]) if solve_t is not None else float("nan")))
    return rows


def window_oracle_records(days, kind, period):
    _, daily, sched = oracle(data, days, KINDS[kind])
    soc = np.zeros((len(days), 25))
    s = S_MAX
    for k in range(len(days)):
        soc[k] = simulate(sched[k], s, KINDS[kind])
        s = soc[k, -1]
    rows = to_records(sched, soc, None, days, kind, period, "window_oracle", "main", "n/a")
    assert abs(sum(r["daily_revenue"] for r in rows) - daily.sum()) < 1e-6
    return rows


# ======================================================================= small table helpers
def sel_rows(R, **kw):
    return [r for r in R if all((r[k] in v) if isinstance(v, (list, tuple, set)) else r[k] == v for k, v in kw.items())]


def col(R, key):
    return np.array([r[key] for r in R], dtype=float)


def write_csv(path, rows):
    keys = list(rows[0].keys())
    for r in rows[1:]:
        keys += [k for k in r if k not in keys]
    with open(path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=keys)
        w.writeheader()
        for r in rows:
            w.writerow({k: (round(v, 6) if isinstance(v, float) else v) for k, v in r.items()})


def md_table(rows, cols, fmt=None):
    fmt = fmt or {}
    L = ["| " + " | ".join(h for h, _ in cols) + " |", "|" + "---|" * len(cols)]
    for r in rows:
        cells = []
        for _, k in cols:
            v = r.get(k, "")
            if isinstance(v, float) and np.isnan(v):
                cells.append("–")
            elif k in fmt and v != "":
                cells.append(fmt[k].format(v))
            else:
                cells.append(str(v))
        L.append("| " + " | ".join(cells) + " |")
    return L


# ======================================================================= main
def main():
    t0 = time.perf_counter()
    OUT.mkdir(parents=True, exist_ok=True)
    FIG.mkdir(parents=True, exist_ok=True)
    style.apply()
    F, days, sel = build_forecasts()
    R = []
    log = []

    def note(msg):
        print(msg, flush=True)
        log.append(msg)

    # ---------------- main continuous runs (Jul-Dec), terminal value none
    for kind in KINDS:
        for m in MAIN_METHODS + ["perfect_daily"]:
            s, soc, st = run_method(F[kind][m], days, kind)
            R += to_records(s, soc, st, days, kind, "jul_dec", m, "main", "none")
        other = "m2_lossless_model" if kind == "lossy" else "m2_lossy_model"
        s, soc, st = run_method(F[kind][other], days, kind)
        R += to_records(s, soc, st, days, kind, "jul_dec", other, "controlled_rq2", "none")
        R += window_oracle_records(days, kind, "jul_dec")
        note(f"main runs done: {kind} ({time.perf_counter() - t0:.0f}s)")

    # ---------------- RQ3: cross-day planning for M1 and M2 (terminal-value grid of Method 1)
    tvc = CFG1["terminal_value"]
    variants = [{"mode": "lookahead"}] + [{"mode": "fixed", "value": v} for v in tvc["grid_fixed"]] + \
        [{"mode": "adaptive", "reference": ref, "kappa": k} for ref in tvc["references"] for k in tvc["grid_kappa"]]
    grid_rows, chosen_tv = [], {}
    val_mask = np.array([split_of(i) == "validation" for i in days])
    for kind in KINDS:
        for m in ("m1", "m2"):
            base = sel_rows(R, period="jul_dec", method=m, battery=kind, variant="main")
            b = col(base, "daily_revenue")
            grid_rows.append(dict(battery=kind, method=m, terminal_value="none", validation=b[val_mask].sum(),
                                  test=b[~val_mask].sum(), total=b.sum(), d_validation=0.0, d_test=0.0, d_total=0.0,
                                  mean_final_soc=col(base, "final_soc").mean()))
            runs = {}
            for tv in variants:
                s, soc, st = run_method(F[kind][m], days, kind, tv)
                rec = to_records(s, soc, st, days, kind, "jul_dec", m, "crossday", tv_name(tv))
                runs[tv_name(tv)] = rec
                d = col(rec, "daily_revenue")
                grid_rows.append(dict(battery=kind, method=m, terminal_value=tv_name(tv), validation=d[val_mask].sum(),
                                      test=d[~val_mask].sum(), total=d.sum(), d_validation=(d - b)[val_mask].sum(),
                                      d_test=(d - b)[~val_mask].sum(), d_total=(d - b).sum(),
                                      mean_final_soc=col(rec, "final_soc").mean()))
            # only variants that actually change behaviour (carry energy overnight); fixed values <= 30 $/MWh
            # leave the battery empty every evening and are identical to "none"
            cands = [g for g in grid_rows if g["battery"] == kind and g["method"] == m and g["terminal_value"] != "none"
                     and g["mean_final_soc"] > 1e-6]
            best = max(cands, key=lambda g: g["validation"])
            chosen_tv[(kind, m)] = best["terminal_value"]
            keep = {"lookahead", best["terminal_value"]}
            for name in keep:
                for r_ in runs[name]:
                    r_["variant"] = "crossday_lookahead" if name == "lookahead" else "crossday_best_validation"
                    if name == "lookahead" and name == best["terminal_value"]:
                        r_["variant"] = "crossday_lookahead(=best_validation)"
                R += runs[name]
        note(f"RQ3 grid done: {kind} ({time.perf_counter() - t0:.0f}s)")
    write_csv(OUT / "rq3_terminal_value_grid.csv", grid_rows)

    # ---------------- supplement: full year, training-free rules
    Ffy, days_fy = full_year_forecasts()
    for kind in KINDS:
        for m in ("baseline", "mean7", "perfect_daily"):
            s, soc, st = run_method(Ffy[m], days_fy, kind)
            R += to_records(s, soc, st, days_fy, kind, "full_year_training_free", m, "main", "none")
    note(f"full-year supplement done ({time.perf_counter() - t0:.0f}s)")

    verification = verify(R, F, days)
    (OUT / "verification.json").write_text(json.dumps(verification, indent=2))
    note(f"verification: {verification['summary']}")

    tables = analyse(R, days, chosen_tv, grid_rows)
    write_csv(OUT / "daily_records.csv", R)
    figures(R, days, chosen_tv, tables)
    write_results_md(tables, verification, chosen_tv, grid_rows, sel, note_log=log)
    note(f"done in {time.perf_counter() - t0:.0f}s -> {OUT}")


# ======================================================================= verification
def verify(R, F, days):
    out, ok = {}, True
    ref = {}
    with open(ROOT / "results/method2/run1_full/final_comparison.csv") as fh:
        for r in csv.DictReader(fh):
            ref[(r["variant"], r["kind"])] = float(r["selection_total"]) + float(r["test_total"])
    pairs = {"baseline": "member|persist_yesterday", "m1": "member|ens_mean7_ridge", "m2": "blend|simplex_best",
             "spo": "member|spo", "ridge": "member|ridge", "mean7": "member|mean7"}
    for kind in KINDS:
        for m, v in pairs.items():
            fold_sep = 0.0
            for f in FOLDS:
                d = resolve_fold(data, f)[1]
                s, soc, _ = run_method({i: F[kind][m][i] for i in d}, d, kind)
                fold_sep += float(-(data.price[d] * s).sum())
            chained = col(sel_rows(R, period="jul_dec", method=m, battery=kind, variant="main"), "daily_revenue").sum()
            diff_ref = fold_sep - ref[(v, kind)]
            ok &= abs(diff_ref) < 1.0
            out[f"{kind}|{m}"] = dict(fold_separate_total=fold_sep, earlier_reported_total=ref[(v, kind)],
                                      diff_vs_earlier=diff_ref, chained_total=chained,
                                      chained_minus_fold_separate=chained - fold_sep)
        pd_tot = col(sel_rows(R, period="jul_dec", method="perfect_daily", battery=kind, variant="main"), "daily_revenue").sum()
        ref_tot = daily_true_price(data, days, KINDS[kind])[0]
        ok &= abs(pd_tot - ref_tot) < 1e-6
        out[f"{kind}|perfect_daily_vs_daily_true_price"] = pd_tot - ref_tot
    m7_from_npz = np.array([F["lossless"]["mean7"][i] for i in days])
    m7_direct = np.array([data.price[i - 7:i].mean(axis=0) for i in days])
    out["mean7_npz_vs_direct_max_abs"] = float(np.abs(m7_from_npz - m7_direct).max())
    ok &= out["mean7_npz_vs_direct_max_abs"] < 1e-9
    infeasible = [r for r in R if not r["feasible"]]
    out["infeasible_day_records"] = len(infeasible)
    out["max_violation"] = max(r["max_violation"] for r in R)
    ok &= not infeasible
    out["summary"] = "all checks passed" if ok else "CHECK FAILED"
    return out


# ======================================================================= analysis
def group_stats(rows, ref_rows=None, oracle_rows=None):
    d = col(rows, "daily_revenue")
    out = dict(n_days=len(rows), total=d.sum(), avg_daily=d.mean(), sd_daily=d.std(ddof=1) if len(d) > 1 else np.nan,
               pct_negative_days=100 * float((d < 0).mean()))
    if ref_rows is not None:
        out["capture_vs_perfect_daily_pct"] = 100 * d.sum() / col(ref_rows, "daily_revenue").sum()
        out["gap_vs_perfect_daily_per_day"] = (col(ref_rows, "daily_revenue").sum() - d.sum()) / len(d)
    if oracle_rows is not None:
        out["capture_vs_window_oracle_pct"] = 100 * d.sum() / col(oracle_rows, "daily_revenue").sum()
        out["regret_vs_window_oracle_per_day"] = (col(oracle_rows, "daily_revenue").sum() - d.sum()) / len(d)
    return out


def price_stats(rows):
    return dict(n_days=len(rows), price_mean=col(rows, "price_mean").mean(), price_volatility=col(rows, "price_volatility").mean(),
                price_spread=col(rows, "price_spread").mean(), negative_price_hours_per_day=col(rows, "negative_price_hours").mean(),
                min_daily_spread=col(rows, "price_spread").min(), max_daily_spread=col(rows, "price_spread").max())


def analyse(R, days, chosen_tv, grid_rows):
    T = {}
    # ---------------- RQ1
    rq1, rq1s, price_tab = [], [], []
    for period, methods in (("jul_dec", MAIN_METHODS + ["perfect_daily", "window_oracle"]),
                            ("full_year_training_free", ["baseline", "mean7", "perfect_daily"])):
        one = sel_rows(R, period=period, method="perfect_daily", battery="lossless", variant="main")
        for s in SEASONS:
            pr = sel_rows(one, season=s)
            if pr:
                price_tab.append(dict(period=period, season=s, months=season_months(pr), **price_stats(pr)))
        for kind in KINDS:
            for s in SEASONS:
                ref = sel_rows(R, period=period, method="perfect_daily", battery=kind, variant="main", season=s)
                if not ref:
                    continue
                orc = sel_rows(R, period=period, method="window_oracle", battery=kind, variant="main", season=s) or None
                for m in methods:
                    rows = sel_rows(R, period=period, method=m, battery=kind, variant="main", season=s)
                    (rq1 if period == "jul_dec" else rq1s).append(
                        dict(period=period, battery=kind, season=s, method=m, **group_stats(rows, ref, orc),
                             price_mean=col(rows, "price_mean").mean(), price_spread=col(rows, "price_spread").mean()))
    T["rq1"], T["rq1_supp"], T["season_prices"] = rq1, rq1s, price_tab
    # ---------------- RQ2
    rq2 = []
    for m in MAIN_METHODS + ["perfect_daily", "window_oracle"]:
        row = dict(method=m)
        for kind in KINDS:
            rows = sel_rows(R, period="jul_dec", method=m, battery=kind, variant="main")
            row.update(energy_stats(rows, kind))
        rl, ry = row["lossless_total"], row["lossy_total"]
        row["reduction_abs"] = rl - ry
        row["reduction_pct"] = 100 * (rl - ry) / rl if rl > 0 else np.nan
        rq2.append(row)
    ctrl = []
    for kind, m, label in (("lossy", "m2_lossless_model", "lossless-tuned blend on lossy battery"),
                           ("lossless", "m2_lossy_model", "lossy-tuned blend on lossless battery")):
        rows = sel_rows(R, period="jul_dec", method=m, battery=kind)
        own = sel_rows(R, period="jul_dec", method="m2", battery=kind, variant="main")
        ctrl.append(dict(battery=kind, model=label, total=col(rows, "daily_revenue").sum(),
                         own_model_total=col(own, "daily_revenue").sum(),
                         diff=col(rows, "daily_revenue").sum() - col(own, "daily_revenue").sum()))
    T["rq2"], T["rq2_controlled"] = rq2, ctrl
    # ---------------- RQ3
    rq3 = []
    for kind in KINDS:
        for m in ("m1", "m2"):
            base = sel_rows(R, period="jul_dec", method=m, battery=kind, variant="main")
            for lab, var in (("none (today only)", "main"), ("48-h lookahead", "lookahead"),
                             (f"best on validation: {chosen_tv[(kind, m)]}", "best")):
                if var == "main":
                    rows = base
                elif var == "lookahead":
                    rows = [r for r in R if r["period"] == "jul_dec" and r["method"] == m and r["battery"] == kind
                            and r["variant"].startswith("crossday_lookahead")]
                else:
                    rows = [r for r in R if r["period"] == "jul_dec" and r["method"] == m and r["battery"] == kind
                            and r["variant"] in ("crossday_best_validation", "crossday_lookahead(=best_validation)")]
                rq3.append(crossday_row(kind, m, lab, rows, base))
        ref = sel_rows(R, period="jul_dec", method="perfect_daily", battery=kind, variant="main")
        orc = sel_rows(R, period="jul_dec", method="window_oracle", battery=kind, variant="main")
        rq3.append(crossday_row(kind, "perfect_daily", "none (today only), true prices", ref, ref))
        rq3.append(crossday_row(kind, "window_oracle", "whole window known (true prices)", orc, ref))
    T["rq3"] = rq3
    # ---------------- RQ4
    vol = np.array([data.price[i].std() for i in days])
    q1, q2 = np.quantile(vol, [1 / 3, 2 / 3])
    T["rq4_thresholds"] = dict(q1=float(q1), q2=float(q2), n_days=len(days))

    def vgroup(r):
        v = r["price_volatility"]
        return "Low" if v <= q1 else ("Medium" if v <= q2 else "High")
    for r in R:
        if r["period"] == "jul_dec":
            r["volatility_group"] = vgroup(r)
    rq4, corr = [], []
    for kind in KINDS:
        for g in ("Low", "Medium", "High"):
            ref = [r for r in sel_rows(R, period="jul_dec", method="perfect_daily", battery=kind, variant="main")
                   if r["volatility_group"] == g]
            for m in MAIN_METHODS + ["perfect_daily"]:
                rows = [r for r in sel_rows(R, period="jul_dec", method=m, battery=kind, variant="main")
                        if r["volatility_group"] == g]
                rq4.append(dict(battery=kind, volatility_group=g, method=m, **group_stats(rows, ref),
                                mean_volatility=col(rows, "price_volatility").mean(),
                                mean_spread=col(rows, "price_spread").mean()))
        for m in MAIN_METHODS + ["perfect_daily"]:
            rows = sel_rows(R, period="jul_dec", method=m, battery=kind, variant="main")
            x, y = col(rows, "price_volatility"), col(rows, "daily_revenue")
            ref = col(sel_rows(R, period="jul_dec", method="perfect_daily", battery=kind, variant="main"), "daily_revenue")
            corr.append(dict(battery=kind, method=m, pearson_revenue_vs_volatility=float(np.corrcoef(x, y)[0, 1]),
                             spearman_revenue_vs_volatility=spearman(x, y),
                             spearman_gap_to_perfect_vs_volatility=spearman(x, ref - y)))
    T["rq4"], T["rq4_corr"] = rq4, corr
    for name in ("rq1", "rq1_supp", "season_prices", "rq2", "rq2_controlled", "rq3", "rq4", "rq4_corr"):
        write_csv(OUT / f"{name}.csv", T[name])
    return T


def season_months(rows):
    ms = sorted({r["month"] for r in rows})
    names = {1: "Jan", 2: "Feb", 3: "Mar", 4: "Apr", 5: "May", 6: "Jun", 7: "Jul", 8: "Aug", 9: "Sep",
             10: "Oct", 11: "Nov", 12: "Dec"}
    if ms == [1, 2, 12]:
        return "Dec+Jan–Feb"
    return names[ms[0]] if len(ms) == 1 else f"{names[ms[0]]}–{names[ms[-1]]}"


def spearman(x, y):
    rx, ry = np.argsort(np.argsort(x)), np.argsort(np.argsort(y))
    return float(np.corrcoef(rx, ry)[0, 1])


def energy_stats(rows, kind):
    d = col(rows, "daily_revenue")
    ch, dis = col(rows, "charging_mwh").sum(), col(rows, "discharging_mwh").sum()
    return {f"{kind}_total": d.sum(), f"{kind}_avg_daily": d.mean(),
            f"{kind}_charging_mwh": ch, f"{kind}_discharging_mwh": dis, f"{kind}_throughput_mwh": ch + dis,
            f"{kind}_equiv_full_cycles": dis / S_MAX,
            f"{kind}_active_hours_per_day": col(rows, "active_hours").mean(),
            f"{kind}_avg_buy_price": col(rows, "buy_cost").sum() / ch if ch > 0 else np.nan,
            f"{kind}_avg_sell_price": col(rows, "sell_income").sum() / dis if dis > 0 else np.nan,
            f"{kind}_revenue_per_mwh_discharged": d.sum() / dis if dis > 0 else np.nan}


def crossday_row(kind, m, label, rows, base):
    d, b = col(rows, "daily_revenue"), col(base, "daily_revenue")
    val = np.array([r["split"] == "validation" for r in rows])
    fs = col(rows, "final_soc")
    return dict(battery=kind, method=m, planning=label, total=d.sum(), avg_daily=d.mean(),
                validation=d[val].sum(), test=d[~val].sum(),
                improvement_total=(d - b).sum(), improvement_validation=(d - b)[val].sum(),
                improvement_test=(d - b)[~val].sum(), improvement_pct=100 * (d - b).sum() / b.sum(),
                days_better=int(((d - b) > 1e-6).sum()), days_worse=int(((d - b) < -1e-6).sum()),
                days=f"{int(((d - b) > 1e-6).sum())}/{int(((d - b) < -1e-6).sum())}",
                mean_final_soc=fs.mean(), pct_days_final_soc_above_0_5=100 * float((fs > 0.5).mean()))


# ======================================================================= figures
def figures(R, days, chosen_tv, T):
    fig_rq1(T)
    fig_rq2(T)
    fig_rq3_cumulative(R, days, chosen_tv)
    fig_rq3_case(R, days, chosen_tv)
    fig_rq4_bars(T)
    fig_rq4_scatter(R, T)


def _bars(ax, groups, series, value, ref=None, ref_label=None, ylabel=""):
    n = len(series)
    width = 0.8 / n
    x = np.arange(len(groups))
    for j, m in enumerate(series):
        vals = [value(g, m) for g in groups]
        ax.bar(x - 0.4 + width * (j + 0.5), vals, width * 0.92, color=style.COLOR[m], label=style.NAME[m])
    if ref is not None:
        for k, g in enumerate(groups):
            v = ref(g)
            ax.plot([x[k] - 0.42, x[k] + 0.42], [v, v], color=style.COLOR["perfect_daily"], lw=1.6, ls=(0, (4, 2)),
                    label=ref_label if k == 0 else None)
    ax.set_xticks(x)
    ax.set_ylabel(ylabel)
    ax.grid(axis="x", visible=False)


def fig_rq1(T):
    fig, ax = plt.subplots(2, 2, figsize=(11, 7.2), sharey="row")
    for c, kind in enumerate(KINDS):
        rows = [r for r in T["rq1"] if r["battery"] == kind]
        groups = [s for s in SEASONS if any(r["season"] == s for r in rows)]
        get = lambda g, m: next(r["avg_daily"] for r in rows if r["season"] == g and r["method"] == m)
        _bars(ax[0, c], groups, MAIN_METHODS, get, ref=lambda g: get(g, "perfect_daily"),
              ref_label=style.NAME["perfect_daily"], ylabel="average daily revenue ($/day)")
        nd = {g: next(r["n_days"] for r in rows if r["season"] == g) for g in groups}
        mo = {r["season"]: r["months"] for r in T["season_prices"] if r["period"] == "jul_dec"}
        ax[0, c].set_xticklabels([f"{g}\n{mo[g]}, {nd[g]} d" for g in groups])
        ax[0, c].set_title(f"{style.BATTERY[kind]} — out-of-sample Jul–Dec, all methods", loc="left")
        rows = [r for r in T["rq1_supp"] if r["battery"] == kind]
        get2 = lambda g, m: next(r["avg_daily"] for r in rows if r["season"] == g and r["method"] == m)
        _bars(ax[1, c], SEASONS, ["baseline", "mean7"], get2, ref=lambda g: get2(g, "perfect_daily"),
              ref_label=style.NAME["perfect_daily"], ylabel="average daily revenue ($/day)")
        nd = {g: next(r["n_days"] for r in rows if r["season"] == g) for g in SEASONS}
        mo = {r["season"]: r["months"] for r in T["season_prices"] if r["period"] == "full_year_training_free"}
        ax[1, c].set_xticklabels([f"{g}\n{mo[g]}, {nd[g]} d" for g in SEASONS])
        ax[1, c].set_title(f"{style.BATTERY[kind]} — full year, training-free rules only", loc="left")
    h, l = ax[0, 0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=4, bbox_to_anchor=(0.5, -0.04))
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    style.save(fig, FIG / "fig1_rq1_seasonal_revenue")
    plt.close(fig)


def fig_rq2(T):
    methods = MAIN_METHODS + ["perfect_daily", "window_oracle"]
    rows = {r["method"]: r for r in T["rq2"]}
    fig, ax = plt.subplots(1, 2, figsize=(12, 4.8), sharey=True, gridspec_kw={"width_ratios": [1.4, 1]})
    y = np.arange(len(methods))
    for j, m in enumerate(methods):
        c = style.COLOR[m]
        ax[0].barh(y[j] - 0.2, rows[m]["lossless_total"] / 1000, 0.38, color=c)
        ax[0].barh(y[j] + 0.2, rows[m]["lossy_total"] / 1000, 0.38, color=c, alpha=0.45, hatch="////",
                   edgecolor="white", linewidth=0)
        for dy, key in ((-0.2, "lossless_total"), (0.2, "lossy_total")):
            ax[0].text(rows[m][key] / 1000 + 0.4, y[j] + dy, f"{rows[m][key] / 1000:,.1f}", va="center", fontsize=6.5,
                       color=style.TEXT2)
    ax[0].set_yticks(y)
    ax[0].set_yticklabels([style.NAME[m] for m in methods])
    ax[0].invert_yaxis()
    ax[0].set_xlim(0, max(r["lossless_total"] for r in T["rq2"]) / 1000 * 1.12)
    ax[0].set_xlabel("total revenue Jul–Dec, 184 days (k$)")
    ax[0].set_title("Total revenue: solid = lossless (η = 1.0), hatched = lossy (η = 0.95)", loc="left")
    ax[0].grid(axis="y", visible=False)
    red = [rows[m]["reduction_pct"] for m in methods]
    ax[1].barh(y, red, 0.6, color=[style.COLOR[m] for m in methods])
    for k, v in enumerate(red):
        ax[1].text(v + 0.2, y[k], f"{v:.1f}%  (−${rows[methods[k]]['reduction_abs']:,.0f})", va="center", fontsize=7,
                   color=style.TEXT)
    ax[1].set_xlim(0, max(red) * 1.5)
    ax[1].set_xlabel("revenue reduction lossless → lossy (%)")
    ax[1].set_title("Reduction caused by losses", loc="left")
    ax[1].grid(axis="y", visible=False)
    fig.tight_layout()
    style.save(fig, FIG / "fig2_rq2_efficiency")
    plt.close(fig)


def _series(R, kind, m, variant_pred):
    rows = [r for r in R if r["period"] == "jul_dec" and r["method"] == m and r["battery"] == kind and variant_pred(r["variant"])]
    rows.sort(key=lambda r: r["day_index"])
    return rows


def fig_rq3_cumulative(R, days, chosen_tv):
    fig, ax = plt.subplots(1, 2, figsize=(12, 4.4), sharey=True)
    xd = np.arange(len(days))
    nov = next(k for k, i in enumerate(days) if data.month[i] == 11)
    for a, kind in zip(ax, KINDS):
        def matched(rows_cd, rows_b):
            # cumulative difference shown only on days where both runs end with the same stored energy,
            # so energy bought today and sold tomorrow is not counted as a loss today and a gain tomorrow
            d = np.cumsum(col(rows_cd, "daily_revenue") - col(rows_b, "daily_revenue"))
            ok = np.abs(col(rows_cd, "final_soc") - col(rows_b, "final_soc")) < 1e-6
            return xd[ok], d[ok]
        for m in ("m1", "m2"):
            base = _series(R, kind, m, lambda v: v == "main")
            a.plot(*matched(_series(R, kind, m, lambda v: v.startswith("crossday_lookahead")), base),
                   color=style.COLOR[m], label=f"{style.NAME[m]}: 48-h lookahead")
            bv = _series(R, kind, m, lambda v: v in ("crossday_best_validation",))
            if bv:
                a.plot(*matched(bv, base), color=style.COLOR[m], ls=(0, (5, 2)), lw=1.6,
                       label=f"{style.NAME[m]}: {chosen_tv[(kind, m)]} (best on validation)")
        a.plot(*matched(_series(R, kind, "window_oracle", lambda v: v == "main"),
                        _series(R, kind, "perfect_daily", lambda v: v == "main")),
               color=style.COLOR["window_oracle"], lw=1.4, ls=(0, (1, 1.5)),
               label="true prices: window oracle − perfect daily forecast")
        a.axhline(0, color="#999999", lw=0.8)
        a.axvline(nov, color="#999999", lw=0.8, ls="--")
        a.text(nov + 1, a.get_ylim()[1] if False else 0, " test →", fontsize=7, color=style.TEXT2, va="bottom")
        ticks = [k for k, i in enumerate(days) if data.day[i] == 1]
        a.set_xticks(ticks)
        a.set_xticklabels([["Jul", "Aug", "Sep", "Oct", "Nov", "Dec"][j] for j in range(len(ticks))])
        a.set_title(f"{style.BATTERY[kind]}: cumulative revenue, cross-day − today-only\n"
                    "(plotted on days both runs end with equal stored energy)", loc="left")
        a.set_ylabel("cumulative difference ($)")
        a.legend(fontsize=7, loc="upper left")
    fig.tight_layout()
    style.save(fig, FIG / "fig3_rq3_crossday_cumulative")
    plt.close(fig)


def fig_rq3_case(R, days, chosen_tv):
    """Case: M2, lossless. Cross-day variant = 48-h lookahead (parameter-free).
    Rule: among 3-day windows inside the validation period whose schedules differ on at least one day,
    take the window whose 3-day revenue difference is the median (ties: earliest)."""
    kind, m = "lossless", "m2"
    want = "lookahead"
    pred_cd = lambda v: v.startswith("crossday_lookahead")
    base, cd = _series(R, kind, m, lambda v: v == "main"), _series(R, kind, m, pred_cd)
    val_idx = [k for k, r in enumerate(base) if r["split"] == "validation"]
    diffs = np.array([cd[k]["daily_revenue"] - base[k]["daily_revenue"] for k in range(len(base))])
    differ = np.array([abs(cd[k]["throughput_mwh"] - base[k]["throughput_mwh"]) > 1e-6 or abs(diffs[k]) > 1e-6
                       or abs(cd[k]["final_soc"] - base[k]["final_soc"]) > 1e-6 for k in range(len(base))])
    wins = [k for k in val_idx if k + 2 in val_idx and differ[k:k + 3].any()]
    w3 = np.array([diffs[k:k + 3].sum() for k in wins])
    order = np.argsort(w3, kind="stable")
    k0 = wins[order[len(order) // 2]]
    case = dict(battery=kind, method=m, crossday_variant=want, n_candidate_windows=len(wins),
                window_start=base[k0]["date"], three_day_diff=float(w3[order[len(order) // 2]]),
                candidate_diff_quartiles=[float(np.percentile(w3, q)) for q in (25, 50, 75)])
    (OUT / "rq3_case_selection.json").write_text(json.dumps(case, indent=2))
    ks = range(k0, k0 + 3)
    di = [days[k] for k in ks]
    # recompute hourly trajectories from the stored schedules (re-run the 3 days exactly)
    sched = {}
    F, _, _ = build_forecasts()
    from src.battery.model import repair
    from src.methods.traditional_pto.policy import plan
    for lab, rows in (("today only (none)", base), (f"cross-day ({want})", cd)):
        s0 = rows[k0]["initial_soc"]
        p_all, soc_all = [], [s0]
        e = s0
        tv = {"mode": "none"} if rows is base else tv_from_name(want)
        for k in ks:
            i = days[k]
            pr = F[kind][m][i]
            p = repair(plan(pr, e, len(days) - 1 - k, KINDS[kind], tv), e, KINDS[kind])
            assert abs(-(data.price[i] @ p) - rows[k]["daily_revenue"]) < 1e-6
            traj = simulate(p, e, KINDS[kind])
            p_all += list(p)
            soc_all += list(traj[1:])
            e = traj[-1]
        sched[lab] = (np.array(p_all), np.array(soc_all))
    hours = np.arange(72)
    fig, ax = plt.subplots(3, 1, figsize=(10, 7.4), sharex=True)
    ax[0].plot(hours + 0.5, np.concatenate([data.price[i] for i in di]), color=style.TEXT, lw=1.8, label="true price")
    ax[0].plot(hours + 0.5, np.concatenate([F[kind][m][i] for i in di]), color=style.COLOR[m], lw=1.4, ls=(0, (4, 2)),
               label="M2 forecast (scheduler input)")
    ax[0].set_ylabel("price ($/MWh)")
    ax[0].legend(fontsize=7, loc="upper left")
    cols = {"today only (none)": "#9a9a9a", f"cross-day ({want})": style.COLOR[m]}
    for j, (lab, (p, soc)) in enumerate(sched.items()):
        ax[1].bar(hours + 0.3 + 0.4 * j, p, 0.38, color=cols[lab], label=lab)
        ax[2].plot(np.arange(73), soc, color=cols[lab], lw=3.2 if j == 0 else 1.6, ls="-" if j == 0 else (0, (4, 2)),
                   label=lab, zorder=1 + j)
    ax[1].axhline(0, color="#999999", lw=0.8)
    ax[1].set_ylabel("power (MW)\n+ charge / − discharge")
    ax[1].legend(fontsize=7, loc="upper left")
    ax[2].set_ylabel("stored energy (MWh)")
    ax[2].set_ylim(-0.2, 5.4)
    ax[2].legend(fontsize=7, loc="upper left")
    for a in ax:
        for b in (24, 48):
            a.axvline(b, color="#bbbbbb", lw=0.8, ls="--")
    ax[2].set_xticks([0, 6, 12, 18, 24, 30, 36, 42, 48, 54, 60, 66, 72])
    ax[2].set_xlabel("hour (3 consecutive days)")
    revs = {lab: [r["daily_revenue"] for r in rows[k0:k0 + 3]] for lab, rows in (("none", base), ("cross-day", cd))}
    ax[0].set_title(f"Lossless, M2 blend, {base[k0]['date']} to {base[k0 + 2]['date']}. Daily revenue, today only: "
                    + ", ".join(f"\\${v:,.0f}" for v in revs["none"]) + "; cross-day (48-h lookahead): "
                    + ", ".join(f"\\${v:,.0f}" for v in revs["cross-day"]), loc="left", fontsize=8.5)
    fig.tight_layout()
    style.save(fig, FIG / "fig4_rq3_case_3days")
    plt.close(fig)


def tv_from_name(name):
    if name == "lookahead":
        return {"mode": "lookahead"}
    if name.startswith("fixed_"):
        return {"mode": "fixed", "value": float(name.split("_")[1])}
    _, ref, k = name.split("_")
    return {"mode": "adaptive", "reference": ref, "kappa": float(k)}


def fig_rq4_bars(T):
    fig, ax = plt.subplots(1, 2, figsize=(12, 4.4), sharey=True)
    groups = ["Low", "Medium", "High"]
    th = T["rq4_thresholds"]
    for a, kind in zip(ax, KINDS):
        rows = [r for r in T["rq4"] if r["battery"] == kind]
        get = lambda g, m: next(r["avg_daily"] for r in rows if r["volatility_group"] == g and r["method"] == m)
        _bars(a, groups, MAIN_METHODS, get, ref=lambda g: get(g, "perfect_daily"), ref_label=style.NAME["perfect_daily"],
              ylabel="average daily revenue ($/day)")
        lab = {"Low": f"Low\n(σ ≤ {th['q1']:.1f})", "Medium": f"Medium\n({th['q1']:.1f} < σ ≤ {th['q2']:.1f})",
               "High": f"High\n(σ > {th['q2']:.1f})"}
        a.set_xticklabels([lab[g] for g in groups])
        a.set_title(f"{style.BATTERY[kind]}: daily price volatility tertiles (Jul–Dec, 61/61/62 d)", loc="left")
    h, l = ax[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=4, bbox_to_anchor=(0.5, -0.06))
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    style.save(fig, FIG / "fig5_rq4_volatility_groups")
    plt.close(fig)


def fig_rq4_scatter(R, T):
    fig, ax = plt.subplots(2, 2, figsize=(12, 8.2), sharex=True)
    th = T["rq4_thresholds"]
    for c, kind in enumerate(KINDS):
        ref = sel_rows(R, period="jul_dec", method="perfect_daily", battery=kind, variant="main")
        xr, yr = col(ref, "price_volatility"), col(ref, "daily_revenue")
        a = ax[0, c]
        a.scatter(xr, yr, s=10, color="#cfcfcf", lw=0, label=style.NAME["perfect_daily"], zorder=1)
        for j, m in enumerate(("baseline", "m1", "m2")):
            rows = sel_rows(R, period="jul_dec", method=m, battery=kind, variant="main")
            rho = next(x["spearman_revenue_vs_volatility"] for x in T["rq4_corr"] if x["battery"] == kind and x["method"] == m)
            a.scatter(col(rows, "price_volatility"), col(rows, "daily_revenue"), s=12, color=style.COLOR[m], lw=0.5,
                      edgecolor="white", alpha=0.8, label=f"{style.NAME[m]} (Spearman ρ = {rho:.2f})", zorder=2 + j)
            b = ax[1, c]
            gap = yr - col(rows, "daily_revenue")
            rg = next(x["spearman_gap_to_perfect_vs_volatility"] for x in T["rq4_corr"] if x["battery"] == kind and x["method"] == m)
            b.scatter(col(rows, "price_volatility"), gap, s=12, color=style.COLOR[m], lw=0.5, edgecolor="white", alpha=0.8,
                      label=f"{style.NAME[m]} (Spearman ρ = {rg:.2f})", zorder=2 + j)
        a.set_ylabel("daily revenue ($)")
        a.set_title(f"{style.BATTERY[kind]}: daily revenue vs volatility (184 days, Jul–Dec)", loc="left")
        b = ax[1, c]
        b.set_ylabel("shortfall vs perfect daily forecast ($/day)")
        b.set_title(f"{style.BATTERY[kind]}: revenue lost to forecast error vs volatility", loc="left")
        b.set_xlabel("daily price volatility σ of the 24 true prices ($/MWh, log scale)")
        for a_ in (a, b):
            for q in (th["q1"], th["q2"]):
                a_.axvline(q, color="#999999", lw=0.8, ls="--")
            a_.axhline(0, color="#999999", lw=0.8)
            a_.set_xscale("log")
            a_.legend(fontsize=7, loc="upper left", markerscale=1.5)
    fig.tight_layout()
    style.save(fig, FIG / "fig6_rq4_volatility_scatter")
    plt.close(fig)


# ======================================================================= results markdown
def write_results_md(T, ver, chosen_tv, grid_rows, sel, note_log):
    N = style.NAME
    money, pct = "{:,.0f}", "{:.1f}"
    L = ["# RQ1–RQ4 analysis results (generated by analysis/run_analysis.py)", "",
         "All numbers below come from `analysis/results/daily_records.csv`. Main period = Jul 1 – Dec 31 2024 "
         "(184 days, one continuous run per method and battery, start 5 MWh, energy carried over, no reset). "
         "Validation = Jul–Oct (123 d), test = Nov–Dec (61 d). Perfect daily forecast = each day planned with that "
         "day's true prices (reference, not a method). Window oracle = all 184 days of true prices known in advance.", "",
         f"Verification: {ver['summary']}; infeasible day-records: {ver['infeasible_day_records']}; "
         f"max violation {ver['max_violation']:.1e} MWh. Continuous Jul–Dec totals differ from the earlier fold-wise "
         "totals (battery reset to 5 MWh on Sep 1 and Nov 1) by: " + ", ".join(
             f"{k} {v['chained_minus_fold_separate']:+.1f} $" for k, v in ver.items() if isinstance(v, dict)) + ".", ""]
    # RQ1
    L += ["## RQ1 — season", "", "Season price statistics (true prices, per day, then averaged):", ""]
    L += md_table([dict(r, period={"jul_dec": "Jul–Dec", "full_year_training_free": "full year"}[r["period"]]) for r in T["season_prices"]],
                  [("period", "period"), ("season", "season"), ("months", "months"), ("days", "n_days"),
                   ("mean price $/MWh", "price_mean"), ("mean σ", "price_volatility"), ("mean spread", "price_spread"),
                   ("neg. price h/day", "negative_price_hours_per_day")],
                  {"price_mean": "{:.1f}", "price_volatility": "{:.1f}", "price_spread": "{:.1f}",
                   "negative_price_hours_per_day": "{:.2f}"})
    for kind in KINDS:
        L += ["", f"Out-of-sample Jul–Dec, {kind}: average daily revenue $/day (± daily SD), capture = % of perfect daily forecast:", ""]
        rows = [r for r in T["rq1"] if r["battery"] == kind]
        seasons = [s for s in SEASONS if any(r["season"] == s for r in rows)]
        out = []
        for m in MAIN_METHODS + ["perfect_daily", "window_oracle"]:
            d = dict(method=N[m])
            for s in seasons:
                r = next(x for x in rows if x["season"] == s and x["method"] == m)
                d[s] = f"{r['avg_daily']:,.0f} ± {r['sd_daily']:,.0f} ({r['capture_vs_perfect_daily_pct']:.1f}%)"
            out.append(d)
        nd = {s: next(x["n_days"] for x in rows if x["season"] == s) for s in seasons}
        L += md_table(out, [("method", "method")] + [(f"{s} ({nd[s]} d)", s) for s in seasons])
        L += ["", f"Full year, training-free rules, {kind}:", ""]
        rows = [r for r in T["rq1_supp"] if r["battery"] == kind]
        out = []
        for m in ("baseline", "mean7", "perfect_daily"):
            d = dict(method=N[m])
            for s in SEASONS:
                r = next(x for x in rows if x["season"] == s and x["method"] == m)
                d[s] = f"{r['avg_daily']:,.0f} ± {r['sd_daily']:,.0f} ({r['capture_vs_perfect_daily_pct']:.1f}%)"
            out.append(d)
        nd = {s: next(x["n_days"] for x in rows if x["season"] == s) for s in SEASONS}
        L += md_table(out, [("method", "method")] + [(f"{s} ({nd[s]} d)", s) for s in SEASONS])
    # RQ2
    L += ["", "## RQ2 — battery efficiency (Jul–Dec, 184 d, terminal value none)", ""]
    L += md_table([dict(r, method=N[r["method"]]) for r in T["rq2"]],
                  [("method", "method"), ("lossless $", "lossless_total"), ("lossy $", "lossy_total"),
                   ("reduction $", "reduction_abs"), ("reduction %", "reduction_pct"),
                   ("lossless $/day", "lossless_avg_daily"), ("lossy $/day", "lossy_avg_daily")],
                  {"lossless_total": money, "lossy_total": money, "reduction_abs": money, "reduction_pct": "{:.2f}",
                   "lossless_avg_daily": money, "lossy_avg_daily": money})
    L += ["", "Energy (grid side; throughput = Σ|p|; equivalent full cycles = discharged MWh / 5 MWh):", ""]
    L += md_table([dict(r, method=N[r["method"]]) for r in T["rq2"]],
                  [("method", "method"), ("charge MWh LL", "lossless_charging_mwh"), ("charge MWh LY", "lossy_charging_mwh"),
                   ("discharge MWh LL", "lossless_discharging_mwh"), ("discharge MWh LY", "lossy_discharging_mwh"),
                   ("throughput LL", "lossless_throughput_mwh"), ("throughput LY", "lossy_throughput_mwh"),
                   ("cycles LL", "lossless_equiv_full_cycles"), ("cycles LY", "lossy_equiv_full_cycles"),
                   ("active h/day LL", "lossless_active_hours_per_day"), ("active h/day LY", "lossy_active_hours_per_day"),
                   ("buy $/MWh LL", "lossless_avg_buy_price"), ("buy $/MWh LY", "lossy_avg_buy_price"),
                   ("sell $/MWh LL", "lossless_avg_sell_price"), ("sell $/MWh LY", "lossy_avg_sell_price")],
                  {k: "{:,.0f}" for k in ("lossless_charging_mwh", "lossy_charging_mwh", "lossless_discharging_mwh",
                                          "lossy_discharging_mwh", "lossless_throughput_mwh", "lossy_throughput_mwh")}
                  | {k: "{:.1f}" for k in ("lossless_equiv_full_cycles", "lossy_equiv_full_cycles", "lossless_active_hours_per_day",
                                           "lossy_active_hours_per_day", "lossless_avg_buy_price", "lossy_avg_buy_price",
                                           "lossless_avg_sell_price", "lossy_avg_sell_price")})
    L += ["", "Which predictors differ between the two batteries: baseline, 7-day mean, Ridge and M1 give identical "
          "forecasts for both batteries (only the battery model differs). SPO+ is trained per battery (its loss uses "
          "the battery's own optimizer) and the M2 blend weights were chosen per battery "
          f"(lossless {sel['lossless']['predictor_config']['weights']}, lossy {sel['lossy']['predictor_config']['weights']}). "
          "Controlled swap of the blend forecasts:", ""]
    L += md_table(T["rq2_controlled"], [("battery", "battery"), ("forecasts", "model"), ("total $", "total"),
                                        ("own-battery model $", "own_model_total"), ("difference $", "diff")],
                  {"total": money, "own_model_total": money, "diff": "{:+,.0f}"})
    # RQ3
    L += ["", "## RQ3 — cross-day planning (Jul–Dec continuous run; energy always carried over)", "",
          "today only = terminal value 0 (leftover energy has no value in the day's plan). Cross-day = Method 1 terminal-value "
          "mechanisms: 48-h lookahead (day 2 uses today's forecast as a proxy for tomorrow) and fixed / adaptive values; "
          "'best on validation' = highest Jul–Oct revenue among the 15 cross-day variants "
          "(full grid in rq3_terminal_value_grid.csv). Improvement = vs today-only for the same forecasts.", ""]
    L += md_table([dict(r, method=N[r["method"]]) for r in T["rq3"]],
                  [("battery", "battery"), ("forecasts", "method"), ("planning", "planning"), ("total $", "total"),
                   ("validation $", "validation"), ("test $", "test"), ("Δ total $", "improvement_total"),
                   ("Δ validation $", "improvement_validation"), ("Δ test $", "improvement_test"), ("Δ %", "improvement_pct"),
                   ("days +/−", "days"), ("mean end SOC MWh", "mean_final_soc"), ("% days end SOC > 0.5", "pct_days_final_soc_above_0_5")],
                  {"total": money, "validation": money, "test": money, "improvement_total": "{:+,.0f}",
                   "improvement_validation": "{:+,.0f}", "improvement_test": "{:+,.0f}", "improvement_pct": "{:+.2f}",
                   "mean_final_soc": "{:.2f}", "pct_days_final_soc_above_0_5": "{:.0f}"})
    case = json.loads((OUT / "rq3_case_selection.json").read_text())
    L += ["", f"Case-study selection (fig4): {case}", ""]
    # RQ4
    th = T["rq4_thresholds"]
    L += ["## RQ4 — price volatility (Jul–Dec)", "",
          f"Volatility σ = std of the day's 24 true prices; tertile thresholds over the 184 days: {th['q1']:.2f} and "
          f"{th['q2']:.2f} $/MWh (same days and thresholds for every method and both batteries; used only after the fact).", ""]
    for kind in KINDS:
        rows = [r for r in T["rq4"] if r["battery"] == kind]
        out = []
        for m in MAIN_METHODS + ["perfect_daily"]:
            d = dict(method=N[m])
            for g in ("Low", "Medium", "High"):
                r = next(x for x in rows if x["volatility_group"] == g and x["method"] == m)
                d[g] = (f"{r['avg_daily']:,.0f} ± {r['sd_daily']:,.0f}; {r['capture_vs_perfect_daily_pct']:.1f}%; "
                        f"neg {r['pct_negative_days']:.0f}%")
            out.append(d)
        info = {g: next(x for x in rows if x["volatility_group"] == g and x["method"] == "perfect_daily") for g in ("Low", "Medium", "High")}
        L += [f"{kind}: avg $/day ± SD; capture vs perfect daily; % negative-revenue days", ""]
        L += md_table(out, [("method", "method")] + [(f"{g} ({info[g]['n_days']} d, mean σ {info[g]['mean_volatility']:.1f}, "
                                                     f"mean spread {info[g]['mean_spread']:.0f})", g) for g in ("Low", "Medium", "High")])
        L.append("")
    L += ["Rank correlations over the 184 days:", ""]
    L += md_table([dict(r, method=N[r["method"]]) for r in T["rq4_corr"]],
                  [("battery", "battery"), ("method", "method"), ("Pearson(revenue, σ)", "pearson_revenue_vs_volatility"),
                   ("Spearman(revenue, σ)", "spearman_revenue_vs_volatility"),
                   ("Spearman(gap to perfect daily, σ)", "spearman_gap_to_perfect_vs_volatility")],
                  {"pearson_revenue_vs_volatility": "{:.2f}", "spearman_revenue_vs_volatility": "{:.2f}",
                   "spearman_gap_to_perfect_vs_volatility": "{:.2f}"})
    (OUT / "RESULTS.md").write_text("\n".join(L) + "\n")


if __name__ == "__main__":
    main()
