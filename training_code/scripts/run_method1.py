"""Method 1 (Traditional Predict-then-Optimize): train, validate, select, test.

    python scripts/run_method1.py [--config configs/method1.json] [--out results/method1/<id>]

Stages
  1. per fold: fit every predictor on that fold's training days only (expanding window),
     forecast the fold's evaluation days, record MAE / RMSE / MSE / ranking metrics
  2. revenue of every predictor through the same LP (lossless) / MILP (lossy) with the
     base terminal-value modes (none, lookahead) - local evaluator, continuous run per fold
  3. terminal-value grid (fixed, adaptive) for the top-k predictors per battery
  4. selection per battery = best total revenue over the *selection* folds only
  5. the test fold (Nov-Dec) is reported for everything, but never used to select
  6. perfect-foresight oracle per fold (reference only), figures and SUMMARY.md
"""
import argparse
import json
import sys
import time
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from src.battery.model import LOSSLESS, LOSSY
from src.data.loader import load_all
from src.evaluation.evaluator import forecast_metrics, oracle, run
from src.methods.traditional_pto.experiment import (cached_scheduler, resolve_fold, tv_name,
                                                    write_csv, write_json)
from src.models.predictors import PredictorConfig, fit_predictor, predict_day

KINDS = {"lossless": LOSSLESS, "lossy": LOSSY}


def log(msg, fh):
    line = f"[{time.strftime('%H:%M:%S')}] {msg}"
    print(line, flush=True)
    fh.write(line + "\n")
    fh.flush()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=str(ROOT / "configs" / "method1.json"))
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    cfg = json.loads(Path(args.config).read_text())
    out = Path(args.out) if args.out else ROOT / "results" / "method1" / time.strftime("%Y-%m-%d-%H%M")
    out.mkdir(parents=True, exist_ok=True)
    (out / "config.json").write_text(json.dumps(cfg, indent=2))
    logf = open(out / "run.log", "w")
    np.random.seed(cfg["seed"])

    data = load_all()
    folds = []
    for f in cfg["folds"]:
        tr, ev = resolve_fold(data, f)
        folds.append(dict(f, train=tr, days=ev))
        log(f"fold {f['name']} ({f['role']}): train {len(tr)} days, eval {len(ev)} days", logf)
    sel_folds = [f for f in folds if f["role"] == "selection"]
    test_folds = [f for f in folds if f["role"] == "test"]

    pcfgs = [PredictorConfig.from_dict(dict(p, seed=cfg["seed"])) for p in cfg["predictors"]]
    acfgs = [PredictorConfig.from_dict(dict(p, seed=cfg["seed"])) for p in cfg.get("ablations", [])]
    all_cfgs = pcfgs + acfgs

    # ---------------------------------------------------------------- stage 1: forecasts
    preds = defaultdict(dict)      # (name, fold) -> {day: prices}
    fc_rows = []
    train_logs = {}
    logdir = out / "training_logs"
    logdir.mkdir(exist_ok=True)
    for c in all_cfgs:
        for f in folds:
            t0 = time.perf_counter()
            model = fit_predictor(c, data, f["train"])
            fit_s = time.perf_counter() - t0
            P = np.stack([predict_day(model, data, i) for i in f["days"]])
            preds[(c.name, f["name"])] = dict(zip(f["days"], P))
            m = forecast_metrics(P, data.price[f["days"]])
            fc_rows.append(dict(predictor=c.name, fold=f["name"], role=f["role"],
                                ablation=c in acfgs, fit_s=fit_s, **m))
            tl = model.get("_train_log", {})
            if c.kind == "hgb" and "_sk_models" in model:
                # diagnostic only (never used for any choice): RMSE on the eval fold per boosting iteration
                from src.models.predictors import build_dataset
                Xe, ye = build_dataset(data, f["days"], c.layout, c.groups, c.target_mode)
                Xe = (Xe - model["x_mean"]) / model["x_scale"]
                ye2 = ye[:, None] if ye.ndim == 1 else ye
                staged = zip(*[mm.staged_predict(Xe) for mm in model["_sk_models"]])
                tl["curve"]["eval_fold_rmse_diagnostic"] = [
                    float(np.sqrt(np.mean((np.column_stack(st) - ye2) ** 2))) for st in staged]
            tl.update(fold=f["name"], role=f["role"], eval_days=len(f["days"]), eval_metrics=m)
            train_logs[(c.name, f["name"])] = tl
            write_json(logdir / f"{c.name}__{f['name']}.json", tl)
            extra = ""
            if "n_samples" in tl:
                extra = f" | n={tl['n_samples']} F={tl['n_features']} train-RMSE {tl['train_rmse_target']:.2f}"
            if c.kind == "mlp":
                cv = tl["curve"]
                extra += (f" | epochs {cv['epochs_run']} best {cv['best_epoch']} "
                          f"holdout-RMSE {cv['best_holdout_rmse']:.2f} (chronological hold-out {tl['holdout_days']} d)")
            log(f"{c.name:28s} {f['name']:12s} RMSE {m['RMSE']:7.2f} MAE {m['MAE']:6.2f} "
                f"rho {m['spearman']:.3f} fit {fit_s:5.1f}s{extra}", logf)
    write_csv(out / "forecast_metrics.csv", fc_rows)

    # ------------------------------------------------------------ oracle per fold
    oracle_total = {}
    for kind, spec in KINDS.items():
        for f in folds:
            tot, daily, _ = oracle(data, f["days"], spec)
            oracle_total[(kind, f["name"])] = (tot, daily)
    log("oracle: " + ", ".join(f"{k}/{fn} {v[0]:.0f}" for (k, fn), v in oracle_total.items()), logf)

    # -------------------------------------------------- stage 2/3: revenue experiments
    rev_rows = []
    results = {}                    # (kind, predictor, tvname, fold) -> RunResult

    def evaluate(kind, c, tv):
        spec = KINDS[kind]
        for f in folds:
            sched = cached_scheduler(preds[(c.name, f["name"])], f["days"], data, spec, tv)
            r = run(sched, data, f["days"], spec, kind)
            results[(kind, c.name, tv_name(tv), f["name"])] = r
            s = r.summary()
            ot = oracle_total[(kind, f["name"])][0]
            rev_rows.append(dict(kind=kind, predictor=c.name, tv=tv_name(tv), fold=f["name"],
                                 role=f["role"], ablation=c in acfgs, oracle=ot,
                                 oracle_capture=s["total_revenue"] / ot, **s))

    def sel_total(kind, name, tvn):
        return sum(results[(kind, name, tvn, f["name"])].total for f in sel_folds)

    for kind in KINDS:
        for c in all_cfgs:
            for tv in cfg["terminal_value"]["base"]:
                evaluate(kind, c, tv)
        log(f"{kind}: base terminal-value modes done", logf)

    tvcfg = cfg["terminal_value"]
    grid = [{"mode": "fixed", "value": float(v)} for v in tvcfg["grid_fixed"]]
    grid += [{"mode": "adaptive", "reference": ref, "kappa": float(k)}
             for ref in tvcfg["references"] for k in tvcfg["grid_kappa"]]
    tv_candidates = {}
    for kind in KINDS:
        ranked = sorted(pcfgs, key=lambda c: -max(sel_total(kind, c.name, tv_name(t))
                                                  for t in tvcfg["base"]))
        top = ranked[:tvcfg["top_k_predictors"]]
        if not any(c.name == "persist_yesterday" for c in top):
            top.append(next(c for c in pcfgs if c.name == "persist_yesterday"))
        tv_candidates[kind] = [c.name for c in top]
        log(f"{kind}: terminal-value grid on {tv_candidates[kind]}", logf)
        for c in top:
            for tv in grid:
                evaluate(kind, c, tv)
    write_csv(out / "revenue_runs.csv", rev_rows)

    # ------------------------------------------------------------- stage 4: selection
    selection = {}
    all_tvs = tvcfg["base"] + grid
    for kind in KINDS:
        best = None
        for c in pcfgs:
            for tv in all_tvs:
                key = (kind, c.name, tv_name(tv), sel_folds[0]["name"])
                if key not in results:
                    continue
                tot = sel_total(kind, c.name, tv_name(tv))
                if best is None or tot > best[0]:
                    best = (tot, c, tv)
        tot, c, tv = best
        # parsimony: simplest terminal-value rule within the tie tolerance for this predictor
        order = {"none": 0, "lookahead": 1, "fixed": 2, "adaptive": 3}
        tol = tvcfg.get("tie_tolerance", 0.0) * abs(tot)
        near = [t for t in all_tvs if (kind, c.name, tv_name(t), sel_folds[0]["name"]) in results
                and sel_total(kind, c.name, tv_name(t)) >= tot - tol]
        best_tv_name = tv_name(tv)
        tv = min(near, key=lambda t: (order[t["mode"]], -sel_total(kind, c.name, tv_name(t))))
        tot_best_any = tot
        tot = sel_total(kind, c.name, tv_name(tv))
        test_tot =sum(results[(kind, c.name, tv_name(tv), f["name"])].total for f in test_folds)
        base_test = sum(results[(kind, "persist_yesterday", "none", f["name"])].total for f in test_folds)
        selection[kind] = {"predictor": c.name, "predictor_config": c.__dict__, "terminal_value": tv,
                           "selection_revenue": tot, "test_revenue": test_tot,
                           "best_tv_before_tie_rule": best_tv_name,
                           "best_selection_revenue_before_tie_rule": tot_best_any,
                           "test_revenue_persist_yesterday_none": base_test,
                           "test_oracle": sum(oracle_total[(kind, f["name"])][0] for f in test_folds)}
        log(f"SELECTED {kind}: {c.name} + {tv_name(tv)}  selection ${tot:,.0f}  test ${test_tot:,.0f} "
            f"(persistence/none test ${base_test:,.0f})", logf)
    write_json(out / "selection.json", selection)

    # ------------------------------------- paired block bootstrap (is a difference real?)
    rng = np.random.default_rng(cfg["seed"])

    def daily(kind, name, tvn, fl):
        return np.concatenate([results[(kind, name, tvn, f["name"])].daily_revenue for f in fl])

    def block_boot(diff, block=7, n=2000):
        nb = int(np.ceil(len(diff) / block))
        starts = rng.integers(0, len(diff) - block + 1, size=(n, nb))
        means = np.array([np.concatenate([diff[s:s + block] for s in row])[:len(diff)].mean() for row in starts])
        return np.percentile(means, [2.5, 97.5])

    boot_rows = []
    for kind in KINDS:
        base = ("persist_yesterday", "none")
        # one row per predictor (terminal value 'none'), top 10 by selection revenue, plus the selection
        cands = sorted([(c.name, "none") for c in pcfgs], key=lambda pt: -sel_total(kind, *pt))[:10]
        s = selection[kind]
        cands.insert(0, (s["predictor"], tv_name(s["terminal_value"])))
        for name, tvn in dict.fromkeys(cands):
            for label, fl in (("selection", sel_folds), ("test", test_folds)):
                diff = daily(kind, name, tvn, fl) - daily(kind, *base, fl)
                lo, hi = block_boot(diff)
                boot_rows.append(dict(kind=kind, predictor=name, tv=tvn, folds=label, days=len(diff),
                                      total_diff_vs_persist_yesterday=float(diff.sum()),
                                      mean_daily_diff=float(diff.mean()), ci95_lo=float(lo), ci95_hi=float(hi),
                                      significant=bool(lo > 0 or hi < 0)))
    write_csv(out / "paired_bootstrap_vs_persist_yesterday.csv", boot_rows)

    # ------------------------------------------- performance under market conditions
    cond_rows = []
    for kind in KINDS:
        s = selection[kind]
        for f in folds:
            r = results[(kind, s["predictor"], tv_name(s["terminal_value"]), f["name"])]
            b = results[(kind, "persist_yesterday", "none", f["name"])]
            od = oracle_total[(kind, f["name"])][1]
            P = data.price[f["days"]]
            spread = P.max(1) - P.min(1)
            groups = {"all": np.ones(len(P), bool), "has_negative_price": (P < 0).any(1),
                      "no_negative_price": ~(P < 0).any(1)}
            q1, q2 = np.percentile(spread, [33.3, 66.7])
            groups.update({"spread_low": spread <= q1, "spread_mid": (spread > q1) & (spread <= q2),
                           "spread_high": spread > q2, "weekend": np.isin(data.weekday[f["days"]], (1, 7))})
            for g, mask in groups.items():
                if mask.any():
                    cond_rows.append(dict(kind=kind, fold=f["name"], condition=g, days=int(mask.sum()),
                                          selected=float(r.daily_revenue[mask].sum()),
                                          persist_yesterday=float(b.daily_revenue[mask].sum()),
                                          oracle=float(od[mask].sum()),
                                          capture=float(r.daily_revenue[mask].sum() / od[mask].sum())))
    write_csv(out / "market_conditions.csv", cond_rows)

    # ------------------------------------------- E3: lossy solver exactness and runtime
    solver_rows, fgap = [], []
    se = cfg.get("solver_experiment")
    if se:
        kind = se["kind"]
        spec = KINDS[kind]
        s = selection[kind]
        for mode in se["modes"]:
            for f in folds:
                times = []
                sched = cached_scheduler(preds[(s["predictor"], f["name"])], f["days"], data, spec,
                                         s["terminal_value"], mode=mode, solve_times=times)
                r = run(sched, data, f["days"], spec, kind)
                Pf = np.stack([preds[(s["predictor"], f["name"])][i] for i in f["days"]])
                solver_rows.append(dict(kind=kind, mode=mode, fold=f["name"], role=f["role"],
                                        total_revenue=r.total, feasibility_rate=r.feasible_days / len(f["days"]),
                                        max_violation=r.max_violation, run_s=r.runtime,
                                        mean_solve_ms=1e3 * float(np.mean(times)),
                                        max_solve_ms=1e3 * float(np.max(times)),
                                        days_with_negative_forecast=int((Pf < 0).any(1).sum()),
                                        oracle=oracle_total[(kind, f["name"])][0]))
                log(f"E3 {kind} mode={mode:5s} {f['name']:12s} revenue {r.total:10,.0f} "
                    f"mean solve {1e3 * np.mean(times):.2f} ms", logf)
        write_csv(out / "solver_exactness.csv", solver_rows)
        # E3b: formulation gap only - perfect-information daily solves on every supplied day,
        # true prices, chained state; month by month. No scheduler / forecast involved.
        from src.battery.model import repair as _repair, simulate as _sim
        from src.optimization.solvers import solve as _solve
        all_days = list(range(7, data.n_days))
        fgap = []
        for mode in se["modes"]:
            e, rev, t_all = 5.0, np.zeros(len(all_days)), []
            for k, i in enumerate(all_days):
                t0 = time.perf_counter()
                p_ = _solve(data.price[i], e, spec, 0.0, mode=mode)
                t_all.append(time.perf_counter() - t0)
                p_ = _repair(p_, e, spec)
                rev[k] = -float(data.price[i] @ p_)
                e = float(_sim(p_, e, spec)[-1])
            months = data.month[all_days]
            for mth in range(1, 13):
                mk = months == mth
                fgap.append(dict(mode=mode, month=mth, days=int(mk.sum()), revenue=float(rev[mk].sum()),
                                 negative_price_hours=int((data.price[np.array(all_days)[mk]] < 0).sum()),
                                 mean_solve_ms=1e3 * float(np.mean(np.array(t_all)[mk]))))
            log(f"E3b perfect-information daily solves mode={mode:5s} year revenue {rev.sum():10,.0f} "
                f"mean solve {1e3 * np.mean(t_all):.2f} ms", logf)
        write_csv(out / "solver_formulation_gap_by_month.csv", fgap)

    # --------------------------------------------------------- tables for the summary
    def table(kind, names, tvs):
        rows = []
        for n in names:
            for tvn in tvs:
                if (kind, n, tvn, folds[0]["name"]) not in results:
                    continue
                row = {"predictor": n, "tv": tvn}
                for f in folds:
                    row[f["name"]] = results[(kind, n, tvn, f["name"])].total
                row["selection_total"] = sel_total(kind, n, tvn)
                rows.append(row)
        return sorted(rows, key=lambda r: -r["selection_total"])

    fc_sel = defaultdict(list)
    for r in fc_rows:
        if r["role"] == "selection":
            fc_sel[r["predictor"]].append(r)
    fc_summary = [{"predictor": n, **{k: float(np.mean([r[k] for r in rs])) for k in
                                      ("MAE", "RMSE", "MSE", "spearman", "top4_overlap", "bottom4_overlap",
                                       "peak_hour_hit_pm1", "valley_hour_hit_pm1", "fit_s")}}
                  for n, rs in fc_sel.items()]
    write_csv(out / "forecast_metrics_selection_mean.csv", fc_summary)

    lines = ["# Method 1 - Traditional PTO: experiment summary", "",
             f"Config: `{Path(args.config).name}`, seed {cfg['seed']}. All numbers produced by this run.",
             "Folds (expanding window, chronological): " +
             "; ".join(f"{f['name']} [{f['role']}] train {len(f['train'])} d / eval {len(f['days'])} d"
                       for f in folds), "",
             "Selection uses only the selection folds; the test fold is reported, never used to choose.", ""]
    for kind in KINDS:
        s = selection[kind]
        lines += [f"## {kind}", "",
                  f"Selected: **{s['predictor']} + {tv_name(s['terminal_value'])}**; selection-fold revenue "
                  f"${s['selection_revenue']:,.0f}; test-fold revenue ${s['test_revenue']:,.0f} "
                  f"(persistence + daily-only: ${s['test_revenue_persist_yesterday_none']:,.0f}; oracle "
                  f"${s['test_oracle']:,.0f}). Best terminal value before the tie rule: "
                  f"{s['best_tv_before_tie_rule']} (${s['best_selection_revenue_before_tie_rule']:,.0f}).", "",
                  "Oracle per fold: " + ", ".join(f"{f['name']} ${oracle_total[(kind, f['name'])][0]:,.0f}"
                                                  for f in folds), "",
                  "### Predictors (terminal value: none / lookahead)", "",
                  "| predictor | tv | " + " | ".join(f["name"] for f in folds) + " | selection total |",
                  "|---|---|" + "---|" * (len(folds) + 1)]
        for r in table(kind, [c.name for c in all_cfgs], ["none", "lookahead"]):
            lines.append(f"| {r['predictor']} | {r['tv']} | " +
                         " | ".join(f"{r[f['name']]:,.0f}" for f in folds) + f" | {r['selection_total']:,.0f} |")
        lines += ["", "### Terminal value (top predictors, best 12 rows)", "",
                  "| predictor | tv | " + " | ".join(f["name"] for f in folds) + " | selection total |",
                  "|---|---|" + "---|" * (len(folds) + 1)]
        for r in table(kind, tv_candidates[kind], [tv_name(t) for t in all_tvs])[:12]:
            lines.append(f"| {r['predictor']} | {r['tv']} | " +
                         " | ".join(f"{r[f['name']]:,.0f}" for f in folds) + f" | {r['selection_total']:,.0f} |")
        lines.append("")
    lines += ["## Paired block bootstrap vs persistence(yesterday)+none (7-day blocks, 95% CI of mean daily diff)", "",
              "| battery | predictor | tv | folds | total diff $ | mean $/day | CI95 | significant |",
              "|---|---|---|---|---|---|---|---|"]
    for r in boot_rows:
        lines.append(f"| {r['kind']} | {r['predictor']} | {r['tv']} | {r['folds']} | "
                     f"{r['total_diff_vs_persist_yesterday']:,.0f} | {r['mean_daily_diff']:.2f} | "
                     f"[{r['ci95_lo']:.2f}, {r['ci95_hi']:.2f}] | {r['significant']} |")
    lines += ["", "## Market conditions (selected policy, per fold)", "",
              "| battery | fold | condition | days | selected $ | persistence $ | oracle $ | capture |",
              "|---|---|---|---|---|---|---|---|"]
    for r in cond_rows:
        lines.append(f"| {r['kind']} | {r['fold']} | {r['condition']} | {r['days']} | {r['selected']:,.0f} | "
                     f"{r['persist_yesterday']:,.0f} | {r['oracle']:,.0f} | {r['capture']:.3f} |")
    if solver_rows:
        lines += ["", "## E3: lossy solver formulation (selected predictor)", "",
                  "| mode | fold | revenue $ | feasible | mean solve ms | max solve ms | days w/ negative forecast |",
                  "|---|---|---|---|---|---|---|"]
        for r in solver_rows:
            lines.append(f"| {r['mode']} | {r['fold']} | {r['total_revenue']:,.0f} | {r['feasibility_rate']:.2f} | "
                         f"{r['mean_solve_ms']:.2f} | {r['max_solve_ms']:.2f} | {r['days_with_negative_forecast']} |")
    if solver_rows:
        lines += ["", "### E3b: formulation gap with true prices (daily perfect-information solves, all 366 days)", "",
                  "| month | negative-price hours | " + " | ".join(f"{m} $" for m in se["modes"]) + " |",
                  "|---|---|" + "---|" * len(se["modes"])]
        for mth in range(1, 13):
            rr = {r["mode"]: r for r in fgap if r["month"] == mth}
            lines.append(f"| {mth} | {rr[se['modes'][0]]['negative_price_hours']} | " +
                         " | ".join(f"{rr[m]['revenue']:,.0f}" for m in se["modes"]) + " |")
        lines.append("| year | | " + " | ".join(f"{sum(r['revenue'] for r in fgap if r['mode'] == m):,.0f}"
                                               for m in se["modes"]) + " |")
    lines += ["", "## Training process (per fold; full curves in training_logs/*.json, figures training_curves_*.png)", "",
              "| predictor | fold | train days | samples | features | train RMSE | fit s | notes |",
              "|---|---|---|---|---|---|---|---|"]
    for (n, fn), tl in train_logs.items():
        note = ""
        if "curve" in tl and "best_epoch" in tl["curve"]:
            note = f"MLP epochs {tl['curve']['epochs_run']}, best {tl['curve']['best_epoch']}, hold-out RMSE {tl['curve']['best_holdout_rmse']:.2f}"
        elif "curve" in tl:
            note = f"HGB {len(tl['curve']['iteration'])} iterations"
        elif tl.get("kind") == "ensemble":
            note = "mean of members (members fit as listed)"
        lines.append(f"| {n} | {fn} | {tl.get('train_days', '')} | {tl.get('n_samples', '-')} | {tl.get('n_features', '-')} | "
                     f"{tl['train_rmse_target']:.2f} | {tl.get('fit_s', 0):.1f} | {note} |" if 'train_rmse_target' in tl else
                     f"| {n} | {fn} | {tl.get('train_days', '')} | - | - | - | {tl.get('fit_s', 0):.1f} | {note or tl.get('note', '')} |")
    lines += ["", "## Forecast accuracy (mean over selection folds)", "",
              "| predictor | MAE | RMSE | Spearman | top-4 overlap | bottom-4 overlap | peak +-1h | valley +-1h |",
              "|---|---|---|---|---|---|---|---|"]
    for r in sorted(fc_summary, key=lambda r: r["RMSE"]):
        lines.append(f"| {r['predictor']} | {r['MAE']:.2f} | {r['RMSE']:.2f} | {r['spearman']:.3f} | "
                     f"{r['top4_overlap']:.2f} | {r['bottom4_overlap']:.2f} | {r['peak_hour_hit_pm1']:.2f} | "
                     f"{r['valley_hour_hit_pm1']:.2f} |")
    (out / "SUMMARY.md").write_text("\n".join(lines) + "\n")

    # ------------------------------------------------------------------ figures
    make_figures(out, data, folds, sel_folds, test_folds, results, selection, oracle_total,
                 fc_summary, pcfgs, acfgs, tv_candidates, all_tvs, sel_total)
    plot_training_curves(out, train_logs, folds)
    log(f"done -> {out}", logf)


def make_figures(out, data, folds, sel_folds, test_folds, results, selection, oracle_total,
                 fc_summary, pcfgs, acfgs, tv_candidates, all_tvs, sel_total):
    rmse = {r["predictor"]: r["RMSE"] for r in fc_summary}
    fig, ax = plt.subplots(1, 2, figsize=(13, 5))
    for k, (kind, a) in enumerate(zip(KINDS, ax)):
        names = [c.name for c in pcfgs + acfgs]
        x = [rmse[n] for n in names]
        y = [sel_total(kind, n, "none") for n in names]
        a.scatter(x, y)
        for n, xi, yi in zip(names, x, y):
            a.annotate(n, (xi, yi), fontsize=6)
        a.set(title=f"{kind}: forecast RMSE vs realized revenue (selection folds, tv=none)",
              xlabel="RMSE ($/MWh)", ylabel="revenue ($)")
    fig.tight_layout()
    fig.savefig(out / "accuracy_vs_revenue.png", dpi=130)
    plt.close(fig)

    fig, ax = plt.subplots(1, 2, figsize=(14, 5))
    for kind, a in zip(KINDS, ax):
        names = tv_candidates[kind]
        tvs = ["none", "lookahead"] + [tv_name(t) for t in all_tvs if t["mode"] == "fixed"]
        for n in names:
            a.plot(range(len(tvs)), [sel_total(kind, n, t) for t in tvs], marker="o", label=n)
        a.set_xticks(range(len(tvs)))
        a.set_xticklabels(tvs, rotation=60, fontsize=7)
        a.set(title=f"{kind}: terminal-value mode (selection folds)", ylabel="revenue ($)")
        a.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(out / "terminal_value.png", dpi=130)
    plt.close(fig)

    for f in test_folds:
        fig, ax = plt.subplots(2, 2, figsize=(14, 9))
        for col, kind in enumerate(KINDS):
            s = selection[kind]
            r = results[(kind, s["predictor"], tv_name(s["terminal_value"]), f["name"])]
            b = results[(kind, "persist_yesterday", "none", f["name"])]
            od = oracle_total[(kind, f["name"])][1]
            a = ax[0, col]
            a.plot(np.cumsum(od), label="oracle (perfect foresight)", color="k", ls="--")
            a.plot(np.cumsum(r.daily_revenue), label=f"selected: {s['predictor']}+{tv_name(s['terminal_value'])}")
            a.plot(np.cumsum(b.daily_revenue), label="persistence + daily-only")
            a.set(title=f"{kind}: cumulative revenue, {f['name']}", xlabel="day", ylabel="$")
            a.legend(fontsize=8)
            a = ax[1, col]
            wk = slice(0, 7)
            a.step(np.arange(24 * 7), r.schedules[wk].ravel(), where="post", label="p (MWh)", lw=0.8)
            a.plot(np.arange(0, 24 * 7 + 1), np.r_[r.soc[wk, :-1].ravel(), r.soc[6, -1]], label="SoC (MWh)")
            a2 = a.twinx()
            a2.plot(np.arange(24 * 7), data.price[f["days"][:7]].ravel(), color="gray", lw=0.6, alpha=0.7)
            a2.set_ylabel("price $/MWh", color="gray")
            a.set(title=f"{kind}: first week of {f['name']} (selected policy)", xlabel="hour")
            a.legend(fontsize=8, loc="upper left")
        fig.tight_layout()
        fig.savefig(out / f"test_{f['name']}.png", dpi=130)
        plt.close(fig)

        fig, ax = plt.subplots(1, 2, figsize=(12, 4))
        for kind, a in zip(KINDS, ax):
            s = selection[kind]
            r = results[(kind, s["predictor"], tv_name(s["terminal_value"]), f["name"])]
            a.hist(r.daily_revenue, bins=30)
            a.set(title=f"{kind}: daily revenue distribution ({f['name']})", xlabel="$ / day")
        fig.tight_layout()
        fig.savefig(out / f"daily_revenue_{f['name']}.png", dpi=130)
        plt.close(fig)


def plot_training_curves(out, train_logs, folds):
    """MLP: train / chronological hold-out RMSE per epoch. HGB: train (and diagnostic eval) RMSE per iteration."""
    for family, key in (("mlp", "epoch"), ("hgb", "iteration")):
        items = [(n, fn, tl) for (n, fn), tl in train_logs.items()
                 if tl.get("kind") == family and "curve" in tl]
        if not items:
            continue
        names = sorted({n for n, _, _ in items})
        fig, ax = plt.subplots(len(names), len(folds), figsize=(5 * len(folds), 3.6 * len(names)), squeeze=False)
        for r, n in enumerate(names):
            for c, f in enumerate(folds):
                tl = train_logs.get((n, f["name"]))
                a = ax[r, c]
                if tl is None:
                    continue
                cv = tl["curve"]
                x = cv[key]
                a.plot(x, cv["train_rmse"], label="train RMSE")
                if family == "mlp":
                    a.plot(x, cv["holdout_rmse"], label=f"hold-out RMSE (last {tl['holdout_days']} train days)")
                    a.axvline(cv["best_epoch"], color="k", ls=":", label=f"best epoch {cv['best_epoch']}")
                    a2 = a.twinx()
                    a2.plot(x, cv["train_loss_sklearn"], color="gray", lw=0.7, alpha=0.6)
                    a2.set_yscale("log")
                    a2.set_ylabel("sklearn loss (gray, log)", fontsize=7)
                else:
                    a.plot(x, cv["eval_fold_rmse_diagnostic"], label="eval-fold RMSE (diagnostic only)")
                a.set(title=f"{n} | {f['name']} (train {tl['train_days']} d)", xlabel=key, ylabel="RMSE $/MWh")
                a.set_ylim(0, max(5.0, float(np.percentile(cv["train_rmse"] + cv.get("holdout_rmse", []), 95)) * 1.3)
                           if family == "mlp" else None)
                a.legend(fontsize=7)
        fig.tight_layout()
        fig.savefig(out / f"training_curves_{family}.png", dpi=130)
        plt.close(fig)


if __name__ == "__main__":
    main()
