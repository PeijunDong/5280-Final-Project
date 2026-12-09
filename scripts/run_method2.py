"""Method 2 experiments: SPO+ and combined losses, four schemes.

    python scripts/run_method2.py [--config configs/method2.json] [--out results/method2/<id>]

Scheme 1  prediction-level blend   mean7 / ridge / SPO+ predictions averaged with simplex weights
Scheme 2  staged training          MSE-trained start (ridge or mean7+ridge), SPO+ fine-tuning, anchor kappa
Scheme 3  decision-focused stacking members trained with their own losses (MSE, shape, PL, SPO+);
                                   simplex weights chosen on an inner chronological hold-out by revenue
Scheme 4  loss-level combination   one model on MSE/MSE0 + beta * SPO+/SPO0 (+ mu * PL/PL0)

Same folds / evaluator / battery as Method 1. Every learned choice inside a fold (epochs, kappa
"auto", mu "auto", stacking weights) uses only that fold's training days. "Best by selection"
uses the two selection folds; the Nov-Dec test fold is reported, never used to choose.
"""
import argparse
import itertools
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from src.battery.model import LOSSLESS, LOSSY
from src.data.loader import load_all
from src.evaluation.evaluator import block_bootstrap_ci, daily_true_price, forecast_metrics, oracle, run
from src.methods.traditional_pto.experiment import cached_scheduler, resolve_fold, write_csv, write_json
from src.models.linear_dfl import (InitFn, LinearModel, TrainConfig, average_models, build_tensor, fit_mean7_linear,
                                   fit_ridge, fit_scaler, fit_shape, train_dfl)

KINDS = {"lossless": LOSSLESS, "lossy": LOSSY}
CFG = None
_DATA = None
_TENS = {}


# ------------------------------------------------------------------ shared (workers + main)
def _init_globals(cfg):
    global CFG, _DATA
    CFG = cfg
    _DATA = load_all()


def fold_tensors(fold):
    if fold["name"] not in _TENS:
        tr, ev = resolve_fold(_DATA, fold)
        Ttr, Tev = build_tensor(_DATA, tr), build_tensor(_DATA, ev)
        n_hold = max(7, int(round(CFG["train_defaults"]["holdout_frac"] * len(tr))))
        _TENS[fold["name"]] = (Ttr, Tev, n_hold)
    return _TENS[fold["name"]]


def fit_task(task):
    """Worker: one SPO+/PL/combined-loss fit for one (battery, fold, config)."""
    fold = next(f for f in CFG["folds"] if f["name"] == task["fold"])
    Ttr, Tev, n_hold = fold_tensors(fold)
    cfg = TrainConfig(**{**CFG["train_defaults"], **task["train"], "seed": CFG["seed"]})
    t0 = time.perf_counter()
    m, inner, log = train_dfl(InitFn(task["init"], CFG["ridge_alpha"]), Ttr, cfg, KINDS[task["kind"]],
                              name=task["name"])
    n = len(Ttr.days)
    Tho = Ttr.sub(np.arange(n - n_hold, n))
    return {**task, "log": log, "eval_pred": m.predict(Tev), "holdout_pred": inner.predict(Tho),
            "holdout_days": Tho.days, "model": (m.w, m.b, m.x_mean, m.x_scale), "seconds": time.perf_counter() - t0}


def simplex(k, step):
    n = int(round(1 / step))
    for c in itertools.product(range(n + 1), repeat=k - 1):
        if sum(c) <= n:
            yield np.array(list(c) + [n - sum(c)], dtype=float) / n


def revenue_of(pred, days, kind):
    sched = cached_scheduler(dict(zip(days, pred)), days, _DATA, KINDS[kind], {"mode": "none"})
    return run(sched, _DATA, days, KINDS[kind], kind)


def weight_search_task(task):
    """Worker: evaluate every simplex weight vector of the given member predictions on `days`."""
    P = np.asarray(task["preds"])           # (k, n_days, 24)
    out = []
    for w in simplex(P.shape[0], task["step"]):
        r = revenue_of(np.tensordot(w, P, axes=1), task["days"], task["kind"])
        out.append((w.tolist(), r.total))
    return {**{k: v for k, v in task.items() if k != "preds"}, "results": out}


# ------------------------------------------------------------------ main
def log(msg, fh):
    line = f"[{time.strftime('%H:%M:%S')}] {msg}"
    print(line, flush=True)
    fh.write(line + "\n")
    fh.flush()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=str(ROOT / "configs" / "method2.json"))
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    cfg = json.loads(Path(args.config).read_text())
    out = Path(args.out) if args.out else ROOT / "results" / "method2" / time.strftime("%Y-%m-%d-%H%M")
    (out / "training_logs").mkdir(parents=True, exist_ok=True)
    (out / "config.json").write_text(json.dumps(cfg, indent=2))
    fh = open(out / "run.log", "w")
    _init_globals(cfg)
    data = _DATA
    folds = cfg["folds"]
    sel = [f["name"] for f in folds if f["role"] == "selection"]
    tst = [f["name"] for f in folds if f["role"] == "test"]
    days = {}
    for f in folds:
        Ttr, Tev, n_hold = fold_tensors(f)
        days[f["name"]] = Tev.days
        log(f"fold {f['name']} ({f['role']}): train {len(Ttr.days)} d (inner {len(Ttr.days) - n_hold} + "
            f"hold-out {n_hold}), eval {len(Tev.days)} d", fh)

    # ---------------------------------------------------------------- build fit tasks
    tasks = []
    e2, plc, e4 = cfg["exp2_staged_spo"], cfg["pl_member"], cfg["exp4_loss_combo"]
    for kind in KINDS:
        for f in folds:
            base = {"kind": kind, "fold": f["name"]}
            for init in e2["inits"]:
                for k in e2["kappas"]:
                    tasks.append({**base, "family": "exp2", "init": init, "kappa": k, "e0_mode": e2["e0_mode"],
                                  "name": f"spo|{init}|k{k:g}|{e2['e0_mode']}",
                                  "train": {"weights": {"spo": 1.0}, "kappa": k, "e0_mode": e2["e0_mode"]}})
            ab = e2["e0_ablation"]
            for k in ab["kappas"]:
                for mode in ab["modes"]:
                    tasks.append({**base, "family": "exp2_e0", "init": ab["init"], "kappa": k, "e0_mode": mode,
                                  "name": f"spo|{ab['init']}|k{k:g}|{mode}",
                                  "train": {"weights": {"spo": 1.0}, "kappa": k, "e0_mode": mode}})
            for mu in plc["mus"]:
                tasks.append({**base, "family": "pl", "init": "ridge", "mu": mu, "name": f"pl|mu{mu:g}",
                              "train": {"weights": {"mse": 1.0, "pl": mu}, "ridge_alpha": cfg["ridge_alpha"]}})
            for dn in e4["day_norm"]:
                for b in e4["betas"]:
                    tasks.append({**base, "family": "exp4", "init": "ridge", "beta": b, "mu": 0.0, "day_norm": dn,
                                  "name": f"combo|b{b:g}|mu0|dn{int(dn)}",
                                  "train": {"weights": {"mse": 1.0, "spo": b}, "ridge_alpha": cfg["ridge_alpha"],
                                            "day_norm": dn, "e0_mode": "mix"}})
            pv = e4["pl_variants"]
            for b in pv["betas"]:
                for mu in pv["mus"]:
                    tasks.append({**base, "family": "exp4", "init": "ridge", "beta": b, "mu": mu, "day_norm": False,
                                  "name": f"combo|b{b:g}|mu{mu:g}|dn0",
                                  "train": {"weights": {"mse": 1.0, "spo": b, "pl": mu},
                                            "ridge_alpha": cfg["ridge_alpha"], "e0_mode": "mix"}})
    # heaviest first (lossy, long folds) for load balance
    order = {"test_NovDec": 0, "val_SepOct": 1, "val_JulAug": 2}
    tasks.sort(key=lambda t: (t["kind"] != "lossy", order[t["fold"]]))
    log(f"{len(tasks)} fit tasks on {cfg['workers']} workers", fh)

    fits = {}
    t_start = time.perf_counter()
    with ProcessPoolExecutor(max_workers=cfg["workers"], initializer=_init_globals, initargs=(cfg,)) as ex:
        futs = [ex.submit(fit_task, t) for t in tasks]
        for n_done, fu in enumerate(as_completed(futs), 1):
            r = fu.result()
            fits[(r["kind"], r["fold"], r["name"])] = r
            lg = r["log"]
            write_json(out / "training_logs" / f"{r['kind']}__{r['fold']}__{r['name'].replace('|', '_')}.json", lg)
            log(f"[{n_done:3d}/{len(tasks)}] {r['kind']:8s} {r['fold']:12s} {r['name']:28s} best epoch "
                f"{lg['best_epoch']:2d}  hold-out regret {lg['initial_holdout_regret']:6.2f} -> "
                f"{lg['best_holdout_regret']:6.2f} $/day  ({r['seconds']:.0f}s, "
                f"{lg['phase1_curve']['oracle_calls']} oracle calls)", fh)
    log(f"all fits done in {time.perf_counter() - t_start:.0f}s", fh)

    # ---------------------------------------------------------------- closed-form members
    members = {}     # (kind, fold, member) -> (eval_pred, holdout_pred)
    for f in folds:
        Ttr, Tev, n_hold = fold_tensors(f)
        n = len(Ttr.days)
        Tin, Tho = Ttr.sub(np.arange(n - n_hold)), Ttr.sub(np.arange(n - n_hold, n))
        xm, xs = fit_scaler(Ttr)
        xmi, xsi = fit_scaler(Tin)
        ridge, ridge_in = fit_ridge(Ttr, cfg["ridge_alpha"], xm, xs), fit_ridge(Tin, cfg["ridge_alpha"], xmi, xsi)
        shape, shape_in = fit_shape(Ttr, cfg["shape_alpha"], xm, xs), fit_shape(Tin, cfg["shape_alpha"], xmi, xsi)
        for kind in KINDS:
            members[(kind, f["name"], "persist_yesterday")] = (_yesterday(data, Tev.days), None)
            members[(kind, f["name"], "mean7")] = (Tev.mean7, Tho.mean7)
            members[(kind, f["name"], "ridge")] = (ridge.predict(Tev), ridge_in.predict(Tho))
            members[(kind, f["name"], "shape")] = (shape.predict(Tev), shape_in.predict(Tho))
            members[(kind, f["name"], "ens_mean7_ridge")] = (0.5 * (Tev.mean7 + ridge.predict(Tev)), None)

    # "auto" choices on the inner hold-out (no validation data involved)
    auto = {}
    for kind in KINDS:
        for f in folds:
            def pick(pred):
                cands = [r for (k, fn, _), r in fits.items() if k == kind and fn == f["name"] and pred(r)]
                return min(cands, key=lambda r: r["log"]["best_holdout_regret"])
            auto[(kind, f["name"], "spo")] = pick(lambda r: r["family"] == "exp2" and r["init"] == "ridge")
            auto[(kind, f["name"], "spo_any_init")] = pick(lambda r: r["family"] == "exp2")
            auto[(kind, f["name"], "pl")] = pick(lambda r: r["family"] == "pl")
            auto[(kind, f["name"], "combo")] = pick(lambda r: r["family"] == "exp4")
            for m in ("spo", "pl"):
                r = auto[(kind, f["name"], m)]
                members[(kind, f["name"], m)] = (r["eval_pred"], r["holdout_pred"])
    write_json(out / "auto_choices.json", {f"{k}|{fn}|{m}": r["name"] for (k, fn, m), r in auto.items()})

    # ---------------------------------------------------------------- evaluation helpers
    truth = {(k, f["name"]): daily_true_price(data, days[f["name"]], spec)[0] for k, spec in KINDS.items() for f in folds}
    worac = {(k, f["name"]): oracle(data, days[f["name"]], spec)[0] for k, spec in KINDS.items() for f in folds}
    R = {}                      # (variant, kind, fold) -> RunResult
    FM = {}                     # (variant, fold) -> forecast metrics (battery independent unless noted)

    def evaluate(variant, kind, fname, pred):
        r = revenue_of(pred, days[fname], kind)
        R[(variant, kind, fname)] = r
        if (variant, kind, fname) not in FM:
            FM[(variant, kind, fname)] = forecast_metrics(pred, data.price[days[fname]])
        return r

    def S(variant, kind, which=None):
        fl = sel if which in (None, "sel") else tst
        return sum(R[(variant, kind, fn)].total for fn in fl)

    for kind in KINDS:
        for f in folds:
            for m in ("persist_yesterday", "mean7", "ridge", "shape", "ens_mean7_ridge", "pl", "spo"):
                evaluate(f"member|{m}", kind, f["name"], members[(kind, f["name"], m)][0])
            for (k, fn, name), r in fits.items():
                if k == kind and fn == f["name"]:
                    evaluate(f"fit|{name}", kind, fn, r["eval_pred"])
            evaluate("auto|spo_any_init", kind, f["name"], auto[(kind, f["name"], "spo_any_init")]["eval_pred"])
            evaluate("auto|combo", kind, f["name"], auto[(kind, f["name"], "combo")]["eval_pred"])
    log("members and all fitted variants evaluated", fh)

    # ---------------------------------------------------------------- scheme 1: blends
    e1 = cfg["exp1_blend"]
    blend_rows, simplex_rows = [], []
    wtasks = []
    for kind in KINDS:
        for f in folds:
            P = np.stack([members[(kind, f["name"], m)][0] for m in ("mean7", "ridge", "spo")])
            for s in e1["spo_share"]:
                w = np.array([(1 - s) / 2, (1 - s) / 2, s])
                evaluate(f"blend|spo{s:.2f}", kind, f["name"], np.tensordot(w, P, axes=1))
            wtasks.append({"kind": kind, "fold": f["name"], "exp": "exp1", "set": "mean7_ridge_spo",
                           "preds": P, "days": days[f["name"]], "step": e1["simplex_step"]})
    # ---------------------------------------------------------------- scheme 3: stacking (inner hold-out)
    e3 = cfg["exp3_stacking"]
    for kind in KINDS:
        for f in folds:
            hd = auto[(kind, f["name"], "spo")]["holdout_days"]
            for sname, mem in e3["member_sets"].items():
                P = np.stack([members[(kind, f["name"], m)][1] for m in mem])
                wtasks.append({"kind": kind, "fold": f["name"], "exp": "exp3", "set": sname, "members": mem,
                               "preds": P, "days": hd, "step": e3["simplex_step"]})
    wres = []
    with ProcessPoolExecutor(max_workers=cfg["workers"], initializer=_init_globals, initargs=(cfg,)) as ex:
        for fu in as_completed([ex.submit(weight_search_task, t) for t in wtasks]):
            wres.append(fu.result())
    log(f"{len(wtasks)} weight searches done", fh)

    for res in wres:
        kind, fname = res["kind"], res["fold"]
        if res["exp"] == "exp1":
            for w, rev in res["results"]:
                simplex_rows.append(dict(kind=kind, fold=fname, w_mean7=w[0], w_ridge=w[1], w_spo=w[2], revenue=rev))
    # best simplex point by selection folds (scheme 1)
    exp1_best = {}
    for kind in KINDS:
        tot = {}
        for r in simplex_rows:
            if r["kind"] == kind and r["fold"] in sel:
                key = (round(r["w_mean7"], 2), round(r["w_ridge"], 2), round(r["w_spo"], 2))
                tot[key] = tot.get(key, 0.0) + r["revenue"]
        wbest = max(tot, key=tot.get)
        exp1_best[kind] = wbest
        for f in folds:
            P = np.stack([members[(kind, f["name"], m)][0] for m in ("mean7", "ridge", "spo")])
            evaluate("blend|simplex_best", kind, f["name"], np.tensordot(np.array(wbest), P, axes=1))
    write_csv(out / "exp1_simplex_all_points.csv", simplex_rows)

    stack_rows = []
    for res in wres:
        if res["exp"] != "exp3":
            continue
        kind, fname, sname, mem = res["kind"], res["fold"], res["set"], res["members"]
        best_w, best_rev = max(res["results"], key=lambda x: x[1])
        eq = np.full(len(mem), 1 / len(mem))
        eq_rev = max((rv for w, rv in res["results"] if np.allclose(w, np.round(eq, 1), atol=0.051)), default=np.nan)
        P = np.stack([members[(kind, fname, m)][0] for m in mem])
        r_l = evaluate(f"stack|{sname}|learned", kind, fname, np.tensordot(np.array(best_w), P, axes=1))
        r_e = evaluate(f"stack|{sname}|equal", kind, fname, np.tensordot(eq, P, axes=1))
        stack_rows.append(dict(kind=kind, fold=fname, set=sname, members="+".join(mem),
                               learned_weights=" ".join(f"{m}={w:.1f}" for m, w in zip(mem, best_w)),
                               holdout_days=len(res["days"]), holdout_revenue_learned=best_rev,
                               holdout_revenue_near_equal=eq_rev, eval_revenue_learned=r_l.total,
                               eval_revenue_equal=r_e.total))
    write_csv(out / "exp3_stacking.csv", stack_rows)

    # ---------------------------------------------------------------- tables per scheme
    def row(variant, kind, extra=None):
        d = dict(variant=variant, kind=kind, **(extra or {}))
        for fn in sel + tst:
            d[fn] = R[(variant, kind, fn)].total
            d[f"{fn}_pct_truth"] = 100 * R[(variant, kind, fn)].total / truth[(kind, fn)]
        d["selection_total"] = S(variant, kind)
        d["test_total"] = S(variant, kind, "test")
        d["selection_pct_truth"] = 100 * d["selection_total"] / sum(truth[(kind, fn)] for fn in sel)
        d["test_pct_truth"] = 100 * d["test_total"] / sum(truth[(kind, fn)] for fn in tst)
        d["feasible_all"] = all(R[(variant, kind, fn)].feasible_days == len(days[fn]) for fn in sel + tst)
        d["max_violation"] = max(R[(variant, kind, fn)].max_violation for fn in sel + tst)
        fm = [FM[(variant, kind, fn)] for fn in sel]
        d["sel_RMSE"] = float(np.mean([m["RMSE"] for m in fm]))
        d["sel_spearman"] = float(np.mean([m["spearman"] for m in fm]))
        d["sel_top4"] = float(np.mean([m["top4_overlap"] for m in fm]))
        d["sel_bottom4"] = float(np.mean([m["bottom4_overlap"] for m in fm]))
        return d

    exp2_rows, exp4_rows, pl_rows, blend_rows = [], [], [], []
    for kind in KINDS:
        for (k, fn, name), r in fits.items():
            if k != kind or fn != sel[0]:
                continue
            extra = {kk: r.get(kk) for kk in ("init", "kappa", "e0_mode", "beta", "mu", "day_norm")}
            extra.update({f"best_epoch_{f['name']}": fits[(kind, f["name"], name)]["log"]["best_epoch"] for f in folds})
            extra.update({f"holdout_regret_{f['name']}": fits[(kind, f["name"], name)]["log"]["best_holdout_regret"]
                          for f in folds})
            rr = row(f"fit|{name}", kind, extra)
            {"exp2": exp2_rows, "exp2_e0": exp2_rows, "pl": pl_rows, "exp4": exp4_rows}[r["family"]].append(rr)
        for s in e1["spo_share"]:
            blend_rows.append(row(f"blend|spo{s:.2f}", kind, {"spo_share": s}))
        blend_rows.append(row("blend|simplex_best", kind, {"weights_mean7_ridge_spo": exp1_best[kind]}))
    for rows, fname in ((exp2_rows, "exp2_staged_spo.csv"), (exp4_rows, "exp4_loss_combo.csv"),
                        (pl_rows, "pl_member.csv"), (blend_rows, "exp1_blend.csv")):
        write_csv(out / fname, rows)

    # ---------------------------------------------------------------- final comparison
    def best_by_selection(prefix, kind, suffix=""):
        cands = {v for (v, k, fn) in R if v.startswith(prefix) and v.endswith(suffix) and k == kind}
        return max(cands, key=lambda v: S(v, kind))

    final_rows, boot_rows, chosen = [], [], {}
    for kind in KINDS:
        entries = [("baseline: yesterday's price", "member|persist_yesterday"),
                   ("7-day hourly mean", "member|mean7"),
                   ("ridge (MSE)", "member|ridge"),
                   ("shape ridge", "member|shape"),
                   ("PL ranking member (mu auto)", "member|pl"),
                   ("Method 1 selected: mean7 + ridge", "member|ens_mean7_ridge"),
                   ("SPO+ (init ridge, kappa auto)", "member|spo"),
                   ("Scheme 1 best blend (selection)", best_by_selection("blend|", kind)),
                   ("Scheme 2 best SPO+ config (selection)", best_by_selection("fit|spo|", kind)),
                   ("Scheme 2 SPO+ auto (any init, hold-out)", "auto|spo_any_init"),
                   ("Scheme 3 best stacking (selection)", best_by_selection("stack|", kind)),
                   ("Scheme 3 best learned-weight stacking", best_by_selection("stack|", kind, "|learned")),
                   ("Scheme 4 best loss combo (selection)", best_by_selection("fit|combo|", kind)),
                   ("Scheme 4 loss combo auto (hold-out)", "auto|combo")]
        chosen[kind] = {lab: v for lab, v in entries}
        base = np.concatenate([R[("member|persist_yesterday", kind, fn)].daily_revenue for fn in sel + tst])
        ens_s = np.concatenate([R[("member|ens_mean7_ridge", kind, fn)].daily_revenue for fn in sel])
        ens_t = np.concatenate([R[("member|ens_mean7_ridge", kind, fn)].daily_revenue for fn in tst])
        for lab, v in entries:
            d = row(v, kind, {"label": lab})
            final_rows.append(d)
            ds = np.concatenate([R[(v, kind, fn)].daily_revenue for fn in sel]) - ens_s
            dt = np.concatenate([R[(v, kind, fn)].daily_revenue for fn in tst]) - ens_t
            lo_s, hi_s = block_bootstrap_ci(ds, seed=cfg["seed"])
            lo_t, hi_t = block_bootstrap_ci(dt, seed=cfg["seed"])
            boot_rows.append(dict(kind=kind, label=lab, variant=v, sel_diff_vs_m1=float(ds.sum()),
                                  sel_ci=f"[{lo_s:.2f}, {hi_s:.2f}]", sel_sig=bool(lo_s > 0 or hi_s < 0),
                                  test_diff_vs_m1=float(dt.sum()), test_ci=f"[{lo_t:.2f}, {hi_t:.2f}]",
                                  test_sig=bool(lo_t > 0 or hi_t < 0)))
    write_csv(out / "final_comparison.csv", final_rows)
    write_csv(out / "bootstrap_vs_method1.csv", boot_rows)
    write_json(out / "chosen_variants.json", chosen)
    refs = {f"{k}|{fn}": {"daily_true_price": truth[(k, fn)], "window_oracle": worac[(k, fn)]} for k in KINDS for fn in sel + tst}
    write_json(out / "references.json", refs)

    write_summary(out, cfg, folds, sel, tst, days, truth, worac, final_rows, boot_rows, exp2_rows, pl_rows,
                  exp4_rows, blend_rows, stack_rows, exp1_best, auto, fits)
    make_figures(out, folds, sel, fits, simplex_rows, exp4_rows, exp2_rows, final_rows, stack_rows)
    log(f"done -> {out}", fh)


def _yesterday(data, days):
    return np.stack([data.price[i - 1] for i in days])


# ------------------------------------------------------------------ summary
def _fmt_rows(rows, cols, fmts):
    out = ["| " + " | ".join(c for c, _ in cols) + " |", "|" + "---|" * len(cols)]
    for r in rows:
        out.append("| " + " | ".join(fmts.get(k, "{}").format(r.get(k, "")) if r.get(k, "") != "" else ""
                                    for _, k in cols) + " |")
    return out


def write_summary(out, cfg, folds, sel, tst, days, truth, worac, final_rows, boot_rows, exp2_rows, pl_rows,
                  exp4_rows, blend_rows, stack_rows, exp1_best, auto, fits):
    L = ["# Method 2 - SPO+ and combined losses: experiment summary", "",
         "All numbers come from this run. Revenue in $; % = share of the daily true-price reference (each day "
         "planned with that day's true prices). Selection = Jul-Aug + Sep-Oct; test = Nov-Dec (never used to choose).", ""]
    for kind in KINDS:
        L += [f"## Final comparison - {kind}", "",
              f"References: daily true-price selection ${sum(truth[(kind, f)] for f in sel):,.0f}, test "
              f"${sum(truth[(kind, f)] for f in tst):,.0f}; window oracle selection "
              f"${sum(worac[(kind, f)] for f in sel):,.0f}, test ${sum(worac[(kind, f)] for f in tst):,.0f}.", ""]
        rows = [r for r in final_rows if r["kind"] == kind]
        L += _fmt_rows(rows, [("method", "label"), ("variant", "variant"), ("Jul-Aug %", f"{sel[0]}_pct_truth"),
                              ("Sep-Oct %", f"{sel[1]}_pct_truth"), ("selection $", "selection_total"),
                              ("test $", "test_total"), ("test %", "test_pct_truth"), ("sel RMSE", "sel_RMSE"),
                              ("feasible", "feasible_all")],
                       {f"{sel[0]}_pct_truth": "{:.1f}", f"{sel[1]}_pct_truth": "{:.1f}", "selection_total": "{:,.0f}",
                        "test_total": "{:,.0f}", "test_pct_truth": "{:.1f}", "sel_RMSE": "{:.2f}"})
        L += ["", "Paired 7-day block bootstrap of daily revenue vs Method 1 selected (mean7 + ridge):", ""]
        L += _fmt_rows([r for r in boot_rows if r["kind"] == kind],
                       [("method", "label"), ("selection diff $", "sel_diff_vs_m1"), ("CI95 $/day", "sel_ci"),
                        ("sig", "sel_sig"), ("test diff $", "test_diff_vs_m1"), ("CI95 $/day", "test_ci"), ("sig", "test_sig")],
                       {"sel_diff_vs_m1": "{:+,.0f}", "test_diff_vs_m1": "{:+,.0f}"})
        L.append("")
    common = [("Jul-Aug %", f"{sel[0]}_pct_truth"), ("Sep-Oct %", f"{sel[1]}_pct_truth"),
              ("selection $", "selection_total"), ("test $", "test_total"), ("test %", "test_pct_truth"),
              ("sel RMSE", "sel_RMSE"), ("sel Spearman", "sel_spearman")]
    cf = {f"{sel[0]}_pct_truth": "{:.1f}", f"{sel[1]}_pct_truth": "{:.1f}", "selection_total": "{:,.0f}",
          "test_total": "{:,.0f}", "test_pct_truth": "{:.1f}", "sel_RMSE": "{:.2f}", "sel_spearman": "{:.3f}",
          "kappa": "{:g}", "beta": "{:g}", "mu": "{:g}", "spo_share": "{:.2f}"}
    for kind in KINDS:
        L += [f"## Scheme 1 - prediction-level blend ({kind})", "",
              f"Best simplex weights (mean7, ridge, SPO+) by selection: {exp1_best[kind]}", ""]
        L += _fmt_rows([r for r in blend_rows if r["kind"] == kind], [("variant", "variant")] + common, cf)
        L += ["", f"## Scheme 2 - staged SPO+ ({kind})", ""]
        rows = sorted([r for r in exp2_rows if r["kind"] == kind], key=lambda r: -r["selection_total"])
        L += _fmt_rows(
            [dict(r, epochs="/".join(str(r[f"best_epoch_{f['name']}"]) for f in folds)) for r in rows],
            [("variant", "variant"), ("init", "init"), ("kappa", "kappa"), ("e0", "e0_mode"),
             ("best epochs", "epochs")] + common, cf)
        L += ["", "SPO+ chosen on the inner hold-out per fold: " + ", ".join(
            f"{f['name']}: {auto[(kind, f['name'], 'spo')]['name']}" for f in folds), ""]
        L += [f"## Scheme 3 - decision-focused stacking ({kind})", ""]
        L += _fmt_rows([r for r in stack_rows if r["kind"] == kind],
                       [("set", "set"), ("fold", "fold"), ("learned weights (inner hold-out)", "learned_weights"),
                        ("hold-out days", "holdout_days"), ("eval $ learned", "eval_revenue_learned"),
                        ("eval $ equal", "eval_revenue_equal")],
                       {"eval_revenue_learned": "{:,.0f}", "eval_revenue_equal": "{:,.0f}"})
        L += ["", f"## Scheme 4 - loss-level combination ({kind})", ""]
        rows = sorted([r for r in exp4_rows if r["kind"] == kind], key=lambda r: -r["selection_total"])
        L += _fmt_rows([dict(r, epochs="/".join(str(r[f"best_epoch_{f['name']}"]) for f in folds)) for r in rows],
                       [("variant", "variant"), ("beta", "beta"), ("mu", "mu"), ("day norm", "day_norm"),
                        ("best epochs", "epochs")] + common, cf)
        L += ["", f"PL member (MSE + mu PL) ({kind}):", ""]
        L += _fmt_rows([r for r in pl_rows if r["kind"] == kind], [("variant", "variant"), ("mu", "mu")] + common, cf)
        L.append("")
    L += ["## Files", "", "training_logs/*.json (per fit: config, loss normalizers, per-epoch objective / train losses / "
          "train RMSE / hold-out regret / hold-out RMSE, best epoch, oracle calls), exp*_*.csv, final_comparison.csv, "
          "bootstrap_vs_method1.csv, auto_choices.json, references.json, figures *.png.", ""]
    (out / "SUMMARY.md").write_text("\n".join(L) + "\n")


# ------------------------------------------------------------------ figures
def make_figures(out, folds, sel, fits, simplex_rows, exp4_rows, exp2_rows, final_rows, stack_rows):
    # Scheme 2: hold-out regret curves per kappa
    for kind in KINDS:
        fig, ax = plt.subplots(2, len(folds), figsize=(5.2 * len(folds), 8), squeeze=False)
        for c, f in enumerate(folds):
            for r_, init in enumerate(("ridge", "ens")):
                a = ax[r_, c]
                for (k, fn, name), r in sorted(fits.items()):
                    if k == kind and fn == f["name"] and r["family"] == "exp2" and r["init"] == init:
                        h = r["log"]["phase1_curve"]
                        a.plot(h["epoch"], h["holdout_regret"], marker=".", label=f"kappa={r['kappa']:g} (best {r['log']['best_epoch']})")
                a.set(title=f"{kind} | {f['name']} | init {init}", xlabel="epoch", ylabel="hold-out regret $/day")
                a.legend(fontsize=7)
        fig.tight_layout()
        fig.savefig(out / f"exp2_holdout_regret_{kind}.png", dpi=120)
        plt.close(fig)
    # Scheme 2/4: training objective curves for the auto SPO+ config (phase 1)
    fig, ax = plt.subplots(2, len(folds), figsize=(5.2 * len(folds), 7), squeeze=False)
    for r_, kind in enumerate(KINDS):
        for c, f in enumerate(folds):
            a = ax[r_, c]
            for (k, fn, name), r in sorted(fits.items()):
                if k == kind and fn == f["name"] and name in (f"spo|ridge|k0.1|mix", "combo|b1|mu0|dn0", "pl|mu1"):
                    h = r["log"]["phase1_curve"]
                    a.plot(h["epoch"], h["objective"], label=f"{name} objective")
            a.set(title=f"{kind} | {f['name']}: training objective (normalized)", xlabel="epoch")
            a.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(out / "training_objective_curves.png", dpi=120)
    plt.close(fig)
    # Scheme 1: simplex heatmap of selection revenue
    fig, ax = plt.subplots(1, 2, figsize=(12, 5))
    for a, kind in zip(ax, KINDS):
        tot = {}
        for r in simplex_rows:
            if r["kind"] == kind and r["fold"] in sel:
                key = (round(r["w_ridge"], 2), round(r["w_spo"], 2))
                tot[key] = tot.get(key, 0.0) + r["revenue"]
        grid = np.full((11, 11), np.nan)
        for (wr, ws), v in tot.items():
            grid[int(round(ws * 10)), int(round(wr * 10))] = v
        im = a.imshow(grid, origin="lower", extent=(-0.05, 1.05, -0.05, 1.05), cmap="viridis")
        a.set(title=f"{kind}: selection revenue (w_mean7 = 1 - w_ridge - w_spo)", xlabel="w_ridge", ylabel="w_spo")
        fig.colorbar(im, ax=a)
    fig.tight_layout()
    fig.savefig(out / "exp1_simplex_heatmap.png", dpi=120)
    plt.close(fig)
    # Scheme 4: selection revenue vs beta
    fig, ax = plt.subplots(1, 2, figsize=(12, 4.5))
    for a, kind in zip(ax, KINDS):
        for dn in (False, True):
            rows = sorted([r for r in exp4_rows if r["kind"] == kind and r["day_norm"] == dn and r["mu"] == 0.0],
                          key=lambda r: r["beta"])
            xs = [max(r["beta"], 0.03) for r in rows]
            a.plot(xs, [r["selection_total"] for r in rows], marker="o", label=f"day_norm={dn} (selection)")
        a.set(xscale="log", title=f"{kind}: MSE + beta*SPO+ (beta=0 drawn at 0.03)", xlabel="beta", ylabel="selection revenue $")
        a.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out / "exp4_beta_curve.png", dpi=120)
    plt.close(fig)
    # Final comparison bars
    fig, ax = plt.subplots(1, 2, figsize=(15, 6))
    for a, kind in zip(ax, KINDS):
        rows = [r for r in final_rows if r["kind"] == kind]
        y = np.arange(len(rows))
        a.barh(y - 0.2, [r["selection_pct_truth"] for r in rows], height=0.4, label="selection (Jul-Oct)")
        a.barh(y + 0.2, [r["test_pct_truth"] for r in rows], height=0.4, label="test (Nov-Dec)")
        a.set_yticks(y)
        a.set_yticklabels([r["label"] for r in rows], fontsize=7)
        a.set(xlim=(90, 100), xlabel="% of daily true-price revenue", title=kind)
        a.invert_yaxis()
        a.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out / "final_comparison.png", dpi=120)
    plt.close(fig)
    # accuracy vs revenue
    fig, ax = plt.subplots(1, 2, figsize=(13, 5))
    for a, kind in zip(ax, KINDS):
        rows = [r for r in exp2_rows + exp4_rows if r["kind"] == kind]
        a.scatter([r["sel_RMSE"] for r in rows], [r["selection_total"] for r in rows], s=12, label="SPO+ / combo fits")
        fr = [r for r in final_rows if r["kind"] == kind]
        a.scatter([r["sel_RMSE"] for r in fr], [r["selection_total"] for r in fr], s=25, marker="x", label="final table")
        a.set(title=f"{kind}: RMSE vs revenue (selection)", xlabel="RMSE $/MWh", ylabel="revenue $")
        a.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out / "accuracy_vs_revenue.png", dpi=120)
    plt.close(fig)


if __name__ == "__main__":
    main()
