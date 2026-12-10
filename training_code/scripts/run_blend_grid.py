"""Scheme 1 follow-up: finer weight grids for the prediction-level blend.

    python scripts/run_blend_grid.py [--out results/method2/run2_blend_grid]

Members per (battery, fold), rebuilt exactly as in run_method2.py:
  mean7, ridge (alpha 1000), shape (alpha 1000), SPO+ (init ridge, e0 mix, kappa chosen on the
  inner chronological hold-out among configs.exp2_staged_spo.kappas).
Grids (simplex):
  G1  mean7/ridge/spo        step 0.05   (231 points)
  G2  mean7/ridge/spo        step 0.02   (1326 points)
  G3  mean7/ridge/shape/spo  step 0.05   (1771 points)
Every point is evaluated on every fold (continuous 61/61/61-day runs, same evaluator).
Weights are chosen on the selection folds only, two ways:
  "point"    argmax of selection revenue
  "smoothed" argmax of the mean selection revenue over the point and its neighbours
             (L1 distance <= 0.2 on the simplex), which favours flat regions over single spikes.
The test fold is reported for the chosen weights; the test-fold maximum over the grid is shown
only as a hindsight upper bound (not a usable choice).
A consistency check re-evaluates the step-0.1 points of run1 and compares with
results/method2/run1_full/exp1_simplex_all_points.csv.
"""
import argparse
import csv
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import run_method2 as m2
from src.evaluation.evaluator import block_bootstrap_ci, daily_true_price
from src.methods.traditional_pto.experiment import write_csv, write_json
from src.models.linear_dfl import fit_ridge, fit_scaler, fit_shape

GRIDS = {"G1_m7_ridge_spo_step0.05": (["mean7", "ridge", "spo"], 0.05),
         "G2_m7_ridge_spo_step0.02": (["mean7", "ridge", "spo"], 0.02),
         "G3_m7_ridge_shape_spo_step0.05": (["mean7", "ridge", "shape", "spo"], 0.05)}
CHUNK = 60


def eval_chunk(task):
    P = np.asarray(task["preds"])
    out = []
    for w in task["weights"]:
        r = m2.revenue_of(np.tensordot(np.asarray(w), P, axes=1), task["days"], task["kind"])
        out.append(r.daily_revenue)
    return {k: v for k, v in task.items() if k != "preds"} | {"daily": out}


def log(msg, fh):
    line = f"[{time.strftime('%H:%M:%S')}] {msg}"
    print(line, flush=True)
    fh.write(line + "\n")
    fh.flush()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=str(ROOT / "configs" / "method2.json"))
    ap.add_argument("--out", default=str(ROOT / "results" / "method2" / "run2_blend_grid"))
    args = ap.parse_args()
    cfg = json.loads(Path(args.config).read_text())
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    fh = open(out / "run.log", "w")
    m2._init_globals(cfg)
    data, folds = m2._DATA, cfg["folds"]
    sel = [f["name"] for f in folds if f["role"] == "selection"]
    tst = [f["name"] for f in folds if f["role"] == "test"]
    e2 = cfg["exp2_staged_spo"]

    # ---------------------------------------------------------------- members
    tasks = [{"kind": k, "fold": f["name"], "family": "exp2", "init": "ridge", "kappa": kap,
              "e0_mode": e2["e0_mode"], "name": f"spo|ridge|k{kap:g}|{e2['e0_mode']}",
              "train": {"weights": {"spo": 1.0}, "kappa": kap, "e0_mode": e2["e0_mode"]}}
             for k in m2.KINDS for f in folds for kap in e2["kappas"]]
    fits = {}
    with ProcessPoolExecutor(max_workers=cfg["workers"], initializer=m2._init_globals, initargs=(cfg,)) as ex:
        for fu in as_completed([ex.submit(m2.fit_task, t) for t in tasks]):
            r = fu.result()
            fits[(r["kind"], r["fold"], r["name"])] = r
            log(f"SPO+ {r['kind']:8s} {r['fold']:12s} {r['name']:22s} hold-out regret "
                f"{r['log']['best_holdout_regret']:.3f} (best epoch {r['log']['best_epoch']})", fh)
    members, days, chosen_spo = {}, {}, {}
    for f in folds:
        Ttr, Tev, _ = m2.fold_tensors(f)
        days[f["name"]] = Tev.days
        xm, xs = fit_scaler(Ttr)
        ridge, shape = fit_ridge(Ttr, cfg["ridge_alpha"], xm, xs), fit_shape(Ttr, cfg["shape_alpha"], xm, xs)
        for k in m2.KINDS:
            best = min((r for (kk, fn, _), r in fits.items() if kk == k and fn == f["name"]),
                       key=lambda r: r["log"]["best_holdout_regret"])
            chosen_spo[f"{k}|{f['name']}"] = best["name"]
            members[(k, f["name"])] = {"mean7": Tev.mean7, "ridge": ridge.predict(Tev),
                                       "shape": shape.predict(Tev), "spo": best["eval_pred"]}
    write_json(out / "spo_member_choice.json", chosen_spo)
    np.savez(out / "member_predictions.npz",
             **{f"{k}__{fn}__{m}": v for (k, fn), d in members.items() for m, v in d.items()},
             **{f"days__{fn}": np.array(d) for fn, d in days.items()})
    log(f"SPO+ member chosen per fold: {chosen_spo}", fh)

    # ---------------------------------------------------------------- grids
    jobs, check = [], {}
    grids = dict(GRIDS)
    grids["CHECK_step0.1"] = (["mean7", "ridge", "spo"], 0.1)
    W = {g: [w.tolist() for w in m2.simplex(len(mem), st)] for g, (mem, st) in grids.items()}
    for g, (mem, st) in grids.items():
        for k in m2.KINDS:
            for f in folds:
                P = np.stack([members[(k, f["name"])][m] for m in mem])
                for c in range(0, len(W[g]), CHUNK):
                    jobs.append({"grid": g, "kind": k, "fold": f["name"], "start": c, "preds": P,
                                 "weights": W[g][c:c + CHUNK], "days": days[f["name"]]})
    log(f"{sum(len(w) for w in W.values())} weight vectors x 6 (battery, fold) = {len(jobs)} chunks", fh)
    daily = {}
    t0 = time.perf_counter()
    with ProcessPoolExecutor(max_workers=cfg["workers"], initializer=m2._init_globals, initargs=(cfg,)) as ex:
        for n, fu in enumerate(as_completed([ex.submit(eval_chunk, j) for j in jobs]), 1):
            r = fu.result()
            for i, d in enumerate(r["daily"]):
                daily[(r["grid"], r["kind"], r["fold"], r["start"] + i)] = d
            if n % 50 == 0:
                log(f"  {n}/{len(jobs)} chunks ({time.perf_counter() - t0:.0f}s)", fh)
    log(f"grid evaluation done in {time.perf_counter() - t0:.0f}s", fh)

    # consistency with run1 (same members -> identical revenues expected)
    ref = {}
    p_ref = ROOT / "results" / "method2" / "run1_full" / "exp1_simplex_all_points.csv"
    if p_ref.exists():
        for row in csv.DictReader(open(p_ref)):
            key = (row["kind"], row["fold"], round(float(row["w_mean7"]), 2), round(float(row["w_ridge"]), 2))
            ref[key] = float(row["revenue"])
        diffs = []
        for (g, k, fn, i), d in daily.items():
            if g == "CHECK_step0.1":
                w = W[g][i]
                diffs.append(abs(d.sum() - ref[(k, fn, round(w[0], 2), round(w[1], 2))]))
        check = {"points": len(diffs), "max_abs_diff": float(max(diffs)), "mean_abs_diff": float(np.mean(diffs))}
        log(f"consistency vs run1 step-0.1 grid: {check}", fh)
        write_json(out / "consistency_check.json", check)

    # ---------------------------------------------------------------- choose + report
    truth = {(k, fn): daily_true_price(data, days[fn], spec)[0] for k, spec in m2.KINDS.items() for fn in sel + tst}
    m1 = {(k, fn): daily[("CHECK_step0.1", k, fn, W["CHECK_step0.1"].index([0.5, 0.5, 0.0]))]
          for k in m2.KINDS for fn in sel + tst}
    all_rows, summary = [], []
    for g, (mem, st) in GRIDS.items():
        Wg = np.array(W[g])
        for k in m2.KINDS:
            S = np.array([sum(daily[(g, k, fn, i)].sum() for fn in sel) for i in range(len(Wg))])
            T = np.array([sum(daily[(g, k, fn, i)].sum() for fn in tst) for i in range(len(Wg))])
            nb = (np.abs(Wg[:, None, :] - Wg[None, :, :]).sum(-1) <= 0.2 + 1e-9)
            Ssm = (nb * S[None, :]).sum(1) / nb.sum(1)
            for i in range(len(Wg)):
                all_rows.append(dict(grid=g, kind=k, **{f"w_{m}": Wg[i, j] for j, m in enumerate(mem)},
                                     **{fn: daily[(g, k, fn, i)].sum() for fn in sel + tst},
                                     selection=S[i], selection_smoothed=Ssm[i], test=T[i]))
            for rule, idx in (("point", int(np.argmax(S))), ("smoothed", int(np.argmax(Ssm)))):
                ds = np.concatenate([daily[(g, k, fn, idx)] - m1[(k, fn)] for fn in sel])
                dt = np.concatenate([daily[(g, k, fn, idx)] - m1[(k, fn)] for fn in tst])
                lo, hi = block_bootstrap_ci(dt, seed=cfg["seed"])
                summary.append(dict(grid=g, kind=k, rule=rule,
                                    weights=" ".join(f"{m}={Wg[idx, j]:.2f}" for j, m in enumerate(mem)),
                                    **{f"{fn}_pct": 100 * daily[(g, k, fn, idx)].sum() / truth[(k, fn)]
                                       for fn in sel + tst},
                                    selection=S[idx], test=T[idx],
                                    test_pct=100 * T[idx] / sum(truth[(k, fn)] for fn in tst),
                                    sel_vs_m1=float(ds.sum()), test_vs_m1=float(dt.sum()),
                                    test_ci_per_day=f"[{lo:.2f}, {hi:.2f}]",
                                    test_rank=int((T > T[idx]).sum()) + 1, n_points=len(Wg)))
            summary.append(dict(grid=g, kind=k, rule="hindsight test max (not usable)",
                                weights=" ".join(f"{m}={Wg[int(np.argmax(T)), j]:.2f}" for j, m in enumerate(mem)),
                                selection=S[int(np.argmax(T))], test=T.max(),
                                test_pct=100 * T.max() / sum(truth[(k, fn)] for fn in tst),
                                test_vs_m1=float(T.max() - sum(m1[(k, fn)].sum() for fn in tst)), n_points=len(Wg)))
            # selection vs test agreement across the grid
            rho = np.corrcoef(np.argsort(np.argsort(S)), np.argsort(np.argsort(T)))[0, 1]
            summary.append(dict(grid=g, kind=k, rule="spearman(selection, test) over grid",
                                weights=f"{rho:.3f}", n_points=len(Wg)))
    write_csv(out / "grid_all_points.csv", all_rows)
    write_csv(out / "grid_choices.csv", summary)
    refs = {f"{k}|{fn}": {"daily_true_price": truth[(k, fn)], "method1_mean7_ridge": float(m1[(k, fn)].sum())}
            for k in m2.KINDS for fn in sel + tst}
    write_json(out / "references.json", refs)

    L = ["# Scheme 1 follow-up: finer blend-weight grids", "",
         f"SPO+ member per fold (inner hold-out): {chosen_spo}", "",
         f"Consistency with run1 step-0.1 grid: {check}", "",
         "Method 1 (mean7 + ridge) for reference: " + ", ".join(
             f"{k} selection ${sum(m1[(k, fn)].sum() for fn in sel):,.0f} / test ${sum(m1[(k, fn)].sum() for fn in tst):,.0f}"
             for k in m2.KINDS), "",
         "| grid | battery | rule | weights | Jul-Aug % | Sep-Oct % | selection $ | test $ | test % | "
         "sel vs M1 $ | test vs M1 $ | test CI $/day | test rank |", "|" + "---|" * 13]
    for r in summary:
        f = lambda key, fmt: (fmt.format(r[key]) if key in r else "")
        L.append("| " + " | ".join([r["grid"], r["kind"], r["rule"], r["weights"], f(f"{sel[0]}_pct", "{:.2f}"),
                                    f(f"{sel[1]}_pct", "{:.2f}"), f("selection", "{:,.0f}"), f("test", "{:,.0f}"),
                                    f("test_pct", "{:.2f}"), f("sel_vs_m1", "{:+,.0f}"), f("test_vs_m1", "{:+,.0f}"),
                                    r.get("test_ci_per_day", ""),
                                    f"{r['test_rank']}/{r['n_points']}" if "test_rank" in r else ""]) + " |")
    (out / "SUMMARY.md").write_text("\n".join(L) + "\n")

    # heatmaps for G2 (selection and test)
    mem, st = GRIDS["G2_m7_ridge_spo_step0.02"]
    n = int(round(1 / st))
    fig, ax = plt.subplots(2, 2, figsize=(12, 10))
    for c, k in enumerate(m2.KINDS):
        for r_, (lab, key) in enumerate((("selection (Jul-Oct)", "selection"), ("test (Nov-Dec)", "test"))):
            grid = np.full((n + 1, n + 1), np.nan)
            for row in all_rows:
                if row["grid"] == "G2_m7_ridge_spo_step0.02" and row["kind"] == k:
                    grid[int(round(row["w_spo"] * n)), int(round(row["w_ridge"] * n))] = row[key]
            a = ax[r_, c]
            im = a.imshow(grid, origin="lower", extent=(-st / 2, 1 + st / 2, -st / 2, 1 + st / 2), cmap="viridis")
            for s_ in summary:
                if s_["grid"] == "G2_m7_ridge_spo_step0.02" and s_["kind"] == k and s_["rule"] in ("point", "smoothed"):
                    w = dict(x.split("=") for x in s_["weights"].split())
                    a.plot(float(w["ridge"]), float(w["spo"]), "r*" if s_["rule"] == "point" else "wo", ms=10,
                           label=f"{s_['rule']} choice")
            a.plot(0.5, 0.0, "ks", ms=8, label="Method 1 (0.5/0.5/0)")
            a.set(title=f"{k}: {lab} revenue, step 0.02", xlabel="w_ridge", ylabel="w_spo  (w_mean7 = rest)")
            a.legend(fontsize=7, loc="upper right")
            fig.colorbar(im, ax=a)
    fig.tight_layout()
    fig.savefig(out / "blend_grid_step0.02_heatmaps.png", dpi=120)
    plt.close(fig)
    # selection vs test scatter
    fig, ax = plt.subplots(1, 2, figsize=(13, 5))
    for a, k in zip(ax, m2.KINDS):
        for g in GRIDS:
            rows = [r for r in all_rows if r["grid"] == g and r["kind"] == k]
            a.scatter([r["selection"] for r in rows], [r["test"] for r in rows], s=4, alpha=0.4, label=g)
        a.axvline(sum(m1[(k, fn)].sum() for fn in sel), color="k", lw=0.8, ls="--")
        a.axhline(sum(m1[(k, fn)].sum() for fn in tst), color="k", lw=0.8, ls="--", label="Method 1")
        a.set(title=f"{k}: every weight vector, selection vs test", xlabel="selection revenue $", ylabel="test revenue $")
        a.legend(fontsize=7, markerscale=3)
    fig.tight_layout()
    fig.savefig(out / "blend_grid_selection_vs_test.png", dpi=120)
    plt.close(fig)
    log(f"done -> {out}", fh)


if __name__ == "__main__":
    main()
