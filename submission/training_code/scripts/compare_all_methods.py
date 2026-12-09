"""Table of every predictor in a run vs the baseline and vs true-price references.

    python scripts/compare_all_methods.py [--run results/method1/run5_full_search_logged]

Baseline   = persist_yesterday (yesterday's prices -> same LP/MILP), terminal value 'none'.
References = (a) daily true-price: each day planned with that day's TRUE prices, energy carried over
             (b) window oracle: whole evaluation window known in advance, one optimization.
Both references use realized prices and are for comparison only.
Writes <run>/all_methods_comparison.csv and .md.
"""
import argparse
import csv
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np

from src.battery.model import LOSSLESS, LOSSY, repair, simulate
from src.data.loader import load_all
from src.methods.traditional_pto.experiment import resolve_fold, write_csv
from src.optimization.solvers import solve

DESC = {
    "persist_yesterday": "Persistence: today's price = yesterday's price (BASELINE)",
    "persist_lastweek": "Persistence: today's price = same weekday last week",
    "persist_mean7": "Persistence: today's price = mean of the last 7 days at the same hour",
    "ridgeA_a1": "Ridge regression, one sample per hour, all features, alpha=1",
    "ridgeA_a10": "Ridge regression, one sample per hour, all features, alpha=10",
    "ridgeA_a100": "Ridge regression, one sample per hour, all features, alpha=100",
    "ridgeA_a1000": "Ridge regression, one sample per hour, all features, alpha=1000",
    "ridgeB_a10": "Ridge regression, one sample per day (24 outputs), alpha=10",
    "ridgeB_a100": "Ridge regression, one sample per day (24 outputs), alpha=100",
    "ridgeB_a1000": "Ridge regression, one sample per day (24 outputs), alpha=1000",
    "hgbA_l15": "Gradient-boosted trees (HGB), per hour, 300 trees x 15 leaves, target = price - 7-day level",
    "hgbA_l7": "Gradient-boosted trees (HGB), per hour, 200 trees x 7 leaves, target = price - 7-day level",
    "hgbA_l15_raw": "Gradient-boosted trees (HGB), per hour, 300 trees x 15 leaves, target = raw price",
    "hgbB_l7": "Gradient-boosted trees (HGB), one sample per day, 24 models",
    "mlpA_64x32": "Neural network (MLP 64-32), per hour, chronological early stopping",
    "mlpA_128x64": "Neural network (MLP 128-64), per hour, chronological early stopping",
    "mlpB_64": "Neural network (MLP 64), one sample per day (24 outputs)",
    "ens_mean7+hgbraw": "Average of 7-day mean and HGB(raw)",
    "ens_mean7+ridge1000": "Average of 7-day mean and Ridge(alpha=1000)  (SELECTED)",
    "ens_mean7+yesterday": "Average of 7-day mean and yesterday's price",
    "ens_mean7+hgbraw+ridge1000": "Average of 7-day mean, HGB(raw) and Ridge(alpha=1000)",
    "ridgeA_a100_cal+load": "Ablation: Ridge alpha=100, only calendar + load-forecast features",
    "ridgeA_a100_cal+load+price": "Ablation: Ridge alpha=100, calendar + load + past-price features",
    "ridgeA_a100_no_implied": "Ablation: Ridge alpha=100, all features except implied price",
    "ridgeA_a100_raw": "Ablation: Ridge alpha=100, target = raw price",
    "hgbA_l15_cal+load": "Ablation: HGB, only calendar + load-forecast features",
    "hgbA_l15_cal+load+price": "Ablation: HGB, calendar + load + past-price features",
    "ridgeA_a1000_raw": "Ablation: Ridge alpha=1000, target = raw price",
}


def daily_true_price(data, days, spec):
    from src.evaluation.evaluator import daily_true_price as _dtp
    return _dtp(data, days, spec)[0]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default=str(ROOT / "results/method1/run5_full_search_logged"))
    run = Path(ap.parse_args().run)
    cfg = json.loads((run / "config.json").read_text())
    data = load_all()
    folds = {f["name"]: (f["role"], resolve_fold(data, f)[1]) for f in cfg["folds"]}
    rev, orc = {}, {}
    for r in csv.DictReader(open(run / "revenue_runs.csv")):
        if r["tv"] == "none":
            rev[(r["kind"], r["predictor"], r["fold"])] = float(r["total_revenue"])
            orc[(r["kind"], r["fold"])] = float(r["oracle"])
    preds = list(dict.fromkeys(p for (_, p, _) in rev))
    rows, md = [], ["# All Method 1 predictors vs baseline and true-price references", "",
                    f"Source: `{run.relative_to(ROOT)}` (terminal value `none`, same LP/MILP for every row).", ""]
    for kind, spec in (("lossless", LOSSLESS), ("lossy", LOSSY)):
        truth = {fn: daily_true_price(data, days, spec) for fn, (_, days) in folds.items()}
        sel = [fn for fn, (role, _) in folds.items() if role == "selection"]
        tst = [fn for fn, (role, _) in folds.items() if role == "test"]
        T = lambda fl: sum(truth[f] for f in fl)
        O = lambda fl: sum(orc[(kind, f)] for f in fl)
        base = {fn: rev[(kind, "persist_yesterday", fn)] for fn in folds}
        md += [f"## {kind}", "",
               "| method | description | Jul–Oct (selection) | Nov–Dec (test) | 184-day total | vs baseline | % of daily true-price | % of window oracle |",
               "|---|---|---|---|---|---|---|---|"]
        table = []
        for p in preds:
            v = {fn: rev[(kind, p, fn)] for fn in folds}
            s, t, a = sum(v[f] for f in sel), sum(v[f] for f in tst), sum(v.values())
            b = sum(base.values())
            table.append(dict(kind=kind, method=p, description=DESC.get(p, ""), selection=s, test=t, total=a,
                              vs_baseline=a - b, vs_baseline_pct=100 * (a / b - 1),
                              test_vs_baseline=t - sum(base[f] for f in tst),
                              pct_daily_true=100 * a / T(folds), pct_window_oracle=100 * a / O(folds)))
        table.sort(key=lambda r: -r["total"])
        for r in table:
            md.append(f"| {r['method']} | {r['description']} | {r['selection']:,.0f} | {r['test']:,.0f} | {r['total']:,.0f} | "
                      f"{r['vs_baseline']:+,.0f} ({r['vs_baseline_pct']:+.2f}%) | {r['pct_daily_true']:.1f}% | {r['pct_window_oracle']:.1f}% |")
        md += [f"| **daily true-price** | plan each day with that day's TRUE prices (reference) | {T(sel):,.0f} | {T(tst):,.0f} | {T(folds):,.0f} | "
               f"{T(folds) - sum(base.values()):+,.0f} | 100.0% | {100 * T(folds) / O(folds):.1f}% |",
               f"| **window oracle** | whole period's TRUE prices known in advance (upper bound) | {O(sel):,.0f} | {O(tst):,.0f} | {O(folds):,.0f} | "
               f"{O(folds) - sum(base.values()):+,.0f} | {100 * O(folds) / T(folds):.1f}% | 100.0% |", ""]
        rows += table
        rows += [dict(kind=kind, method="daily_true_price", selection=T(sel), test=T(tst), total=T(folds)),
                 dict(kind=kind, method="window_oracle", selection=O(sel), test=O(tst), total=O(folds))]
    write_csv(run / "all_methods_comparison.csv", rows)
    (run / "all_methods_comparison.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))


if __name__ == "__main__":
    main()
