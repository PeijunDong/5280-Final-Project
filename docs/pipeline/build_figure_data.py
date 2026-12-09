"""Real data for the mini graphics in docs/pipeline/figure.html (one validation day, out-of-sample).

Writes the JSON into figure.html between the DATA markers of figure_template.html.
    .venv/bin/python docs/pipeline/build_figure_data.py
"""
import csv, json, sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from src.data.loader import load_all, daily_inputs  # noqa: E402
from src.data import features as Fe  # noqa: E402
from src.battery.model import spec_for, repair, simulate  # noqa: E402
from src.optimization.solvers import solve  # noqa: E402

DATE = "2024-09-10"
d = load_all()
idx = next(i for i in range(7, d.n_days) if (d.month[i], d.day[i]) == (9, 10))
Z = np.load(ROOT / "results/method2/run2_blend_grid/member_predictions.npz")
sel = json.loads((ROOT / "results/method2/run1_full/selection_blend.json").read_text())
fold = "val_SepOct"
k = [int(x) for x in Z[f"days__{fold}"]].index(idx)
inp = daily_inputs(d, idx)
args = Fe.clean(inp.month, inp.day, inp.weekday, inp.net_load_forecast, inp.past_net_load_forecasts,
                inp.past_realized_net_load, inp.past_realized_da_prices)
X = Fe.hourly_features(*args)
zm = np.load(ROOT / "submission/models/lossless.npz")
Xs = np.clip((X - zm["x_mean"]) / zm["x_scale"], -3, 3)
rec = {(r["battery"], r["method"], r["variant"], r["period"]): r for r in csv.DictReader(open(ROOT / "analysis/results/daily_records.csv"))
       if r["date"] == DATE}
lam = d.price[idx]
out = dict(date=DATE, weekday=int(d.weekday[idx]), month=int(d.month[idx]), day=int(d.day[idx]), fold=fold,
           f=np.round(d.forecast[idx], 0).tolist(), F=np.round(inp.past_net_load_forecasts, 0).tolist(),
           L=np.round(inp.past_realized_net_load, 0).tolist(), P=np.round(inp.past_realized_da_prices, 2).tolist(),
           X=np.round(Xs, 2).tolist(), lam=np.round(lam, 2).tolist(), level=round(float(args[-1].mean()), 2), bat={})
for kind in ("lossless", "lossy"):
    m = {mm: Z[f"{kind}__{fold}__{mm}"][k] for mm in ("mean7", "ridge", "spo")}
    w = sel[kind]["predictor_config"]["weights"]
    c = sum(w[mm] * m[mm] for mm in m)
    spec = spec_for(kind)
    s0 = float(rec[(kind, "m2", "main", "jul_dec")]["initial_soc"])
    p = repair(solve(c, s0, spec), s0, spec)
    ps = repair(solve(lam, s0, spec), s0, spec)
    rev, revp = float(-lam @ p), float(-lam @ ps)
    assert abs(rev - float(rec[(kind, "m2", "main", "jul_dec")]["daily_revenue"])) < 0.05, (rev, kind)
    out["bat"][kind] = dict(w=[w["mean7"], w["ridge"], w["spo"]], members={mm: np.round(v, 2).tolist() for mm, v in m.items()},
                            c=np.round(c, 2).tolist(), s0=s0, p=np.round(p, 3).tolist(),
                            soc=np.round(simulate(p, s0, spec), 3).tolist(), rev=round(rev, 2),
                            rev_perfect=round(revp, 2), p_perfect=np.round(ps, 3).tolist())
grid = {}
for r in csv.DictReader(open(ROOT / "results/method2/run1_full/exp1_simplex_all_points.csv")):
    if r["fold"].startswith("val_"):
        key = (r["kind"], round(float(r["w_mean7"]), 1), round(float(r["w_ridge"]), 1), round(float(r["w_spo"]), 1))
        grid[key] = grid.get(key, 0.0) + float(r["revenue"])
for kind in ("lossless", "lossy"):
    pts = sorted([[a, b_, c_, round(v, 1)] for (kk, a, b_, c_), v in grid.items() if kk == kind])
    best = max(pts, key=lambda q: q[3])
    assert len(pts) == 66 and best[:3] == out["bat"][kind]["w"], (len(pts), best, out["bat"][kind]["w"])
    out["bat"][kind]["grid"] = pts
    out["bat"][kind]["sel_rev"] = best[3]
js = json.dumps(out, separators=(",", ":"))
a, b = "/*DATA*/", "/*END*/"
for src, dst in (("figure_template.html", "figure.html"), ("figure_template_zh.html", "figure_zh.html")):
    tpl = (Path(__file__).parent / src).read_text()
    html = tpl[:tpl.index(a) + len(a)] + js + tpl[tpl.index(b):]
    (Path(__file__).parent / dst).write_text(html)
print("ok", DATE, {kk: (v["rev"], v["rev_perfect"], v["s0"]) for kk, v in out["bat"].items()}, "bytes", len(html))
