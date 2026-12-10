"""Local evaluator that mirrors the official evaluation loop, plus metrics and the oracle.

run(): for a window of D consecutive days, start full (S_max), call the scheduler with
exactly the nine official arguments (history columns newest first, days_remaining
excludes today), check output shape / finiteness / limits under the exact dynamics,
score the day with realized prices, carry stored energy forward. Like the official
evaluator, the first failure stops the run with score -inf.

oracle(): perfect-foresight optimum over the same window, same battery, same start
state. It sees realized prices of every day in the window, so it is a reference only
and is never used by any scheduler.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field

import numpy as np

from ..battery.model import S_MAX, BatterySpec, simulate, violation
from ..data.loader import MarketData, daily_inputs
from ..optimization.solvers import solve

TOL = 1e-7  # local feasibility tolerance (official value "announced separately")


@dataclass
class RunResult:
    kind: str
    days: list
    daily_revenue: np.ndarray
    schedules: np.ndarray        # (D, 24)
    soc: np.ndarray              # (D, 25)
    max_violation: float
    feasible_days: int
    runtime: float
    failed: str = ""
    predicted_prices: np.ndarray = field(default=None)  # (D, 24) when the scheduler exposes them

    @property
    def total(self) -> float:
        return float(np.sum(self.daily_revenue)) if not self.failed else float("-inf")

    def summary(self) -> dict:
        D = len(self.days)
        return {"total_revenue": self.total,
                "avg_daily_revenue": self.total / D if D and not self.failed else float("-inf"),
                "feasibility_rate": self.feasible_days / D if D else 0.0,
                "max_violation": self.max_violation,
                "runtime_s": self.runtime,
                "runtime_limit_s": 30.0 * D,
                "days": D,
                "failed": self.failed,
                "mean_daily_charge_mwh": float(np.mean(np.sum(np.maximum(self.schedules, 0), axis=1))),
                "mean_daily_discharge_mwh": float(np.mean(np.sum(np.maximum(-self.schedules, 0), axis=1))),
                "mean_end_of_day_soc": float(np.mean(self.soc[:, -1])),
                "worst_day_revenue": float(np.min(self.daily_revenue)) if D else 0.0,
                "best_day_revenue": float(np.max(self.daily_revenue)) if D else 0.0,
                "negative_revenue_days": int(np.sum(self.daily_revenue < 0))}


def run(scheduler, data: MarketData, days, spec: BatterySpec, kind: str = "",
        tol: float = TOL, initial_energy: float = S_MAX) -> RunResult:
    """scheduler(month, day, weekday, initial_energy, days_remaining, f, pf, pl, pp) -> 24 values."""
    days = list(days)
    D = len(days)
    s = float(initial_energy)
    rev, scheds, socs = np.zeros(D), np.zeros((D, 24)), np.zeros((D, 25))
    worst, ok, failed = 0.0, 0, ""
    t0 = time.perf_counter()
    for k, i in enumerate(days):
        args = daily_inputs(data, i).as_args(s, D - 1 - k)
        try:
            out = scheduler(*args)
        except Exception as exc:  # official evaluator: execution error stops the run
            failed = f"day {i}: exception {exc!r}"
            break
        arr = np.asarray(out, dtype=float)
        if arr.shape not in ((24, 1), (24,)):
            failed = f"day {i}: output shape {arr.shape}"
            break
        v = violation(arr, s, spec)
        worst = max(worst, v)
        if v > tol:
            failed = f"day {i}: constraint violation {v:.3e}"
            break
        p = arr.reshape(-1)
        traj = simulate(p, s, spec)
        scheds[k], socs[k], rev[k] = p, traj, -float(data.price[i] @ p)
        s = float(traj[-1])
        ok += 1
    runtime = time.perf_counter() - t0
    return RunResult(kind, days, rev, scheds, socs, worst, ok, runtime, failed)


def oracle(data: MarketData, days, spec: BatterySpec, initial_energy: float = S_MAX,
           time_limit: float = 300.0):
    """Perfect-foresight schedule over the whole window (one LP / MILP). Returns (total, daily, schedule)."""
    days = list(days)
    prices = data.price[days].reshape(-1)
    p = solve(prices, initial_energy, spec, 0.0, time_limit=time_limit)
    from ..battery.model import repair
    # repair day by day under the exact dynamics (removes solver round-off only)
    s = float(initial_energy)
    sched = np.zeros((len(days), 24))
    for k in range(len(days)):
        sched[k] = repair(p[24 * k:24 * (k + 1)], s, spec)
        s = float(simulate(sched[k], s, spec)[-1])
    daily = -np.sum(data.price[days] * sched, axis=1)
    return float(daily.sum()), daily, sched


# ---------------------------------------------------------------- forecast metrics
def forecast_metrics(pred: np.ndarray, true: np.ndarray, k: int = 4) -> dict:
    """pred, true: (D, 24). Accuracy plus ranking / peak-valley identification metrics."""
    err = pred - true
    rho = []
    for a, b in zip(pred, true):
        ra, rb = np.argsort(np.argsort(a)), np.argsort(np.argsort(b))
        if ra.std() > 0 and rb.std() > 0:
            rho.append(np.corrcoef(ra, rb)[0, 1])
    top_pred, top_true = np.argsort(-pred, axis=1)[:, :k], np.argsort(-true, axis=1)[:, :k]
    bot_pred, bot_true = np.argsort(pred, axis=1)[:, :k], np.argsort(true, axis=1)[:, :k]
    overlap = lambda A, B: float(np.mean([len(set(a) & set(b)) / k for a, b in zip(A, B)]))
    peak_hit = np.abs(np.argmax(pred, 1) - np.argmax(true, 1)) <= 1
    valley_hit = np.abs(np.argmin(pred, 1) - np.argmin(true, 1)) <= 1
    return {"MAE": float(np.mean(np.abs(err))), "MSE": float(np.mean(err ** 2)),
            "RMSE": float(np.sqrt(np.mean(err ** 2))),
            "spearman": float(np.mean(rho)) if rho else float("nan"),
            f"top{k}_overlap": overlap(top_pred, top_true),
            f"bottom{k}_overlap": overlap(bot_pred, bot_true),
            "peak_hour_hit_pm1": float(np.mean(peak_hit)),
            "valley_hour_hit_pm1": float(np.mean(valley_hit))}


def daily_true_price(data: MarketData, days, spec: BatterySpec, initial_energy: float = S_MAX):
    """Reference: each day planned with that day's TRUE prices (no look-ahead), energy carried over."""
    from ..battery.model import repair
    e, daily = float(initial_energy), []
    for i in days:
        p = repair(solve(data.price[i], e, spec), e, spec)
        daily.append(-float(data.price[i] @ p))
        e = float(simulate(p, e, spec)[-1])
    return float(np.sum(daily)), np.array(daily)


def block_bootstrap_ci(diff, block: int = 7, n: int = 2000, seed: int = 0):
    """95% CI of the mean of a daily difference series by moving-block bootstrap."""
    diff = np.asarray(diff, dtype=float)
    rng = np.random.default_rng(seed)
    nb = int(np.ceil(len(diff) / block))
    starts = rng.integers(0, len(diff) - block + 1, size=(n, nb))
    means = np.array([np.concatenate([diff[s:s + block] for s in row])[:len(diff)].mean() for row in starts])
    lo, hi = np.percentile(means, [2.5, 97.5])
    return float(lo), float(hi)
