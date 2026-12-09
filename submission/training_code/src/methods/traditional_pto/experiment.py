"""Shared helpers for Method 1 experiments: folds, cached-forecast schedulers, CSV output."""
from __future__ import annotations

import csv
import json
import time
from pathlib import Path

import numpy as np

from ...battery.model import BatterySpec, repair
from ...data.loader import MarketData
from .policy import plan


def day_index(data: MarketData, month: int, day: int, start: int = 7) -> int:
    hits = np.flatnonzero((data.month == month) & (data.day == day))
    hits = hits[hits >= start]
    if not hits.size:
        raise KeyError((month, day))
    return int(hits[0])


def resolve_fold(data: MarketData, fold: dict):
    train_end = day_index(data, *fold["train_end"])
    a = day_index(data, *fold["eval"][0])
    b = day_index(data, *fold["eval"][1])
    return list(range(7, train_end)), list(range(a, b + 1))


def cached_scheduler(pred_by_day: dict, days, data: MarketData, spec: BatterySpec, tv: dict,
                     mode: str = "auto", solve_times: list = None):
    """Scheduler that reuses forecasts computed beforehand.

    Forecasts depend only on the day's inputs (not on stored energy), so this is
    exactly the live PTO policy minus repeated model inference. A unit test checks
    it against the live `schedule_day` path.
    """
    it = iter(days)

    def f(month, day, weekday, initial_energy, days_remaining, *rest):
        i = next(it)
        assert data.month[i] == month and data.day[i] == day
        prices = pred_by_day[i]
        t0 = time.perf_counter()
        try:
            p = plan(prices, float(initial_energy), int(days_remaining), spec, tv, mode=mode)
        except Exception:
            p = np.zeros(24)
        if solve_times is not None:
            solve_times.append(time.perf_counter() - t0)
        return repair(p, float(initial_energy), spec).reshape(24, 1)

    return f


def tv_name(tv: dict) -> str:
    m = tv["mode"]
    if m == "fixed":
        return f"fixed_{tv['value']:g}"
    if m == "adaptive":
        return f"adaptive_{tv['reference']}_{tv['kappa']:g}"
    return m


def write_csv(path: Path, rows: list):
    if not rows:
        return
    keys = list(rows[0].keys())
    for r in rows[1:]:
        keys += [k for k in r if k not in keys]
    with open(path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=keys)
        w.writeheader()
        for r in rows:
            w.writerow({k: (f"{v:.6g}" if isinstance(v, float) else v) for k, v in r.items()})


def write_json(path: Path, obj):
    path.write_text(json.dumps(obj, indent=2, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o)))
