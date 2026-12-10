"""Traditional Predict-then-Optimize daily policy.

    inputs --(price model)--> predicted prices --(LP / MILP + terminal value)--> plan --(repair)--> schedule

Cross-day energy management (terminal value v, $/MWh of energy left at hour 24):
  none       v = 0                         ("daily optimization": maximize today's predicted revenue only)
  fixed      v = value                     (constant chosen on validation folds)
  adaptive   v = kappa * reference         reference = mean of today's predicted prices ('mean')
                                           or predicted price at hours 5-9 ('morning', a proxy for
                                           the next morning's peak, where carried energy is sold)
  lookahead  48-hour plan whose second day uses today's predicted prices as a proxy for
             tomorrow (terminal value 0 at the end of day 2); only day 1 is executed
On the final trading day (days_remaining == 0) every mode uses v = 0 and a 24-hour horizon,
because leftover energy earns nothing.

Never raises: prediction failure -> yesterday's prices; solver failure -> LP relaxation ->
idle schedule. Every output passes through `repair`, so it is always feasible.

Pure NumPy/SciPy; copied verbatim into the submission package.
"""
from __future__ import annotations

import warnings

import numpy as np

from ...battery.model import BatterySpec, repair
from ...data.features import clean
from ...models.inference import predict_prices
from ...optimization.solvers import solve


def terminal_value(tv: dict, prices: np.ndarray, days_remaining: int) -> float:
    if days_remaining <= 0:
        return 0.0
    mode = tv.get("mode", "none")
    if mode in ("none", "lookahead"):
        return 0.0
    if mode == "fixed":
        return max(0.0, float(tv["value"]))
    if mode == "adaptive":
        ref = tv.get("reference", "mean")
        if ref == "mean":
            r = float(np.mean(prices))
        elif ref == "morning":
            r = float(np.mean(prices[4:9]))
        else:
            raise ValueError(ref)
        return max(0.0, float(tv["kappa"]) * r)
    raise ValueError(mode)


def plan(prices: np.ndarray, initial_energy: float, days_remaining: int, spec: BatterySpec,
         tv: dict, time_limit: float = 10.0, mode: str = "auto") -> np.ndarray:
    """Optimal 24-hour plan for predicted prices under the chosen terminal-value rule.

    mode (lossy only): "auto" binaries on negative-price hours (used in submission),
    "milp" binaries on every hour, "lp" plain relaxation - the last two for experiments.
    """
    if tv.get("mode") == "lookahead" and days_remaining > 0:
        horizon_prices = np.r_[prices, prices]
        return solve(horizon_prices, initial_energy, spec, 0.0, mode=mode, time_limit=time_limit)[:24]
    v = terminal_value(tv, prices, days_remaining)
    return solve(prices, initial_energy, spec, v, mode=mode, time_limit=time_limit)


def schedule_day(model: dict, spec: BatterySpec, tv: dict, month, day, weekday, initial_energy,
                 days_remaining, net_load_forecast, past_net_load_forecasts,
                 past_realized_net_load, past_realized_da_prices) -> np.ndarray:
    """Official-style entry point: returns a feasible (24, 1) float array; never raises."""
    try:
        e0 = float(np.asarray(initial_energy, dtype=float).reshape(-1)[0])
        if not np.isfinite(e0):
            raise ValueError
    except Exception:
        e0 = 0.0
    try:
        dr = int(np.asarray(days_remaining).reshape(-1)[0])
    except Exception:
        dr = 1
    p = np.zeros(24)
    try:
        args = clean(month, day, weekday, net_load_forecast, past_net_load_forecasts,
                     past_realized_net_load, past_realized_da_prices)
        try:
            prices = predict_prices(model, *args)
            if prices.size != 24 or not np.all(np.isfinite(prices)):
                raise ValueError("non-finite forecast")
        except Exception as exc:  # fall back to persistence
            warnings.warn(f"price model failed ({exc}); using yesterday's prices", RuntimeWarning)
            prices = args[-1][:, 0].copy()
        try:
            p = plan(prices, e0, dr, spec, tv)
        except Exception as exc:
            warnings.warn(f"exact solve failed ({exc}); trying LP relaxation", RuntimeWarning)
            p = solve(prices, e0, spec, terminal_value(tv, prices, dr), mode="lp")
    except Exception as exc:
        warnings.warn(f"scheduling failed ({exc}); holding battery idle", RuntimeWarning)
        p = np.zeros(24)
    return repair(p, e0, spec).reshape(24, 1)
