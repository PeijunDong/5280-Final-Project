"""Feature engineering from the nine official scheduler inputs only.

Two sample layouts:
  A. hourly: one sample per (day, hour) -> X has shape (24, F) for one day; target = price at that hour.
  B. daily:  one sample per day        -> x has shape (F,);                target = 24 prices.

Feature groups (selectable, so feature-set ablations use identical code):
  calendar   cyclical month / day-of-year, weekday one-hot, weekend flag (+ hour one-hot, hourly only)
  load       today's net-load forecast and its intraday shape, ramps and daily peak/valley statistics
  price      past-7-day prices: lags, hourly mean/std, daily level, trend, negative-price frequency
  load_hist  past realized net load and past forecast errors (realized - forecast)
  implied    price implied by today's load forecast through a price~load fit on the past 7 days

Target modes:
  raw    predict price directly
  level  predict price minus the past-7-day mean price ("level"); add it back at inference.

Pure NumPy; copied verbatim into the submission package.
"""
from __future__ import annotations

import numpy as np

ALL_GROUPS = ("calendar", "load", "price", "load_hist", "implied")
_CUM_DAYS = np.array([0, 31, 60, 91, 121, 152, 182, 213, 244, 274, 305, 335])


def clean(month, day, weekday, net_load_forecast, past_net_load_forecasts,
          past_realized_net_load, past_realized_da_prices):
    """Coerce raw evaluator inputs to (int, int, int, (24,), (24,7), (24,7), (24,7))."""
    def vec(x):
        a = np.asarray(x, dtype=float).reshape(-1)
        if a.size != 24:
            raise ValueError("expected 24 values")
        return a

    def mat(x):
        a = np.asarray(x, dtype=float)
        if a.shape == (24, 7):
            return a
        if a.shape == (7, 24):
            return a.T
        raise ValueError(f"expected a 24x7 matrix, got {a.shape}")

    out = (int(round(float(np.asarray(month).reshape(-1)[0]))),
           int(round(float(np.asarray(day).reshape(-1)[0]))),
           int(round(float(np.asarray(weekday).reshape(-1)[0]))),
           vec(net_load_forecast), mat(past_net_load_forecasts),
           mat(past_realized_net_load), mat(past_realized_da_prices))
    # replace any non-finite history values by row means so features stay finite
    fixed = []
    for a in out[3:]:
        if not np.all(np.isfinite(a)):
            a = a.copy()
            fill = np.nanmean(np.where(np.isfinite(a), a, np.nan)) if np.any(np.isfinite(a)) else 0.0
            a[~np.isfinite(a)] = fill
        fixed.append(a)
    return out[:3] + tuple(fixed)


def price_level(pp):
    """Past-7-day mean price; the 'level' used by target_mode='level'."""
    return float(np.mean(pp))


def _calendar(month, day, weekday):
    doy = _CUM_DAYS[min(max(month, 1), 12) - 1] + day
    a_m = 2 * np.pi * (month - 1) / 12
    a_d = 2 * np.pi * (doy - 1) / 366
    wk = np.zeros(7)
    wk[min(max(weekday, 1), 7) - 1] = 1.0
    return np.r_[np.sin(a_m), np.cos(a_m), np.sin(a_d), np.cos(a_d), wk, float(weekday in (1, 7))]


def _implied(f, pl, pp):
    """Price implied by today's forecast via a pooled linear price~load fit on the past week."""
    x = pl.reshape(-1) / 1e4
    y = pp.reshape(-1)
    A = np.column_stack([np.ones_like(x), x])
    coef, *_ = np.linalg.lstsq(A, y, rcond=None)
    return coef[0] + coef[1] * f / 1e4, coef


def hourly_features(month, day, weekday, f, pf, pl, pp, groups=ALL_GROUPS):
    """(24, F) design matrix for one day, layout A."""
    blocks = []
    f_k = f / 1e4                   # MW -> 10 GW units keeps magnitudes comparable
    if "calendar" in groups:
        blocks += [np.tile(_calendar(month, day, weekday), (24, 1)), np.eye(24)]
    if "load" in groups:
        ramp = np.diff(np.r_[pl[-1, 0], f]) / 1e4
        ahead = np.r_[np.diff(f), 0.0] / 1e4
        stats = np.r_[f.mean(), f.max(), f.min(), f.std(), f.max() - f.min()] / 1e4
        pos = np.r_[np.argmax(f), np.argmin(f)] / 23.0
        rank = np.argsort(np.argsort(f)) / 23.0
        blocks += [np.column_stack([f_k, f_k - f_k.mean(), (f - pf[:, 0]) / 1e4, ramp, ahead, rank]),
                   np.tile(np.r_[stats, pos], (24, 1))]
    if "price" in groups:
        m7 = pp.mean(axis=1)
        level = pp.mean()
        daily = pp.mean(axis=0)                 # daily means, newest first
        trend = np.polyfit(np.arange(7)[::-1], daily, 1)[0]
        blocks += [pp, np.column_stack([m7, pp.std(axis=1), m7 - level, pp[:, 0] - m7,
                                        (pp < 0).mean(axis=1)]),
                   np.tile([level, daily[0], daily[0] - level, trend, pp.std(), pp[:, 0].max(),
                            pp[:, 0].min(), (pp < 0).mean()], (24, 1))]
    if "load_hist" in groups:
        err = pl - pf
        blocks += [np.column_stack([pl[:, 0] / 1e4, (f - pl[:, 0]) / 1e4, err[:, 0] / 1e3,
                                    err.mean(axis=1) / 1e3, err.std(axis=1) / 1e3]),
                   np.tile([err.mean() / 1e3, err.std() / 1e3, pl.mean() / 1e4], (24, 1))]
    if "implied" in groups:
        imp, coef = _implied(f, pl, pp)
        blocks += [np.column_stack([imp, imp - imp.mean()]), np.tile(coef, (24, 1))]
    return np.concatenate(blocks, axis=1)


def daily_features(month, day, weekday, f, pf, pl, pp, groups=ALL_GROUPS):
    """(F,) feature vector for one day, layout B (one sample predicts all 24 hours)."""
    parts = []
    if "calendar" in groups:
        parts.append(_calendar(month, day, weekday))
    if "load" in groups:
        parts += [f / 1e4, np.r_[f.mean(), f.max(), f.min(), f.std()] / 1e4,
                  np.r_[np.argmax(f), np.argmin(f)] / 23.0, (f - pf[:, 0]) / 1e4]
    if "price" in groups:
        daily = pp.mean(axis=0)
        parts += [pp[:, 0], pp.mean(axis=1), pp.std(axis=1),
                  np.r_[pp.mean(), daily[0] - pp.mean(), np.polyfit(np.arange(7)[::-1], daily, 1)[0],
                        (pp < 0).mean()]]
    if "load_hist" in groups:
        err = pl - pf
        parts += [pl[:, 0] / 1e4, err[:, 0] / 1e3, np.r_[err.mean(), err.std()] / 1e3]
    if "implied" in groups:
        imp, coef = _implied(f, pl, pp)
        parts += [imp, coef]
    return np.concatenate(parts)
