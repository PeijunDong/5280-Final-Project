"""Battery parameters, the evaluator's dynamics, a feasibility checker and a repair step.

Pure NumPy. This file is copied verbatim into the submission package, so it must
not import anything outside numpy and the package itself.

Sign convention (from the project PDF): p > 0 charges (buys), p < 0 discharges (sells).
Lossy dynamics: s_next = s + eta_in * max(p, 0) + min(p, 0) / eta_out.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

T = 24
S_MAX = 5.0
P_MIN = -2.5
P_MAX = 2.5
ETA_LOSSY = 0.95

# Interior margin kept by the repair step. The official tolerance is "announced
# separately"; we stay strictly inside the hard limits so any tolerance >= 0 works.
MARGIN = 1e-9


@dataclass(frozen=True)
class BatterySpec:
    eta_in: float = 1.0
    eta_out: float = 1.0
    s_max: float = S_MAX
    p_min: float = P_MIN
    p_max: float = P_MAX

    @property
    def lossless(self) -> bool:
        return self.eta_in == 1.0 and self.eta_out == 1.0


LOSSLESS = BatterySpec(1.0, 1.0)
LOSSY = BatterySpec(ETA_LOSSY, ETA_LOSSY)


def spec_for(kind: str) -> BatterySpec:
    if kind == "lossless":
        return LOSSLESS
    if kind == "lossy":
        return LOSSY
    raise ValueError(f"unknown battery kind {kind!r}")


def step(s: float, p: float, spec: BatterySpec) -> float:
    return s + spec.eta_in * max(p, 0.0) + min(p, 0.0) / spec.eta_out


def simulate(schedule, initial_energy: float, spec: BatterySpec) -> np.ndarray:
    """Return the 25-long stored-energy trajectory implied by a 24-long schedule."""
    p = np.asarray(schedule, dtype=float).reshape(-1)
    s = np.empty(p.size + 1)
    s[0] = initial_energy
    for t, x in enumerate(p):
        s[t + 1] = step(s[t], x, spec)
    return s


def violation(schedule, initial_energy: float, spec: BatterySpec) -> float:
    """Largest constraint violation (MWh); 0 means feasible. inf for malformed output."""
    try:
        p = np.asarray(schedule, dtype=float)
    except (TypeError, ValueError):
        return float("inf")
    if p.size != T or not np.all(np.isfinite(p)):
        return float("inf")
    p = p.reshape(-1)
    s = simulate(p, initial_energy, spec)
    v = max(0.0, float(np.max(p - spec.p_max)), float(np.max(spec.p_min - p)),
            float(np.max(s - spec.s_max)), float(np.max(-s)))
    return v


def is_feasible(schedule, initial_energy: float, spec: BatterySpec, tol: float = 0.0) -> bool:
    return violation(schedule, initial_energy, spec) <= tol


def repair(schedule, initial_energy: float, spec: BatterySpec, margin: float = MARGIN) -> np.ndarray:
    """Sequentially clip each hour so power and energy limits hold under the exact dynamics.

    Clipping hour t only changes the trajectory from t+1 on and later hours are
    clipped against the updated state, so the result is always feasible. For a
    schedule that is already feasible (up to solver round-off) the change is tiny.
    """
    p = np.nan_to_num(np.asarray(schedule, dtype=float).reshape(-1), nan=0.0, posinf=0.0, neginf=0.0)
    if p.size != T:
        p = np.zeros(T)
    s = float(np.clip(initial_energy, 0.0, spec.s_max))
    out = np.empty(T)
    for t in range(T):
        room_up = max(0.0, spec.s_max - margin - s)    # energy that can still be stored
        room_down = max(0.0, s - margin)                # energy that can still be removed
        hi = min(spec.p_max, room_up / spec.eta_in)
        lo = max(spec.p_min, -room_down * spec.eta_out)
        x = float(np.clip(p[t], lo, hi))
        if abs(x) < 1e-12:
            x = 0.0
        out[t] = x
        s = step(s, x, spec)
    return out


def revenue(schedule, prices) -> float:
    """Daily net revenue r = -sum_t lambda_t p_t."""
    return -float(np.dot(np.asarray(prices, dtype=float).reshape(-1),
                         np.asarray(schedule, dtype=float).reshape(-1)))
