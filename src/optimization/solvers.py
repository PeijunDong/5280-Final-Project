"""Exact battery scheduling against a given price vector (SciPy HiGHS).

Problem over a horizon of H hours (H = 24 for one day, 24*D for the oracle):

    maximize   -sum_t price_t * p_t  +  v * s_H
    subject to s_0 = e0,  0 <= s_t <= S_max,  P_min <= p_t <= P_max,  battery dynamics

where v >= 0 is a terminal value ($/MWh) for energy left at the end of the
horizon (v = 0: leftover energy is worthless, as on the final evaluation day).

Lossless -> linear program over (p, s):  s_{t+1} = s_t + p_t.

Lossy -> split p_t = c_t - d_t with c_t, d_t >= 0 and
    s_{t+1} = s_t + eta_in c_t - d_t / eta_out.
The original model forbids simultaneous charging and discharging (the evaluator
only sees the net p_t). We enforce this with binaries z_t:
    c_t <= P_max z_t,  d_t <= -P_min (1 - z_t),  z_t in {0, 1}.

Exactness of the LP relaxation (why binaries are only needed at negative prices):
if c_t, d_t > 0 at an hour with price_t >= 0, replacing (c_t, d_t) by
(c_t - delta, d_t - eta_in*eta_out*delta) leaves every s unchanged and changes
the objective by -price_t*delta*(1 - eta_in*eta_out) <= 0 cost, i.e. it never
hurts. So an optimal non-simultaneous solution exists at every hour with
price_t >= 0, and `canonicalize` recovers it. At price_t < 0 the relaxation can
profit from buying and burning energy (charge and discharge at once), which the
real battery cannot do - there binaries are required. We therefore put binary
variables exactly on the negative-price hours (mode="auto"); mode="milp" puts
them on every hour and is used in tests to verify the equivalence.

Pure NumPy/SciPy; copied verbatim into the submission package.
"""
from __future__ import annotations

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, linprog, milp
from scipy.sparse import coo_matrix

from ..battery.model import BatterySpec


class SolverError(RuntimeError):
    pass


def _lossless(prices, e0, spec, v, time_limit):
    H = prices.size
    # x = [p_0..p_{H-1}, s_0..s_H]
    rows = np.r_[np.arange(H), np.arange(H), np.arange(H)]
    cols = np.r_[np.arange(H), H + np.arange(H), H + 1 + np.arange(H)]
    vals = np.r_[-np.ones(H), -np.ones(H), np.ones(H)]       # s_{t+1} - s_t - p_t = 0
    A = coo_matrix((vals, (rows, cols)), shape=(H, 2 * H + 1)).tocsr()
    c = np.r_[prices, np.zeros(H + 1)]
    c[-1] = -v
    bounds = [(spec.p_min, spec.p_max)] * H + [(e0, e0)] + [(0.0, spec.s_max)] * H
    res = linprog(c, A_eq=A, b_eq=np.zeros(H), bounds=bounds, method="highs",
                  options={"time_limit": time_limit})
    if res.status != 0 or res.x is None:
        raise SolverError(f"LP failed: {res.message}")
    return res.x[:H]


def _lossy(prices, e0, spec, v, time_limit, mode):
    H = prices.size
    if mode == "auto":
        binary = prices < 0
    elif mode == "milp":
        binary = np.ones(H, dtype=bool)
    elif mode == "lp":
        binary = np.zeros(H, dtype=bool)
    else:
        raise ValueError(mode)
    nb = int(binary.sum())
    bidx = np.flatnonzero(binary)
    # x = [c (H), d (H), s (H+1), z (nb)]
    n = 3 * H + 1 + nb
    C, D, S, Z = 0, H, 2 * H, 3 * H + 1
    t = np.arange(H)
    # dynamics: s_{t+1} - s_t - eta_in c_t + d_t / eta_out = 0
    r_dyn = np.r_[t, t, t, t]
    c_dyn = np.r_[S + 1 + t, S + t, C + t, D + t]
    v_dyn = np.r_[np.ones(H), -np.ones(H), -spec.eta_in * np.ones(H), np.ones(H) / spec.eta_out]
    rows, cols, vals = [r_dyn], [c_dyn], [v_dyn]
    lo, hi = [np.zeros(H)], [np.zeros(H)]
    if nb:
        k = np.arange(nb)
        # c_t - P_max z_t <= 0
        rows += [H + k, H + k]; cols += [C + bidx, Z + k]; vals += [np.ones(nb), -spec.p_max * np.ones(nb)]
        lo.append(np.full(nb, -np.inf)); hi.append(np.zeros(nb))
        # d_t + |P_min| z_t <= |P_min|
        rows += [H + nb + k, H + nb + k]; cols += [D + bidx, Z + k]
        vals += [np.ones(nb), -spec.p_min * np.ones(nb)]
        lo.append(np.full(nb, -np.inf)); hi.append(np.full(nb, -spec.p_min))
    m = H + 2 * nb
    A = coo_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), shape=(m, n)).tocsr()
    cost = np.zeros(n)
    cost[C:C + H] = prices
    cost[D:D + H] = -prices
    cost[S + H] = -v
    lb = np.zeros(n)
    ub = np.r_[np.full(H, spec.p_max), np.full(H, -spec.p_min), np.full(H + 1, spec.s_max), np.ones(nb)]
    lb[S] = ub[S] = e0
    integrality = np.r_[np.zeros(3 * H + 1), np.ones(nb)]
    # presolve disabled: SciPy 1.13 HiGHS presolve has misreported tiny feasible MILPs as infeasible.
    res = milp(cost, integrality=integrality, bounds=Bounds(lb, ub),
               constraints=LinearConstraint(A, np.concatenate(lo), np.concatenate(hi)),
               options={"time_limit": time_limit, "presolve": nb == 0, "mip_rel_gap": 1e-9})
    if res.x is None or res.status not in (0, 1):  # 1 = time/iteration limit with incumbent
        raise SolverError(f"MILP failed: {res.message}")
    c_, d_ = canonicalize(res.x[C:C + H], res.x[D:D + H], prices, spec)
    return c_ - d_


def canonicalize(c, d, prices, spec: BatterySpec):
    """Remove simultaneous charge/discharge at hours with price >= 0 without changing any s_t."""
    c = np.maximum(np.asarray(c, dtype=float), 0.0).copy()
    d = np.maximum(np.asarray(d, dtype=float), 0.0).copy()
    k = spec.eta_in * spec.eta_out
    both = (c > 1e-12) & (d > 1e-12) & (prices >= 0)
    for t in np.flatnonzero(both):
        if c[t] * k >= d[t]:
            c[t] -= d[t] / k
            d[t] = 0.0
        else:
            d[t] -= c[t] * k
            c[t] = 0.0
    return c, d


def solve(prices, initial_energy: float, spec: BatterySpec, terminal_value: float = 0.0,
          mode: str = "auto", time_limit: float = 10.0) -> np.ndarray:
    """Optimal net exchange p (length H) for the given prices. Raises SolverError on failure."""
    prices = np.asarray(prices, dtype=float).reshape(-1)
    if not np.all(np.isfinite(prices)):
        raise SolverError("non-finite prices")
    e0 = float(np.clip(initial_energy, 0.0, spec.s_max))
    v = float(terminal_value)
    if spec.lossless:
        return _lossless(prices, e0, spec, v, time_limit)
    return _lossy(prices, e0, spec, v, time_limit, mode)


def objective(p, prices, initial_energy, spec, terminal_value=0.0):
    """Value of the objective above for a given net schedule (uses exact dynamics)."""
    p = np.asarray(p, dtype=float).reshape(-1)
    s_end = initial_energy + np.sum(spec.eta_in * np.maximum(p, 0) + np.minimum(p, 0) / spec.eta_out)
    return -float(np.dot(prices, p)) + terminal_value * s_end
