"""Linear price models trained with decision-aware and ranking losses (Method 2 building blocks).

All models share one linear form on the standardized hourly features of Method 1:

    lambda_hat[d, t] = X[d, t, :] @ w + b + level[d]        (level = past-7-day mean price)

so every trained model exports as an ordinary 'linear' model (src/models/inference.py) and
runs in the submission with NumPy only.

Per-day losses (c = true prices, c_hat = predicted, both length 24):
  mse    mean_t (c_hat - c)^2                                   grad 2 (c_hat - c) / 24
  spo    SPO+ (Elmachtoub & Grigas 2022) for  min_p c^T p  over the battery's feasible set:
             l = -(2 c_hat - c)^T p~ + 2 c_hat^T p*(c) - c^T p*(c),   p~ = argmin (2 c_hat - c)^T p
             subgradient 2 (p*(c) - p~)
         p is the net exchange (+ charge); c^T p is the day's purchase cost (= -revenue).
         The argmin oracle is the exact LP (lossless) or MILP (lossy, binaries on negative-cost
         hours; src/optimization/solvers.py). One day, given initial energy, no terminal value.
  pl     Plackett-Luce negative log-likelihood of the true top-K most expensive hours and of the
         true bottom-K cheapest hours, with scores c_hat / (tau * scale_d)
  shape  closed form: ridge on within-day centred X and y (see fit_shape)

Objective (training-set mean over days), every term divided by its value at the initial
model so that weights are comparable ("normalized units", each term ~1 at the start):

    J = sum_j weight_j * loss_j / loss_j(theta_0)  +  ridge * ||w||^2  +  kappa/2 * ||theta - theta_0||^2

Optional per-day scale normalization (day_norm=True) divides each day's mse by s_d^2 and spo by
s_d (s_d = std of the past-7-day prices + 1), so a few spike days do not dominate.

Training: Adam on mini-batches of days. The number of epochs is chosen on a CHRONOLOGICAL
hold-out (last `holdout_frac` of the training days) by realized decision regret; then the model
is refit from the same initial point on all training days for that many epochs.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field

import numpy as np
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler

from ..battery.model import BatterySpec
from ..data.features import ALL_GROUPS, hourly_features, price_level
from ..data.loader import MarketData
from ..optimization.solvers import solve
from .predictors import day_arrays


# ------------------------------------------------------------------ data
@dataclass
class DayTensor:
    days: list
    Xraw: np.ndarray      # (n, 24, F) unscaled features
    C: np.ndarray         # (n, 24) true prices
    level: np.ndarray     # (n,) past-7-day mean price
    mean7: np.ndarray     # (n, 24) past-7-day mean at each hour
    scale: np.ndarray     # (n,) std of past-7-day prices + 1

    def sub(self, idx):
        idx = np.asarray(idx)
        return DayTensor([self.days[i] for i in idx], self.Xraw[idx], self.C[idx], self.level[idx],
                         self.mean7[idx], self.scale[idx])


def build_tensor(data: MarketData, days, groups=ALL_GROUPS) -> DayTensor:
    X, C, L, M, S = [], [], [], [], []
    for i in days:
        month, day, wk, f, pf, pl, pp = day_arrays(data, i)
        X.append(hourly_features(month, day, wk, f, pf, pl, pp, groups))
        C.append(data.price[i])
        L.append(price_level(pp))
        M.append(pp.mean(axis=1))
        S.append(pp.std() + 1.0)
    return DayTensor(list(days), np.stack(X), np.stack(C), np.array(L), np.stack(M), np.array(S))


@dataclass
class LinearModel:
    w: np.ndarray
    b: float
    x_mean: np.ndarray
    x_scale: np.ndarray
    recenter: bool = False      # shape models: re-centre the day's prediction on the level
    groups: tuple = ALL_GROUPS
    name: str = ""
    log: dict = field(default_factory=dict)

    def predict(self, T: DayTensor) -> np.ndarray:
        Z = (T.Xraw - self.x_mean) / self.x_scale
        q = Z @ self.w + self.b
        if self.recenter:
            q = q - q.mean(axis=1, keepdims=True)
        return q + T.level[:, None]

    def export(self) -> dict:
        """Dict understood by src/models/inference.py (kind 'linear')."""
        return {"kind": np.array(["linear"]), "layout": np.array(["hourly"]),
                "target_mode": np.array(["level"]), "groups": np.array([",".join(self.groups)]),
                "name": np.array([self.name]), "x_mean": self.x_mean, "x_scale": self.x_scale,
                "coef": self.w.copy(), "intercept": np.asarray(self.b, dtype=float),
                "recenter": np.array([int(self.recenter)])}


def fit_scaler(T: DayTensor):
    sc = StandardScaler().fit(T.Xraw.reshape(-1, T.Xraw.shape[2]))
    return sc.mean_, sc.scale_


def fit_ridge(T: DayTensor, alpha: float, x_mean, x_scale, name="ridge") -> LinearModel:
    Z = ((T.Xraw - x_mean) / x_scale).reshape(-1, T.Xraw.shape[2])
    y = (T.C - T.level[:, None]).reshape(-1)
    m = Ridge(alpha=alpha).fit(Z, y)
    return LinearModel(m.coef_.copy(), float(m.intercept_), x_mean, x_scale, name=name)


def fit_mean7_linear(T: DayTensor, x_mean, x_scale) -> LinearModel:
    """The 7-day hourly mean written as a linear model of the features.

    mean7 - level is an exact linear function of the 7 price-lag columns and the level column,
    so a (nearly unregularized) least-squares fit reproduces it; the residual is checked.
    """
    Z = ((T.Xraw - x_mean) / x_scale).reshape(-1, T.Xraw.shape[2])
    y = (T.mean7 - T.level[:, None]).reshape(-1)
    m = Ridge(alpha=1e-8).fit(Z, y)
    resid = float(np.max(np.abs(m.predict(Z) - y)))
    if resid > 1e-4:
        raise RuntimeError(f"mean7 not representable (max residual {resid})")
    return LinearModel(m.coef_.copy(), float(m.intercept_), x_mean, x_scale, name="mean7_linear")


def average_models(models, weights=None, name="ensemble") -> LinearModel:
    w = np.full(len(models), 1 / len(models)) if weights is None else np.asarray(weights, float)
    return LinearModel(sum(wi * m.w for wi, m in zip(w, models)), float(sum(wi * m.b for wi, m in zip(w, models))),
                       models[0].x_mean, models[0].x_scale, name=name)


def fit_shape(T: DayTensor, alpha: float, x_mean, x_scale) -> LinearModel:
    """Minimize sum_d,t ((q_hat - mean_t q_hat) - (c - mean_t c))^2 + alpha ||w||^2 (closed form)."""
    Z = (T.Xraw - x_mean) / x_scale
    Zc = (Z - Z.mean(axis=1, keepdims=True)).reshape(-1, Z.shape[2])
    yc = (T.C - T.C.mean(axis=1, keepdims=True)).reshape(-1)
    m = Ridge(alpha=alpha, fit_intercept=False).fit(Zc, yc)
    return LinearModel(m.coef_.copy(), 0.0, x_mean, x_scale, recenter=True, name="shape")


# ---------------------------------------------------------------- losses
def _pl_side(s, order, K):
    """NLL and gradient (w.r.t. scores s) of the first K picks of `order` under Plackett-Luce."""
    remaining = np.ones(s.size, dtype=bool)
    loss, g = 0.0, np.zeros_like(s)
    for k in range(K):
        i = order[k]
        idx = np.flatnonzero(remaining)
        z = s[idx] - s[idx].max()
        p = np.exp(z) / np.exp(z).sum()
        loss += -(s[i] - s[idx].max()) + np.log(np.exp(z).sum())
        g[idx] += p
        g[i] -= 1.0
        remaining[i] = False
    return loss, g


def pl_loss(c_hat, c, K, temp):
    """Top-K (most expensive) + bottom-K (cheapest) Plackett-Luce NLL; temp in $/MWh."""
    s = c_hat / temp
    lt, gt = _pl_side(s, np.argsort(-c), K)
    lb, gb = _pl_side(-s, np.argsort(c), K)
    return lt + lb, (gt - gb) / temp


class Oracle:
    """Cached argmin of c^T p over the day's feasible set (net exchange p, + charge)."""

    def __init__(self, spec: BatterySpec):
        self.spec = spec
        self.calls = 0
        self.seconds = 0.0

    def __call__(self, cost, e0):
        t0 = time.perf_counter()
        p = solve(cost, e0, self.spec, 0.0, mode="auto")
        self.calls += 1
        self.seconds += time.perf_counter() - t0
        return p


def spo_loss(c_hat, c, p_star, z_star, e0, oracle):
    cost = 2 * c_hat - c
    p_t = oracle(cost, e0)
    loss = -float(cost @ p_t) + 2 * float(c_hat @ p_star) - z_star
    return loss, 2 * (p_star - p_t)


# -------------------------------------------------------------- trainer
@dataclass
class TrainConfig:
    weights: dict                         # e.g. {"spo": 1.0} or {"mse": 1.0, "spo": 0.3, "pl": 1.0}
    kappa: float = 0.0                    # anchor to the initial parameters
    ridge: float = 0.0                    # L2 on w (normalized units)
    ridge_alpha: float = 0.0              # if > 0: L2 equivalent to sklearn Ridge(alpha) on the mse term
    day_norm: bool = False
    e0_mode: str = "mix"                  # empty | full | mix | trajectory
    pl_k: int = 4
    pl_temp: float = 0.25                 # relative to the day's scale s_d
    lr: float = 0.02
    batch_days: int = 16
    max_epochs: int = 40
    patience: int = 8
    holdout_frac: float = 0.15
    seed: int = 0


def e0_states(mode: str, n: int, traj=None):
    if mode == "empty":
        return [np.zeros(n)]
    if mode == "full":
        return [np.full(n, 5.0)]
    if mode == "mix":
        return [np.zeros(n), np.full(n, 2.5), np.full(n, 5.0)]
    if mode == "trajectory":
        return [np.asarray(traj, dtype=float)]
    raise ValueError(mode)


def policy_trajectory(model: LinearModel, T: DayTensor, spec: BatterySpec) -> np.ndarray:
    """Start-of-day energy when the initial model's PTO policy runs through the days in order."""
    from ..battery.model import repair, simulate
    P = model.predict(T)
    e, out = 5.0, np.zeros(len(T.days))
    for k in range(len(T.days)):
        out[k] = e
        p = repair(solve(P[k], e, spec), e, spec)
        e = float(simulate(p, e, spec)[-1])
    return out


def regret(model: LinearModel, T: DayTensor, spec: BatterySpec, E0, pstars) -> float:
    """Mean realized regret ($/day): cost of the predicted-price plan minus the optimal cost."""
    P = model.predict(T)
    tot = 0.0
    for e0s, (ps, zs) in zip(E0, pstars):
        for k in range(len(T.days)):
            p = solve(P[k], e0s[k], spec)
            tot += float(T.C[k] @ p) - zs[k]
    return tot / (len(T.days) * len(E0))


def _pstars(T, E0, oracle):
    out = []
    for e0s in E0:
        ps = np.stack([oracle(T.C[k], e0s[k]) for k in range(len(T.days))])
        out.append((ps, np.einsum("ij,ij->i", T.C, ps)))
    return out


def _objective_parts(model, T, cfg, E0, pstars, oracle, need_grad=True):
    """Per-term mean losses and gradients w.r.t. (w, b) on the days of T."""
    Z = (T.Xraw - model.x_mean) / model.x_scale
    C_hat = Z @ model.w + model.b + T.level[:, None]
    n = len(T.days)
    parts, grads = {}, {}
    sd = T.scale if cfg.day_norm else np.ones(n)
    if "mse" in cfg.weights:
        G = 2 * (C_hat - T.C) / 24 / sd[:, None] ** 2
        parts["mse"] = float(np.mean(np.mean((C_hat - T.C) ** 2, axis=1) / sd ** 2))
        grads["mse"] = G / n
    if "spo" in cfg.weights:
        L, G = 0.0, np.zeros_like(C_hat)
        for e0s, (ps, zs) in zip(E0, pstars):
            for k in range(n):
                l, g = spo_loss(C_hat[k], T.C[k], ps[k], zs[k], e0s[k], oracle)
                L += l / sd[k]
                G[k] += g / sd[k]
        parts["spo"] = L / (n * len(E0))
        grads["spo"] = G / (n * len(E0))
    if "pl" in cfg.weights:
        L, G = 0.0, np.zeros_like(C_hat)
        for k in range(n):
            l, g = pl_loss(C_hat[k], T.C[k], cfg.pl_k, cfg.pl_temp * T.scale[k])
            L += l
            G[k] = g
        parts["pl"] = L / n
        grads["pl"] = G / n
    if not need_grad:
        return parts, None
    out = {}
    for key, G in grads.items():
        out[key] = (np.einsum("dtf,dt->f", Z, G), float(G.sum()))
    return parts, out


def _train_phase(init: LinearModel, T: DayTensor, cfg: TrainConfig, spec, epochs, Tval=None,
                 traj=None, traj_val=None, norms=None):
    """Adam from `init` for `epochs` epochs. If Tval is given, track hold-out regret each epoch."""
    rng = np.random.default_rng(cfg.seed)
    oracle = Oracle(spec)
    E0 = e0_states(cfg.e0_mode, len(T.days), traj)
    pst = _pstars(T, E0, oracle)
    if norms is None:
        p0, _ = _objective_parts(init, T, cfg, E0, pst, oracle, need_grad=False)
        norms = {k: max(abs(v), 1e-12) for k, v in p0.items()}
    ridge_eff = cfg.ridge
    if cfg.ridge_alpha > 0:
        mse_raw0 = float(np.mean((init.predict(T) - T.C) ** 2))
        ridge_eff = cfg.ridge_alpha * cfg.weights.get("mse", 0.0) / (24 * len(T.days) * mse_raw0)
    if Tval is not None:
        E0v = e0_states(cfg.e0_mode, len(Tval.days), traj_val)
        pstv = _pstars(Tval, E0v, oracle)
    m = LinearModel(init.w.copy(), init.b, init.x_mean, init.x_scale, groups=init.groups)
    theta0 = np.r_[init.w, init.b]
    mom, vel = np.zeros_like(theta0), np.zeros_like(theta0)
    hist = {"epoch": [], "objective": [], **{f"train_{k}": [] for k in cfg.weights},
            "train_rmse": [], "holdout_regret": [], "holdout_rmse": []}
    best = (np.inf, 0, theta0.copy())
    step = 0
    n = len(T.days)

    def record(ep):
        parts, _ = _objective_parts(m, T, cfg, E0, pst, oracle, need_grad=False)
        th = np.r_[m.w, m.b]
        obj = sum(cfg.weights[k] * parts[k] / norms[k] for k in parts) + ridge_eff * float(m.w @ m.w) \
            + 0.5 * cfg.kappa * float((th - theta0) @ (th - theta0))
        hist["epoch"].append(ep)
        hist["objective"].append(obj)
        for k in parts:
            hist[f"train_{k}"].append(parts[k] / norms[k])
        hist["train_rmse"].append(float(np.sqrt(np.mean((m.predict(T) - T.C) ** 2))))
        if Tval is not None:
            r = regret(m, Tval, spec, E0v, pstv)
            hist["holdout_regret"].append(r)
            hist["holdout_rmse"].append(float(np.sqrt(np.mean((m.predict(Tval) - Tval.C) ** 2))))
            return r
        return None

    r0 = record(0)
    if r0 is not None:
        best = (r0, 0, np.r_[m.w, m.b].copy())
    for ep in range(1, epochs + 1):
        order = rng.permutation(n)
        for s in range(0, n, cfg.batch_days):
            idx = order[s:s + cfg.batch_days]
            Tb = T.sub(idx)
            E0b = [e[idx] for e in E0]
            pstb = [(ps[idx], zs[idx]) for ps, zs in pst]
            _, grads = _objective_parts(m, Tb, cfg, E0b, pstb, oracle)
            th = np.r_[m.w, m.b]
            g = np.zeros_like(th)
            for k, (gw, gb) in grads.items():
                g += cfg.weights[k] / norms[k] * np.r_[gw, gb]
            g[:-1] += 2 * ridge_eff * m.w
            g += cfg.kappa * (th - theta0)
            step += 1
            mom = 0.9 * mom + 0.1 * g
            vel = 0.999 * vel + 0.001 * g * g
            th = th - cfg.lr * (mom / (1 - 0.9 ** step)) / (np.sqrt(vel / (1 - 0.999 ** step)) + 1e-8)
            m.w, m.b = th[:-1], float(th[-1])
        r = record(ep)
        if r is not None:
            if r < best[0] - 1e-9:
                best = (r, ep, np.r_[m.w, m.b].copy())
            elif ep - best[1] >= cfg.patience:
                break
    hist["oracle_calls"] = oracle.calls
    hist["oracle_seconds"] = oracle.seconds
    return m, hist, best, norms


def train_dfl(init_fn, T: DayTensor, cfg: TrainConfig, spec: BatterySpec, name="dfl"):
    """Two-phase training. init_fn(T_sub) -> LinearModel fitted on T_sub only (no hold-out leakage).

    Phase 1: train on the first (1 - holdout_frac) days, pick the epoch with the lowest realized
             regret on the last holdout_frac days (chronological).
    Phase 2: refit from init_fn(all days) for that many epochs on all training days.
    Returns (refit model, inner model at best epoch, log).
    """
    t0 = time.perf_counter()
    n = len(T.days)
    n_hold = max(7, int(round(cfg.holdout_frac * n)))
    Tin, Tho = T.sub(np.arange(n - n_hold)), T.sub(np.arange(n - n_hold, n))
    init_in = init_fn(Tin)
    traj_in = traj_ho = traj_all = None
    if cfg.e0_mode == "trajectory":
        traj_all = policy_trajectory(init_fn(T), T, spec)
        traj_in, traj_ho = policy_trajectory(init_in, Tin, spec), traj_all[n - n_hold:]
    m_in, h1, best, norms = _train_phase(init_in, Tin, cfg, spec, cfg.max_epochs, Tho, traj_in, traj_ho)
    inner = LinearModel(best[2][:-1].copy(), float(best[2][-1]), init_in.x_mean, init_in.x_scale,
                        groups=init_in.groups, name=name + "_inner")
    E = best[1]
    init_all = init_fn(T)
    if E > 0:
        m_all, h2, _, _ = _train_phase(init_all, T, cfg, spec, E, traj=traj_all)
    else:
        m_all, h2 = init_all, {"epoch": [0], "note": "best epoch 0: refit = initial model"}
    m_all.name = name
    log = {"name": name, "config": cfg.__dict__, "train_days": n, "inner_days": n - n_hold,
           "holdout_days": n_hold, "best_epoch": E, "best_holdout_regret": best[0],
           "initial_holdout_regret": h1["holdout_regret"][0], "loss_norms": norms,
           "phase1_curve": h1, "phase2_curve": h2, "fit_s": time.perf_counter() - t0}
    m_all.log = log
    inner.log = {"best_epoch": E}
    return m_all, inner, log


class InitFn:
    """Picklable initial-model factory, always fitted on the tensor it is given."""

    def __init__(self, kind, alpha):
        self.kind, self.alpha = kind, alpha

    def __call__(self, T):
        xm, xs = fit_scaler(T)
        r = fit_ridge(T, self.alpha, xm, xs)
        if self.kind == "ridge":
            return r
        if self.kind == "ens":
            return average_models([fit_mean7_linear(T, xm, xs), r], name="ens_init")
        raise ValueError(self.kind)
