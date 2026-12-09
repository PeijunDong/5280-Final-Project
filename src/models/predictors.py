"""Price predictors for Traditional Predict-then-Optimize (training side, scikit-learn).

Each predictor is trained by minimizing squared prediction error (MSE), then
exported to plain arrays (see inference.py) so the scheduler needs only NumPy.

Model families:
  persistence  yesterday / same hour last week / 7-day hourly mean (no training)
  ridge        sklearn Ridge
  hgb          sklearn HistGradientBoostingRegressor (replaces XGBoost/LightGBM per whitelist)
  mlp          sklearn MLPRegressor (ReLU, Adam)

Layouts: 'hourly' (A: one sample per hour) or 'daily' (B: one sample per day, 24 outputs).
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler

from ..data.features import ALL_GROUPS, clean, daily_features, hourly_features, price_level
from ..data.loader import MarketData, daily_inputs
from .inference import predict_prices


@dataclass
class PredictorConfig:
    name: str
    kind: str                       # persistence | ridge | hgb | mlp
    layout: str = "hourly"          # hourly | daily
    groups: tuple = ALL_GROUPS
    target_mode: str = "level"      # raw | level
    rule: str = "yesterday"         # persistence only
    params: dict = field(default_factory=dict)
    seed: int = 0

    @staticmethod
    def from_dict(d: dict) -> "PredictorConfig":
        d = dict(d)
        if "groups" in d:
            d["groups"] = tuple(d["groups"])
        return PredictorConfig(**d)


def day_arrays(data: MarketData, i: int):
    """Cleaned official inputs for day index i (history = days i-1..i-7)."""
    di = daily_inputs(data, i)
    return clean(di.month, di.day, di.weekday, di.net_load_forecast, di.past_net_load_forecasts,
                 di.past_realized_net_load, di.past_realized_da_prices)


def build_dataset(data: MarketData, days, layout: str, groups, target_mode: str):
    """X, y for the given day indices. Hourly: (24n, F), (24n,). Daily: (n, F), (n, 24)."""
    Xs, ys = [], []
    for i in days:
        month, day, wk, f, pf, pl, pp = day_arrays(data, i)
        y = data.price[i] - (price_level(pp) if target_mode == "level" else 0.0)
        if layout == "hourly":
            Xs.append(hourly_features(month, day, wk, f, pf, pl, pp, groups))
            ys.append(y)
        else:
            Xs.append(daily_features(month, day, wk, f, pf, pl, pp, groups))
            ys.append(y)
    if layout == "hourly":
        return np.concatenate(Xs), np.concatenate(ys)
    return np.stack(Xs), np.stack(ys)


def _export_hgb(models, n_outputs):
    feat, thr, left, right, leaf, value, roots, outs, base = [], [], [], [], [], [], [], [], []
    offset = 0
    for j, m in enumerate(models):
        base.append(float(np.asarray(m._baseline_prediction).reshape(-1)[0]))
        for it in m._predictors:
            nodes = it[0].nodes
            feat.append(nodes["feature_idx"].astype(np.int64))
            thr.append(nodes["num_threshold"].astype(float))
            left.append(nodes["left"].astype(np.int64) + offset)
            right.append(nodes["right"].astype(np.int64) + offset)
            leaf.append(nodes["is_leaf"].astype(bool))
            value.append(nodes["value"].astype(float))
            roots.append(offset)
            outs.append(j)
            offset += len(nodes)
    return {"feature": np.concatenate(feat), "threshold": np.concatenate(thr),
            "left": np.concatenate(left), "right": np.concatenate(right),
            "is_leaf": np.concatenate(leaf), "value": np.concatenate(value),
            "tree_root": np.array(roots, dtype=np.int64), "tree_output": np.array(outs, dtype=np.int64),
            "baseline": np.array(base), "n_outputs": np.array([n_outputs])}


def _rmse(a, b):
    return float(np.sqrt(np.mean((np.asarray(a) - np.asarray(b)) ** 2)))


def _fit_mlp_chronological(p: dict, X, y, n_inner_train: int, seed: int):
    """Train an MLP epoch by epoch with a CHRONOLOGICAL hold-out for early stopping.

    sklearn's built-in early_stopping holds out a random subset of samples, i.e. a random
    split of a time series. Here the last training days form the hold-out instead. Rows of X
    are in chronological order (24 rows per day for the hourly layout), so the first
    n_inner_train rows are the earliest days. Returns the model at the best hold-out epoch
    plus the full per-epoch training history.
    """
    import copy
    import warnings
    from sklearn.exceptions import ConvergenceWarning
    max_epochs = int(p.pop("max_epochs", 500))
    patience = int(p.pop("patience", 30))
    for k in ("max_iter", "early_stopping", "validation_fraction", "n_iter_no_change"):
        p.pop(k, None)
    Xa, ya, Xv, yv = X[:n_inner_train], y[:n_inner_train], X[n_inner_train:], y[n_inner_train:]
    m = MLPRegressor(**p, max_iter=1, warm_start=True, shuffle=True, early_stopping=False,
                     random_state=seed, tol=0.0)
    hist = {"epoch": [], "train_loss_sklearn": [], "train_rmse": [], "holdout_rmse": []}
    best = (np.inf, 0, None)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConvergenceWarning)
        for ep in range(1, max_epochs + 1):
            m.fit(Xa, ya)
            hist["epoch"].append(ep)
            hist["train_loss_sklearn"].append(float(m.loss_))      # 0.5*MSE + L2 term, as sklearn reports
            hist["train_rmse"].append(_rmse(m.predict(Xa), ya))
            v = _rmse(m.predict(Xv), yv)
            hist["holdout_rmse"].append(v)
            if v < best[0]:
                best = (v, ep, (copy.deepcopy(m.coefs_), copy.deepcopy(m.intercepts_)))
            elif ep - best[1] >= patience:
                break
    m.coefs_, m.intercepts_ = best[2]
    hist.update(best_epoch=best[1], best_holdout_rmse=best[0], epochs_run=len(hist["epoch"]),
                n_inner_train_rows=int(n_inner_train), n_holdout_rows=int(len(Xv)))
    return m, hist


def fit_predictor(cfg: PredictorConfig, data: MarketData, train_days) -> dict:
    """Fit on train_days only and return the exported array dict.

    The key "_train_log" (dropped on save) records the training process: sample counts,
    fit time, in-sample RMSE and, for iterative models, per-iteration curves.
    """
    import time
    t0 = time.perf_counter()
    train_days = list(train_days)
    meta = {"kind": np.array([cfg.kind if cfg.kind != "ridge" else "linear"]),
            "layout": np.array([cfg.layout]), "target_mode": np.array([cfg.target_mode]),
            "groups": np.array([",".join(cfg.groups)]), "name": np.array([cfg.name])}
    log = {"name": cfg.name, "kind": cfg.kind, "layout": cfg.layout, "groups": list(cfg.groups),
           "target_mode": cfg.target_mode, "params": cfg.params if cfg.kind != "ensemble" else None,
           "seed": cfg.seed, "train_days": len(train_days),
           "train_first_day_index": train_days[0] if train_days else None,
           "train_last_day_index": train_days[-1] if train_days else None}
    if cfg.kind == "ensemble":
        members = cfg.params["members"]
        w = np.asarray(cfg.params.get("weights", [1.0 / len(members)] * len(members)), dtype=float)
        out = {"kind": np.array(["ensemble"]), "name": np.array([cfg.name]),
               "n_members": np.array([len(members)]), "weights": w / w.sum()}
        log["members"] = []
        for j, mc in enumerate(members):
            sub = fit_predictor(PredictorConfig.from_dict(dict(mc, seed=cfg.seed)), data, train_days)
            log["members"].append(sub.get("_train_log"))
            out.update({f"m{j}__{k}": v for k, v in sub.items() if not k.startswith("_")})
        log["weights"] = (w / w.sum()).tolist()
        log["fit_s"] = time.perf_counter() - t0
        out["_train_log"] = log
        return out
    if cfg.kind == "persistence":
        meta["kind"] = np.array(["persistence"])
        meta["rule"] = np.array([cfg.rule])
        log.update(rule=cfg.rule, fit_s=0.0, note="no trainable parameters")
        meta["_train_log"] = log
        return meta
    X, y = build_dataset(data, train_days, cfg.layout, cfg.groups, cfg.target_mode)
    scaler = StandardScaler().fit(X)          # fitted on the training split only
    Xs = scaler.transform(X)
    out = dict(meta, x_mean=scaler.mean_, x_scale=scaler.scale_)
    log.update(n_samples=int(X.shape[0]), n_features=int(X.shape[1]),
               n_outputs=int(1 if y.ndim == 1 else y.shape[1]))
    if cfg.kind == "ridge":
        m = Ridge(alpha=cfg.params.get("alpha", 10.0)).fit(Xs, y)
        out.update(coef=m.coef_.T, intercept=np.asarray(m.intercept_, dtype=float))
        fitted = m.predict(Xs)
    elif cfg.kind == "mlp":
        p = {"hidden_layer_sizes": (64, 32), "alpha": 1e-2, "learning_rate_init": 1e-3,
             "max_epochs": 500, "patience": 30, "holdout_fraction": 0.15}
        p.update(cfg.params)
        p["hidden_layer_sizes"] = tuple(p["hidden_layer_sizes"])
        frac = float(p.pop("holdout_fraction"))
        n_hold_days = max(7, int(round(frac * len(train_days))))
        rows_per_day = 24 if cfg.layout == "hourly" else 1
        n_inner = (len(train_days) - n_hold_days) * rows_per_day
        m, hist = _fit_mlp_chronological(p, Xs, y, n_inner, cfg.seed)
        out["n_layers"] = np.array([len(m.coefs_)])
        for k, (W, b) in enumerate(zip(m.coefs_, m.intercepts_)):
            out[f"W{k}"], out[f"b{k}"] = W, b
        log["curve"] = hist
        log["holdout_days"] = n_hold_days
        fitted = m.predict(Xs)
    elif cfg.kind == "hgb":
        p = {"max_iter": 300, "learning_rate": 0.05, "max_leaf_nodes": 15, "min_samples_leaf": 20,
             "l2_regularization": 1.0, "early_stopping": False, "random_state": cfg.seed}
        p.update(cfg.params)
        ys = y[:, None] if y.ndim == 1 else y
        models = [HistGradientBoostingRegressor(**p).fit(Xs, ys[:, j]) for j in range(ys.shape[1])]
        out.update(_export_hgb(models, ys.shape[1]))
        out["_sk_models"] = models  # kept in memory for equivalence tests / curves; dropped on save
        staged = [np.column_stack(s) for s in zip(*[mm.staged_predict(Xs) for mm in models])]
        log["curve"] = {"iteration": list(range(1, len(staged) + 1)),
                        "train_rmse": [_rmse(s.reshape(ys.shape), ys) for s in staged]}
        fitted = np.column_stack([mm.predict(Xs) for mm in models]).reshape(y.shape)
    else:
        raise ValueError(cfg.kind)
    log["train_rmse_target"] = _rmse(fitted, y)
    log["fit_s"] = time.perf_counter() - t0
    out["_train_log"] = log
    return out


def save_model(model: dict, path):
    np.savez(path, **{k: v for k, v in model.items() if not k.startswith("_")})


def load_model(path) -> dict:
    with np.load(path, allow_pickle=False) as z:
        return {k: z[k] for k in z.files}


def predict_day(model: dict, data: MarketData, i: int) -> np.ndarray:
    return predict_prices(model, *day_arrays(data, i))
