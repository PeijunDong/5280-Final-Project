"""NumPy-only inference for exported price models (no pickles, no scikit-learn at runtime).

An exported model is a flat dict of arrays (saved with np.savez, loaded with
allow_pickle=False). Keys:
  kind            'persistence' | 'linear' | 'mlp' | 'hgb'
  layout          'hourly' | 'daily'
  target_mode     'raw' | 'level'
  groups          feature groups (comma-separated string)
  x_mean, x_scale standardization fitted on the training split only
  ... model-specific arrays (see below)

Pure NumPy; copied verbatim into the submission package.
"""
from __future__ import annotations

import numpy as np

from ..data.features import daily_features, hourly_features, price_level


def _s(z, key):
    return str(np.asarray(z[key]).reshape(-1)[0])


def _linear(z, X):
    return X @ z["coef"] + z["intercept"]


def _mlp(z, X):
    n = int(np.asarray(z["n_layers"]).reshape(-1)[0])
    h = X
    for i in range(n):
        h = h @ z[f"W{i}"] + z[f"b{i}"]
        if i < n - 1:
            h = np.maximum(h, 0.0)  # relu
    return h


def _hgb(z, X):
    """Sum of regression trees. Trees of output j are those with tree_output == j."""
    feat, thr, left, right, leaf, value = (z["feature"], z["threshold"], z["left"], z["right"],
                                           z["is_leaf"], z["value"])
    roots, outs = z["tree_root"], z["tree_output"]
    n_out = int(np.asarray(z["n_outputs"]).reshape(-1)[0])
    pred = np.tile(np.asarray(z["baseline"], dtype=float).reshape(1, -1), (X.shape[0], 1))
    rows = np.arange(X.shape[0])
    for root, j in zip(roots, outs):
        node = np.full(X.shape[0], root)
        active = ~leaf[node]
        while np.any(active):
            nd = node[active]
            go_left = X[rows[active], feat[nd]] <= thr[nd]
            node[active] = np.where(go_left, left[nd], right[nd])
            active = ~leaf[node]
        pred[:, j] += value[node]
    return pred if n_out > 1 else pred[:, 0]


def predict_prices(z, month, day, weekday, f, pf, pl, pp) -> np.ndarray:
    """24 predicted prices for one day from already-cleaned inputs."""
    kind = _s(z, "kind")
    if kind == "ensemble":
        n = int(np.asarray(z["n_members"]).reshape(-1)[0])
        w = np.asarray(z["weights"], dtype=float)
        preds = []
        for j in range(n):
            pre = f"m{j}__"
            sub = {k[len(pre):]: v for k, v in z.items() if k.startswith(pre)}
            preds.append(predict_prices(sub, month, day, weekday, f, pf, pl, pp))
        return np.tensordot(w, np.stack(preds), axes=1)
    if kind == "persistence":
        rule = _s(z, "rule")
        if rule == "yesterday":
            return pp[:, 0].copy()
        if rule == "last_week":
            return pp[:, 6].copy()
        if rule == "mean7":
            return pp.mean(axis=1)
        raise ValueError(rule)
    layout = _s(z, "layout")
    groups = tuple(g for g in _s(z, "groups").split(",") if g)
    if layout == "hourly":
        X = hourly_features(month, day, weekday, f, pf, pl, pp, groups)
    else:
        X = daily_features(month, day, weekday, f, pf, pl, pp, groups)[None, :]
    X = (X - z["x_mean"]) / z["x_scale"]
    y = {"linear": _linear, "mlp": _mlp, "hgb": _hgb}[kind](z, X)
    y = np.asarray(y, dtype=float).reshape(-1)
    if "recenter" in z and int(np.asarray(z["recenter"]).reshape(-1)[0]) == 1:
        y = y - y.mean()          # shape models: keep the intraday shape, take the level from history
    if _s(z, "target_mode") == "level":
        y = y + price_level(pp)
    return y
