"""Tests for the decision-focused / ranking linear trainers (src/models/linear_dfl.py)."""
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.battery.model import LOSSLESS, LOSSY
from src.data.loader import load_all
from src.models.inference import predict_prices
from src.models.linear_dfl import (Oracle, TrainConfig, average_models, build_tensor, fit_mean7_linear,
                                   fit_ridge, fit_scaler, fit_shape, pl_loss, spo_loss, train_dfl)
from src.models.predictors import day_arrays


@pytest.fixture(scope="module")
def setup():
    d = load_all()
    T = build_tensor(d, range(7, 120))
    xm, xs = fit_scaler(T)
    return d, T, xm, xs


def test_exports_match_inference_including_shape_recentering(setup):
    d, T, xm, xs = setup
    for m in (fit_ridge(T, 1000, xm, xs), fit_shape(T, 1000, xm, xs),
              average_models([fit_ridge(T, 1000, xm, xs), fit_mean7_linear(T, xm, xs)])):
        for k in (0, 50, 100):
            ours = predict_prices(m.export(), *day_arrays(d, T.days[k]))
            np.testing.assert_allclose(ours, m.predict(T.sub([k]))[0], atol=1e-9)


def test_mean7_is_exactly_linear(setup):
    d, T, xm, xs = setup
    np.testing.assert_allclose(fit_mean7_linear(T, xm, xs).predict(T), T.mean7, atol=1e-5)


def test_pl_gradient_matches_finite_differences(setup):
    _, T, _, _ = setup
    rng = np.random.default_rng(1)
    c, ch = T.C[10], T.C[10] + rng.normal(0, 10, 24)
    l, g = pl_loss(ch, c, 4, 5.0)
    fd = np.array([(pl_loss(ch + 1e-6 * e, c, 4, 5.0)[0] - pl_loss(ch - 1e-6 * e, c, 4, 5.0)[0]) / 2e-6
                   for e in np.eye(24)])
    np.testing.assert_allclose(g, fd, atol=1e-5)


@pytest.mark.parametrize("spec", [LOSSLESS, LOSSY])
def test_spo_plus_bounds_and_subgradient(setup, spec):
    """SPO+ >= regret >= 0, SPO+(c, c) = 0, and the subgradient inequality holds (convexity in c_hat)."""
    _, T, _, _ = setup
    rng = np.random.default_rng(2)
    o = Oracle(spec)
    for k in (5, 40, 90):
        c = T.C[k]
        for e0 in (0.0, 2.5, 5.0):
            ps = o(c, e0)
            zs = float(c @ ps)
            assert abs(spo_loss(c, c, ps, zs, e0, o)[0]) < 1e-6
            ch = c + rng.normal(0, 15, 24)
            l, g = spo_loss(ch, c, ps, zs, e0, o)
            reg = float(c @ o(ch, e0)) - zs
            assert l >= reg - 1e-6 >= -1e-6
            for _ in range(5):
                delta = rng.normal(0, 5, 24)
                assert spo_loss(ch + delta, c, ps, zs, e0, o)[0] >= l + g @ delta - 1e-5


def test_train_dfl_reduces_holdout_regret_and_logs(setup):
    d, T, _, _ = setup
    cfg = TrainConfig(weights={"spo": 1.0}, max_epochs=3, patience=3, e0_mode="empty")
    m, inner, log = train_dfl(lambda TT: fit_ridge(TT, 1000, *fit_scaler(TT)), T, cfg, LOSSLESS)
    assert log["best_holdout_regret"] <= log["initial_holdout_regret"] + 1e-9
    assert len(log["phase1_curve"]["holdout_regret"]) >= 2
    assert np.all(np.isfinite(m.w))
