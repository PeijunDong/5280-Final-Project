"""Unit and boundary tests for the shared modules and the Method 1 policy.

    .venv/bin/python -m pytest -q tests
"""
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.battery.model import LOSSLESS, LOSSY, S_MAX, repair, simulate, violation
from src.data.features import clean, hourly_features, daily_features
from src.data.loader import N_HISTORY, daily_inputs, load_all
from src.evaluation.evaluator import oracle, run
from src.methods.traditional_pto.experiment import cached_scheduler
from src.methods.traditional_pto.policy import schedule_day
from src.models.predictors import PredictorConfig, fit_predictor, predict_day
from src.optimization.solvers import objective, solve

rng = np.random.default_rng(0)


@pytest.fixture(scope="module")
def data():
    return load_all()


# ------------------------------------------------------------------ data
def test_data_shapes_and_history_order(data):
    assert data.n_days == 7 + 366
    di = daily_inputs(data, 10)
    assert di.net_load_forecast.shape == (24, 1)
    assert di.past_realized_da_prices.shape == (24, 7)
    np.testing.assert_array_equal(di.past_realized_da_prices[:, 0], data.price[9])   # yesterday first
    np.testing.assert_array_equal(di.past_realized_da_prices[:, 6], data.price[3])   # 7 days ago last
    assert (di.month, di.day) == (int(data.month[10]), int(data.day[10]))


def test_features_do_not_use_same_day_realized(data):
    """Changing today's realized price/load must not change today's features."""
    i = 100
    a = clean(*daily_inputs(data, i).as_args(0, 0)[:3], *daily_inputs(data, i).as_args(0, 0)[5:])
    X1 = hourly_features(*a)
    data2 = load_all()
    data2.price[i] += 1000.0
    data2.load[i] += 1000.0
    b = clean(*daily_inputs(data2, i).as_args(0, 0)[:3], *daily_inputs(data2, i).as_args(0, 0)[5:])
    np.testing.assert_array_equal(X1, hourly_features(*b))
    np.testing.assert_array_equal(daily_features(*a), daily_features(*b))


# --------------------------------------------------------------- battery
@pytest.mark.parametrize("spec", [LOSSLESS, LOSSY])
def test_repair_always_feasible(spec):
    for _ in range(300):
        p = rng.normal(0, 4, 24)
        e0 = rng.uniform(0, S_MAX)
        q = repair(p, e0, spec)
        assert violation(q, e0, spec) == 0.0


@pytest.mark.parametrize("spec", [LOSSLESS, LOSSY])
def test_repair_handles_garbage(spec):
    for bad in [np.full(24, np.nan), np.full(24, np.inf), np.zeros(5)]:
        q = repair(bad, 2.0, spec)
        assert q.shape == (24,) and np.all(np.isfinite(q)) and violation(q, 2.0, spec) == 0.0


def test_violation_detects_problems():
    assert violation(np.full(24, 2.6), 0.0, LOSSLESS) > 0          # power limit
    assert violation(np.r_[2.5, 2.5, 2.5, np.zeros(21)], 0, LOSSLESS) > 0   # capacity
    assert violation(np.r_[-1.0, np.zeros(23)], 0.5, LOSSLESS) > 0  # below zero
    assert violation(np.zeros(23), 0.5, LOSSLESS) == float("inf")   # wrong shape


def test_lossy_dynamics():
    s = simulate(np.r_[1.0, -1.0, np.zeros(22)], 2.0, LOSSY)
    assert s[1] == pytest.approx(2.95)
    assert s[2] == pytest.approx(2.95 - 1 / 0.95)


# ------------------------------------------------------------- optimizer
def brute_force_lossless(prices, e0):
    """Tiny horizon check by dense grid on energy levels (step 0.5)."""
    levels = np.arange(0, 5.01, 0.5)
    H = len(prices)
    best = {round(e0, 6): 0.0}
    for t in range(H):
        nxt = {}
        for s, val in best.items():
            for s2 in levels:
                p = s2 - s
                if abs(p) <= 2.5 + 1e-9:
                    v = val - prices[t] * p
                    if v > nxt.get(round(s2, 6), -np.inf):
                        nxt[round(s2, 6)] = v
        best = nxt
    return max(best.values())


def test_lp_matches_brute_force():
    for _ in range(5):
        prices = rng.normal(30, 20, 5)
        p = solve(prices, 2.5, LOSSLESS)
        assert objective(p, prices, 2.5, LOSSLESS) >= brute_force_lossless(prices, 2.5) - 1e-6


def test_auto_matches_full_milp_including_negative_prices():
    for _ in range(20):
        prices = rng.normal(10, 30, 24)        # many negative hours
        e0 = rng.uniform(0, 5)
        v = rng.uniform(0, 40)
        pa = solve(prices, e0, LOSSY, v, mode="auto")
        pm = solve(prices, e0, LOSSY, v, mode="milp")
        assert objective(pa, prices, e0, LOSSY, v) == pytest.approx(objective(pm, prices, e0, LOSSY, v), abs=1e-5)
        assert violation(repair(pa, e0, LOSSY), e0, LOSSY) == 0.0


def test_lp_relaxation_is_not_exact_with_negative_prices():
    """With strongly negative prices the relaxation 'burns' energy, which the real battery cannot."""
    prices = np.full(24, -50.0)
    p_relax = solve(prices, 5.0, LOSSY, mode="lp")    # net exchange from the relaxed model
    p_exact = solve(prices, 5.0, LOSSY, mode="milp")
    # replay both under the true dynamics
    obj_exact = objective(repair(p_exact, 5.0, LOSSY), prices, 5.0, LOSSY)
    relaxed_claimed = objective(p_relax, prices, 5.0, LOSSY)
    assert obj_exact <= relaxed_claimed + 1e-6
    assert violation(p_exact, 5.0, LOSSY) <= 1e-7


def test_terminal_value_holds_energy():
    prices = np.full(24, 30.0)
    assert np.allclose(solve(prices, 5.0, LOSSLESS, terminal_value=0.0).sum(), -5.0)  # sells everything
    assert np.allclose(solve(prices, 5.0, LOSSLESS, terminal_value=40.0).sum(), 0.0)   # keeps it


# ------------------------------------------------------------- predictors
@pytest.mark.parametrize("cfg", [
    dict(name="r", kind="ridge", layout="hourly", params={"alpha": 10}),
    dict(name="rb", kind="ridge", layout="daily", params={"alpha": 10}),
    dict(name="h", kind="hgb", layout="hourly", params={"max_iter": 20}),
    dict(name="hb", kind="hgb", layout="daily", params={"max_iter": 10}),
    dict(name="m", kind="mlp", layout="hourly", params={"max_iter": 50}),
])
def test_numpy_inference_matches_sklearn(data, cfg):
    from sklearn.linear_model import Ridge  # noqa: F401  (sklearn only used for the reference)
    from src.models.predictors import build_dataset
    c = PredictorConfig.from_dict(cfg)
    train = list(range(N_HISTORY, 120))
    m = fit_predictor(c, data, train)
    test_days = [130, 200]
    X, _ = build_dataset(data, test_days, c.layout, c.groups, c.target_mode)
    Xs = (X - m["x_mean"]) / m["x_scale"]
    ours = np.concatenate([predict_day(m, data, i) for i in test_days])
    level = np.repeat([data.price[i - 7:i].mean() for i in test_days], 24)
    if c.kind == "hgb":
        ref = np.column_stack([sk.predict(Xs) for sk in m["_sk_models"]]).reshape(-1) + level
        np.testing.assert_allclose(ours, ref, rtol=1e-9, atol=1e-8)
    assert np.all(np.isfinite(ours))


# ------------------------------------------------------------------ policy
@pytest.mark.parametrize("spec", [LOSSLESS, LOSSY])
@pytest.mark.parametrize("tv", [{"mode": "none"}, {"mode": "fixed", "value": 25.0},
                                {"mode": "adaptive", "reference": "morning", "kappa": 0.9},
                                {"mode": "lookahead"}])
def test_cached_scheduler_equals_live_policy(data, spec, tv):
    m = fit_predictor(PredictorConfig.from_dict(dict(name="r", kind="ridge", params={"alpha": 100})),
                      data, list(range(N_HISTORY, 150)))
    days = list(range(150, 165))
    live = run(lambda *a: schedule_day(m, spec, tv, *a), data, days, spec)
    preds = {i: predict_day(m, data, i) for i in days}
    cached = run(cached_scheduler(preds, days, data, spec, tv), data, days, spec)
    assert not live.failed and not cached.failed
    assert live.total == pytest.approx(cached.total, abs=1e-6)


@pytest.mark.parametrize("spec", [LOSSLESS, LOSSY])
def test_policy_boundaries(data, spec):
    m = fit_predictor(PredictorConfig.from_dict(dict(name="p", kind="persistence")), data, [])
    args = list(daily_inputs(data, 50).as_args(0.0, 0))
    for e0 in [0.0, S_MAX, 1e-12, S_MAX - 1e-12]:
        args[3] = e0
        out = schedule_day(m, spec, {"mode": "fixed", "value": 30}, *args)
        assert out.shape == (24, 1) and violation(out, e0, spec) == 0.0
    # negative-price day, corrupted inputs, NaN history: still feasible, never raises
    args[3] = 2.0
    args[8] = -np.abs(args[8]) - 10
    assert violation(schedule_day(m, spec, {"mode": "none"}, *args), 2.0, spec) == 0.0
    args[8] = np.full((24, 7), np.nan)
    assert violation(schedule_day(m, spec, {"mode": "none"}, *args), 2.0, spec) == 0.0
    args[5] = "garbage"
    assert violation(schedule_day(m, spec, {"mode": "none"}, *args), 2.0, spec) == 0.0


def test_last_day_sells_everything(data):
    m = fit_predictor(PredictorConfig.from_dict(dict(name="p", kind="persistence")), data, [])
    args = list(daily_inputs(data, 250).as_args(S_MAX, 0))      # days_remaining = 0
    out = schedule_day(m, LOSSLESS, {"mode": "fixed", "value": 1000.0}, *args)
    assert simulate(out, S_MAX, LOSSLESS)[-1] < 1e-6


def test_oracle_upper_bounds_policy(data):
    days = list(range(200, 230))
    m = fit_predictor(PredictorConfig.from_dict(dict(name="p", kind="persistence")), data, [])
    for spec in (LOSSLESS, LOSSY):
        r = run(lambda *a: schedule_day(m, spec, {"mode": "none"}, *a), data, days, spec)
        assert oracle(data, days, spec)[0] >= r.total - 1e-6


def test_ensemble_is_weighted_mean_and_survives_save(data, tmp_path):
    from src.models.predictors import load_model, save_model
    cfg = PredictorConfig.from_dict(dict(name="e", kind="ensemble", params={"members": [
        dict(name="a", kind="persistence", rule="mean7"),
        dict(name="b", kind="hgb", layout="hourly", target_mode="raw", params={"max_iter": 10})]}))
    m = fit_predictor(cfg, data, list(range(N_HISTORY, 100)))
    save_model(m, tmp_path / "e.npz")
    m2 = load_model(tmp_path / "e.npz")
    i = 150
    a = data.price[i - 7:i].mean(axis=0)
    b = predict_day({k[4:]: v for k, v in m2.items() if k.startswith("m1__")}, data, i)
    np.testing.assert_allclose(predict_day(m2, data, i), 0.5 * (a + b))
    np.testing.assert_allclose(predict_day(m, data, i), predict_day(m2, data, i))
