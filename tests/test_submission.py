"""Checks on the built submission folder (run scripts/export_submission.py first)."""
import importlib.util
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
SUB = ROOT / "submission"
sys.path.insert(0, str(ROOT))

from src.battery.model import LOSSLESS, LOSSY, violation
from src.data.loader import daily_inputs, load_all
from src.methods.traditional_pto.policy import schedule_day
from src.models.predictors import load_model

pytestmark = pytest.mark.skipif(not (SUB / "models" / "lossy.npz").exists(), reason="submission not built")
RUNTIME = ["battery/model.py", "data/features.py", "models/inference.py",
           "optimization/solvers.py", "methods/traditional_pto/policy.py"]


def _entry(kind):
    spec = importlib.util.spec_from_file_location(f"sub_{kind}", SUB / f"schedule_{kind}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return getattr(mod, f"schedule_{kind}")


@pytest.mark.parametrize("rel", RUNTIME)
def test_runtime_copy_is_identical_to_src(rel):
    assert (SUB / "pto_runtime" / rel).read_bytes() == (ROOT / "src" / rel).read_bytes()


@pytest.mark.parametrize("kind,spec", [("lossless", LOSSLESS), ("lossy", LOSSY)])
def test_submission_matches_dev_policy(kind, spec):
    import json
    fn = _entry(kind)
    cfg = json.loads((SUB / "submission_config.json").read_text())["batteries"][kind]
    model = load_model(SUB / cfg["model_file"])
    data = load_all()
    for i, e0, dr in [(20, 5.0, 10), (120, 0.0, 3), (300, 2.3, 0)]:
        args = daily_inputs(data, i).as_args(e0, dr)
        a = fn(*args)
        b = schedule_day(model, spec, cfg["terminal_value"], *args)
        assert a.shape == (24, 1)
        np.testing.assert_allclose(a, b)


@pytest.mark.parametrize("kind,spec", [("lossless", LOSSLESS), ("lossy", LOSSY)])
def test_submission_accepts_alternative_input_formats(kind, spec):
    fn = _entry(kind)
    data = load_all()
    di = daily_inputs(data, 200)
    variants = [
        (np.float64(di.month), di.day, di.weekday, np.array([[2.0]]), np.int64(5),
         di.net_load_forecast.reshape(-1), di.past_net_load_forecasts, di.past_realized_net_load,
         di.past_realized_da_prices),
        (di.month, di.day, di.weekday, 2, 5, di.net_load_forecast.ravel().tolist(),
         di.past_net_load_forecasts.tolist(), di.past_realized_net_load.tolist(),
         di.past_realized_da_prices.tolist()),
    ]
    for v in variants:
        out = fn(*v)
        assert out.shape == (24, 1) and np.all(np.isfinite(out))
        assert violation(out, 2.0, spec) == 0.0
