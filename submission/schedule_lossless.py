"""Gradescope entry point for the LOSSLESS battery (eta_in = eta_out = 1).

Predict-then-optimize. The price model (NumPy arrays in models/lossless.npz) is one linear model:
a fixed-weight blend of the past-7-day hourly mean, a ridge regression (MSE) and an
SPO+-trained linear model (Method 2, scheme 1; weights in submission_config.json "predictor").
It forecasts today's 24 prices from the nine inputs. A linear program (SciPy HiGHS) then schedules
the battery against the forecast; a final repair step guarantees the power and energy limits.
Importing this file trains nothing and reads no data; the model is loaded on first call.
"""
import json
import os
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

from pto_runtime.battery.model import LOSSLESS  # noqa: E402
from pto_runtime.methods.traditional_pto.policy import schedule_day  # noqa: E402

_KIND = "lossless"
_STATE = {}


def _load():
    if not _STATE:
        import numpy as np
        try:
            with open(os.path.join(_HERE, "submission_config.json")) as fh:
                cfg = json.load(fh)["batteries"][_KIND]
            with np.load(os.path.join(_HERE, cfg["model_file"]), allow_pickle=False) as z:
                model = {k: z[k] for k in z.files}
            tv = cfg["terminal_value"]
        except Exception:  # missing/corrupt files: fall back to yesterday's prices, no terminal value
            model = {"kind": np.array(["persistence"]), "rule": np.array(["yesterday"])}
            tv = {"mode": "none"}
        _STATE.update(model=model, tv=tv)
    return _STATE["model"], _STATE["tv"]


def schedule_lossless(month, day, weekday, initial_energy, days_remaining,
                      net_load_forecast, past_net_load_forecasts,
                      past_realized_net_load, past_realized_da_prices):
    model, tv = _load()
    return schedule_day(model, LOSSLESS, tv, month, day, weekday, initial_energy, days_remaining,
                        net_load_forecast, past_net_load_forecasts,
                        past_realized_net_load, past_realized_da_prices)
