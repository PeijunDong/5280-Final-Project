"""Load the supplied CSV files into day-indexed arrays and build scheduler inputs.

The CSVs have one row per (day, hour). We reshape them into arrays of shape
(n_days, 24). Day index 0..6 is `initial_history.csv` (the seven days before the
training year); day 7.. is `training_data.csv`.

`DailyInputs` reproduces exactly the nine arguments the official evaluator passes
to the scheduler, so every experiment sees the same information the real
scheduler will see (no same-day realized load or price).
"""
from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = PROJECT_ROOT / "data"

COLUMNS = ["month", "day_of_month", "day_of_week", "hour",
           "da_net_load_forecast_mw", "realized_net_load_mw", "da_price_usd_per_mwh"]


@dataclass
class MarketData:
    """Day-indexed market data. All 2-D arrays have shape (n_days, 24)."""
    month: np.ndarray        # (n_days,)
    day: np.ndarray          # (n_days,)
    weekday: np.ndarray      # (n_days,)  1 = Sunday ... 7 = Saturday
    forecast: np.ndarray     # DA net-load forecast (MW)
    load: np.ndarray         # realized net load (MW)
    price: np.ndarray        # realized DA price ($/MWh)

    @property
    def n_days(self) -> int:
        return len(self.month)

    def slice(self, start: int, stop: int) -> "MarketData":
        return MarketData(self.month[start:stop], self.day[start:stop], self.weekday[start:stop],
                          self.forecast[start:stop], self.load[start:stop], self.price[start:stop])


def read_csv(path: Path) -> MarketData:
    with open(path, newline="") as fh:
        rows = list(csv.DictReader(fh))
    if len(rows) % 24:
        raise ValueError(f"{path}: row count {len(rows)} is not a multiple of 24")
    a = np.array([[float(r[c]) for c in COLUMNS] for r in rows]).reshape(-1, 24, len(COLUMNS))
    # sanity: hours 1..24 in order and calendar constant within a day
    if not np.all(a[:, :, 3] == np.arange(1, 25)):
        raise ValueError(f"{path}: hours are not 1..24 in order")
    for k in range(3):
        if not np.all(a[:, :, k] == a[:, :1, k]):
            raise ValueError(f"{path}: calendar column {COLUMNS[k]} changes within a day")
    return MarketData(a[:, 0, 0].astype(int), a[:, 0, 1].astype(int), a[:, 0, 2].astype(int),
                      a[:, :, 4], a[:, :, 5], a[:, :, 6])


def load_all(data_dir: Path = DATA_DIR) -> MarketData:
    """Initial history (7 days) followed by the training year, chronologically."""
    hist = read_csv(data_dir / "initial_history.csv")
    train = read_csv(data_dir / "training_data.csv")
    return MarketData(*(np.concatenate([getattr(hist, f), getattr(train, f)])
                        for f in ("month", "day", "weekday", "forecast", "load", "price")))


N_HISTORY = 7  # number of days in initial_history.csv; first schedulable day index


@dataclass
class DailyInputs:
    """The nine official scheduler arguments (energy and days_remaining filled by the evaluator)."""
    month: int
    day: int
    weekday: int
    net_load_forecast: np.ndarray        # (24, 1)
    past_net_load_forecasts: np.ndarray  # (24, 7) column 0 = yesterday
    past_realized_net_load: np.ndarray   # (24, 7)
    past_realized_da_prices: np.ndarray  # (24, 7)

    def as_args(self, initial_energy: float, days_remaining: int):
        return (self.month, self.day, self.weekday, initial_energy, days_remaining,
                self.net_load_forecast, self.past_net_load_forecasts,
                self.past_realized_net_load, self.past_realized_da_prices)


def daily_inputs(data: MarketData, i: int) -> DailyInputs:
    """Inputs for day index i using only days i-1 ... i-7 as history."""
    if i < N_HISTORY:
        raise IndexError("need seven preceding days of history")
    hist = list(range(i - 1, i - 8, -1))  # newest first
    return DailyInputs(int(data.month[i]), int(data.day[i]), int(data.weekday[i]),
                       data.forecast[i].reshape(24, 1).copy(),
                       data.forecast[hist].T.copy(), data.load[hist].T.copy(),
                       data.price[hist].T.copy())
