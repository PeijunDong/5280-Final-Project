"""Exploratory data analysis of the supplied training data.

Writes results/eda/eda_stats.json and figures. Uses only data/training_data.csv
(+ initial_history.csv for the forecast-error lag view).

    python scripts/eda.py
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from src.data.loader import N_HISTORY, load_all

OUT = ROOT / "results" / "eda"


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    allx = load_all()
    d = allx.slice(N_HISTORY, allx.n_days)       # training year only
    P, F, L = d.price, d.forecast, d.load
    err = L - F
    daily_mean = P.mean(axis=1)
    spread = P.max(axis=1) - P.min(axis=1)
    q = np.percentile(P, [0, 1, 5, 25, 50, 75, 95, 99, 100])
    iqr = q[5] - q[3]
    stats = {
        "n_days": int(d.n_days),
        "first_day": [int(d.month[0]), int(d.day[0]), int(d.weekday[0])],
        "last_day": [int(d.month[-1]), int(d.day[-1]), int(d.weekday[-1])],
        "price_mean": float(P.mean()), "price_std": float(P.std()),
        "price_percentiles_0_1_5_25_50_75_95_99_100": q.round(3).tolist(),
        "outlier_share_above_q3_plus_3iqr": float(np.mean(P > q[5] + 3 * iqr)),
        "negative_price_share_hours": float(np.mean(P < 0)),
        "days_with_any_negative_price": int(np.sum((P < 0).any(axis=1))),
        "negative_share_by_hour": np.mean(P < 0, axis=0).round(3).tolist(),
        "negative_share_by_month": [float(np.mean(P[d.month == m] < 0)) for m in range(1, 13)],
        "corr_price_vs_forecast_all_hours": float(np.corrcoef(P.ravel(), F.ravel())[0, 1]),
        "corr_price_vs_realized_load_all_hours": float(np.corrcoef(P.ravel(), L.ravel())[0, 1]),
        "corr_price_vs_forecast_within_day_mean": float(np.mean(
            [np.corrcoef(p, f)[0, 1] for p, f in zip(P, F)])),
        "mean_price_by_hour": P.mean(axis=0).round(2).tolist(),
        "mean_price_by_weekday_1sun": [float(P[d.weekday == w].mean()) for w in range(1, 8)],
        "mean_price_by_month": [float(P[d.month == m].mean()) for m in range(1, 13)],
        "mean_daily_spread_by_month": [float(spread[d.month == m].mean()) for m in range(1, 13)],
        "peak_hour_histogram": np.bincount(P.argmax(axis=1), minlength=24).tolist(),
        "valley_hour_histogram": np.bincount(P.argmin(axis=1), minlength=24).tolist(),
        "forecast_error_mean_mw": float(err.mean()), "forecast_error_std_mw": float(err.std()),
        "forecast_error_mae_mw": float(np.abs(err).mean()),
        "forecast_error_std_by_hour": err.std(axis=0).round(1).tolist(),
        "lag1_autocorr_daily_mean_price": float(np.corrcoef(daily_mean[1:], daily_mean[:-1])[0, 1]),
        "persistence_yesterday_rmse": float(np.sqrt(np.mean((P[1:] - P[:-1]) ** 2))),
        "persistence_lastweek_rmse": float(np.sqrt(np.mean((P[7:] - P[:-7]) ** 2))),
    }
    (OUT / "eda_stats.json").write_text(json.dumps(stats, indent=2))

    fig, ax = plt.subplots(2, 3, figsize=(16, 9))
    ax[0, 0].hist(P.ravel(), bins=120, color="#4477aa")
    ax[0, 0].set(title="DA price distribution", xlabel="$/MWh", yscale="log")
    ax[0, 0].axvline(0, color="k", lw=0.8)
    ax[0, 1].scatter(F.ravel() / 1e3, P.ravel(), s=2, alpha=0.25)
    ax[0, 1].set(title="Price vs DA net-load forecast", xlabel="forecast (GW)", ylabel="$/MWh")
    hrs = np.arange(1, 25)
    for m, c in [(1, "#4477aa"), (4, "#228833"), (7, "#ee6677"), (10, "#ccbb44")]:
        ax[0, 2].plot(hrs, P[d.month == m].mean(axis=0), label=f"month {m}", color=c)
    ax[0, 2].set(title="Mean intraday price profile", xlabel="hour", ylabel="$/MWh")
    ax[0, 2].legend()
    ax[1, 0].plot(daily_mean, lw=0.8, label="daily mean")
    ax[1, 0].plot(spread, lw=0.8, label="daily max-min")
    ax[1, 0].set(title="Seasonality: daily level and spread", xlabel="day of year", ylabel="$/MWh")
    ax[1, 0].legend()
    ax[1, 1].bar(range(1, 8), stats["mean_price_by_weekday_1sun"], color="#66ccee")
    ax[1, 1].set(title="Mean price by weekday (1=Sun)", ylabel="$/MWh")
    ax[1, 2].hist(err.ravel(), bins=100, color="#aa3377")
    ax[1, 2].set(title="Net-load forecast error (realized - forecast)", xlabel="MW")
    fig.tight_layout()
    fig.savefig(OUT / "eda_overview.png", dpi=130)

    fig, ax = plt.subplots(1, 2, figsize=(12, 4))
    ax[0].bar(hrs, np.mean(P < 0, axis=0), color="#ee6677")
    ax[0].set(title="Share of negative prices by hour", xlabel="hour")
    ax[1].bar(hrs - 0.2, stats["peak_hour_histogram"], width=0.4, label="daily max")
    ax[1].bar(hrs + 0.2, stats["valley_hour_histogram"], width=0.4, label="daily min")
    ax[1].set(title="Hour of daily price peak / valley", xlabel="hour (0-based index)")
    ax[1].legend()
    fig.tight_layout()
    fig.savefig(OUT / "eda_peaks_negative.png", dpi=130)
    print(json.dumps({k: stats[k] for k in list(stats)[:12]}, indent=1))
    print("wrote", OUT)


if __name__ == "__main__":
    main()
