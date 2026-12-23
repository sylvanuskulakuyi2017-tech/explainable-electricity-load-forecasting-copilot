"""Tree-based forecasting pipeline (Step 5B, frozen in Step 5D).

One forecast per day, issued at 00:00, for hours 00..23 of that day. Each of
the 24 target hours is one row with 23 features built only from the 168 input
hours before midnight (the Step 3 causal input values: gaps of up to 2 h filled
from the past) plus the calendar of the target day. A single model predicts all
24 rows; `hour` tells it which hour.

`day_features` is copied unchanged from the exploratory script
scripts/try_boosting.py (function `features`), so the frozen models are the
models that produced the reported Step 5B validation numbers.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

FEATURES = ["hour"] + [f"lag_{d}d" for d in range(7, 0, -1)] + [
    "hour_mean", "hour_median", "hour_std", "hour_mean_3d",
    "weekday", "weekend", "month", "last", "mean_3h", "mean_24h",
    "max_24h", "mean_week", "std_week", "median_week", "evening_mean"]
CATS = ["hour", "weekday", "month"]


def day_features(history: np.ndarray, day: pd.Timestamp) -> np.ndarray:
    """(24, 23) feature rows for the forecast issued at midnight `day`.
    `history` = the 168 input hours day-7d 00:00 .. day-1h (oldest first)."""
    days = history.reshape(7, 24)          # rows: 7 days ago .. yesterday; columns: clock hour
    hour = np.arange(24)
    week = day.dayofweek
    constants = [week, int(week >= 5), day.month, history[-1], history[-3:].mean(),
                 days[-1].mean(), days[-1].max(), history.mean(), history.std(),
                 np.median(history), days[:, 18:23].mean()]
    return np.column_stack([hour, days.T, days.mean(axis=0), np.median(days, axis=0),
                            days.std(axis=0), days[-3:].mean(axis=0),
                            np.broadcast_to(constants, (24, len(constants)))])


def issue_days(samples: pd.DataFrame, split: str) -> pd.DatetimeIndex:
    """Midnight issue times of a split, taken from the Step 3 sample index, so the
    trees use exactly the same eligible days as every other model."""
    s = samples[(samples["split"] == split) & (samples["daily_issue"] == 1)]
    return pd.DatetimeIndex(s["issue_time"]).sort_values()


def build(ft: pd.DataFrame, days: pd.DatetimeIndex) -> tuple[np.ndarray, np.ndarray]:
    """Feature matrix (len(days)*24, 23) and targets (kW) for midnight issue days."""
    x_in = ft["load_input_kw"].to_numpy()
    y_all = ft["load_kw"].to_numpy()
    X, Y = [], []
    for day in days:
        if day != day.normalize():
            raise ValueError(f"{day} is not a midnight issue time")
        r = ft.index.get_loc(day)
        hist = x_in[r - 168:r]
        if r < 168 or not np.isfinite(hist).all():
            raise ValueError(f"incomplete input window for {day}")
        X.append(day_features(hist, day))
        Y.append(y_all[r:r + 24])
    return np.vstack(X), np.concatenate(Y)


def frame(X: np.ndarray) -> pd.DataFrame:
    return pd.DataFrame(X, columns=FEATURES).astype({k: "int64" for k in CATS})


def fit_histgb(X, y, params: dict):
    from sklearn.ensemble import HistGradientBoostingRegressor
    return HistGradientBoostingRegressor(**params).fit(X, y)


def fit_catboost(X, y, params: dict, seed: int):
    import catboost
    m = catboost.CatBoostRegressor(**{**params, "random_seed": seed})
    m.fit(frame(X), y, cat_features=CATS)
    return m


def predict(model, X) -> np.ndarray:
    """Forecasts in kW for any fitted tree model."""
    if model.__class__.__name__.startswith("CatBoost"):
        return np.asarray(model.predict(frame(X)), dtype=float)
    return np.asarray(model.predict(X), dtype=float)


def ensemble(models: list, X) -> np.ndarray:
    """Equal-weight mean of the members' forecasts (kW)."""
    return np.mean([predict(m, X) for m in models], axis=0)
