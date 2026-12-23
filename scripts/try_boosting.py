"""Exploratory Step 5B. Run from the project root. No change to frozen models."""
import os
os.environ.setdefault("OMP_NUM_THREADS", "2")
from pathlib import Path
import json
import numpy as np
import pandas as pd
import sklearn
from sklearn.ensemble import HistGradientBoostingRegressor

START = pd.Timestamp("2006-12-17")
VAL = pd.Timestamp("2009-09-20")
END = pd.Timestamp("2010-04-24")
GRID = pd.date_range(START, END, freq="h", inclusive="left")
PARAMS = dict(loss="absolute_error", max_iter=180, learning_rate=0.055,
              max_leaf_nodes=15, min_samples_leaf=40, l2_regularization=1.,
              early_stopping=False, random_state=17)

def load():
    frame = pd.read_csv("data/processed/hourly_load.csv", nrows=len(GRID))
    key = next((k for k in ("timestamp","datetime","date_time","time","hour_start","hour")
                if k in frame), frame.columns[0])
    idx = pd.DatetimeIndex(pd.to_datetime(frame[key]))
    if not idx.equals(GRID):
        raise ValueError("Expected hourly rows from 2006-12-17 00:00 through 2010-04-23 23:00. Check timestamp column.")
    s = pd.Series(pd.to_numeric(frame["load_kw"]).to_numpy(dtype=float), index=GRID)
    ref = pd.read_csv("predictions/baselines_val_daily.csv")
    ref["target_time"] = pd.to_datetime(ref["target_time"])
    ref = ref[["target_time","y_true"]].drop_duplicates().sort_values("target_time")
    times = pd.DatetimeIndex(ref.target_time)
    if (len(times) != 4728 or not times.is_unique or times.min() < VAL or
        times.max() >= END or times.normalize().nunique() != 197):
        raise ValueError("Expected 197 complete validation days from Step 4.")
    np.testing.assert_allclose(s.loc[times], ref.y_true, atol=1e-5, equal_nan=False)
    return s, times

def features(history, day):
    # All 24 predictions use only measurements available before midnight.
    days = history.reshape(7, 24)
    hour = np.arange(24)
    week = day.dayofweek
    constants = [week, int(week >= 5), day.month, history[-1], history[-3:].mean(),
                 days[-1].mean(), days[-1].max(), history.mean(), history.std(),
                 np.median(history), days[:, 18:23].mean()]
    return np.column_stack([hour, days.T, days.mean(axis=0), np.median(days, axis=0),
                            days.std(axis=0), days[-3:].mean(axis=0),
                            np.broadcast_to(constants, (24, len(constants)))])

def build(s, times):
    filled = s.ffill(limit=2).to_numpy()
    raw = s.to_numpy()
    train, labels, valid = [], [], []
    wanted = set(times.normalize())
    for i in range(168, len(s), 24):
        day = s.index[i]
        hist = filled[i-168:i]
        if day < VAL:
            y = raw[i:i+24]
            if np.isfinite(hist).all() and np.isfinite(y).all():
                train.append(features(hist, day))
                labels.append(y)
        elif day in wanted:
            if not np.isfinite(hist).all():
                raise ValueError(f"Unresolved input gap for {day}. Check Step 3 fill policy.")
            valid.append(features(hist, day))
    return np.vstack(train), np.concatenate(labels), np.vstack(valid)

def main():
    s, times = load()
    x, y, v = build(s, times)
    print(f"Training on {len(y)//24} midnight issues. Validation on {len(times)//24}.")
    if len(y) != 958*24 or len(v) != 4728:
        raise ValueError("Sample counts differ from Step 3. Check preprocessing before comparing.")
    model = HistGradientBoostingRegressor(**PARAMS).fit(x, y)
    pred = model.predict(v)
    actual = s.loc[times].to_numpy()
    if not np.isfinite(pred).all():
        raise ValueError("Nonfinite predictions")
    err = np.abs(actual-pred)
    mask = actual >= 0.05
    result = dict(exploratory=True, sklearn=sklearn.__version__, params=PARAMS,
                  train_days=len(y)//24, validation_days=len(v)//24,
                  mae_kw=float(err.mean()), rmse_kw=float(np.sqrt(np.mean(err**2))),
                  mape_pct=float(100*np.mean(err[mask]/actual[mask])),
                  mape_count=int(mask.sum()), lstm_reference_rounded_kw=0.4836,
                  mae_minus_rounded_lstm_kw=float(err.mean()-0.4836))
    out = Path("reports/exploratory_boosting")
    out.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(dict(target_time=times, y_true=actual, y_pred=pred)).to_csv(
        out/"validation.csv", index=False)
    (out/"metrics.json").write_text(json.dumps(result, indent=2)+"\n")
    print(json.dumps(result, indent=2))
    delta = result["mae_minus_rounded_lstm_kw"]
    print("Within rounding precision" if abs(delta)<=0.00005 else
          "Lower validation MAE than LSTM-B" if delta<0 else "Higher validation MAE than LSTM-B")

if __name__ == "__main__":
    main()
