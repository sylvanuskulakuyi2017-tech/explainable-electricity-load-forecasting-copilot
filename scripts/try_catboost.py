"""Exploratory CatBoost comparison. Place alongside try_boosting.py."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
import catboost
from try_boosting import load, build

PARAMS = dict(loss_function="MAE", iterations=600, learning_rate=0.05,
              depth=6, l2_leaf_reg=4, random_seed=17, task_type="CPU",
              thread_count=4, allow_writing_files=False, verbose=100)
CATS = ["hour", "weekday", "month"]

def frame(x):
    names = ["hour"] + [f"lag_{d}d" for d in range(7,0,-1)] + [
        "hour_mean", "hour_median", "hour_std", "hour_mean_3d",
        "weekday", "weekend", "month", "last", "mean_3h", "mean_24h",
        "max_24h", "mean_week", "std_week", "median_week", "evening_mean"]
    df = pd.DataFrame(x, columns=names)
    return df.astype({k:"int64" for k in CATS})

def metrics(y, p):
    e = np.abs(y-p)
    mask = y >= 0.05
    return dict(mae_kw=float(e.mean()), rmse_kw=float(np.sqrt(np.mean(e**2))),
                mape_pct=float(100*np.mean(e[mask]/y[mask])), mape_count=int(mask.sum()))

def main():
    s, times = load()
    x, y, v = build(s, times)
    if len(y)!=958*24 or len(v)!=4728 or not times.equals(
            times.normalize() + pd.to_timedelta(np.arange(len(times))%24,unit="h")):
        raise ValueError("Unexpected training or validation grid.")
    actual = s.loc[times].to_numpy()
    ref = pd.read_csv("reports/exploratory_boosting/validation.csv",
                      parse_dates=["target_time"]).set_index("target_time").sort_index()
    if not ref.index.equals(times):
        raise ValueError("Gradient Boosting timestamps differ. Check the prior run.")
    np.testing.assert_allclose(ref.y_true, actual, atol=1e-7, rtol=0, equal_nan=False)
    previous = ref.y_pred.to_numpy()
    if not np.isfinite(previous).all():
        raise ValueError("Invalid reference predictions.")
    print("Training on 958 midnight forecasts. Scoring 197 days (4,728 hours).")
    model = catboost.CatBoostRegressor(**PARAMS)
    model.fit(frame(x), y, cat_features=CATS)
    pred = model.predict(frame(v))
    if pred.shape != actual.shape or not np.isfinite(pred).all():
        raise ValueError("Invalid CatBoost predictions.")
    cb, hist = metrics(actual,pred), metrics(actual,previous)
    delta = cb["mae_kw"] - hist["mae_kw"]
    result = dict(exploratory=True, catboost_version=catboost.__version__,
                  params=PARAMS, categorical_features=CATS, train_days=958,
                  validation_days=197, catboost=cb, histogram_boosting=hist,
                  catboost_minus_hist_mae_kw=delta, lstm_b_rounded_mae_kw=0.4836)
    out = Path("reports/exploratory_catboost")
    out.mkdir(parents=True,exist_ok=True)
    pd.DataFrame(dict(target_time=times,y_true=actual,y_pred=pred,
                      hist_pred=previous)).to_csv(out/"validation.csv",index=False)
    (out/"metrics.json").write_text(json.dumps(result,indent=2,allow_nan=False)+"\n")
    print(json.dumps(result,indent=2))
    print("Lower validation MAE:", "CatBoost" if delta<0 else
          "Histogram Gradient Boosting" if delta>0 else "Tie")

if __name__ == "__main__":
    main()
