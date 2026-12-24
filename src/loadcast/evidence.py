"""Step 7: one structured evidence record per forecast (the only source Claude may use).

Every block of a record for forecast day D is built from information available at
00:00 of D: the 168 input hours before D, the final model's earlier forecasts and their
observed outcomes (issued before D), and fixed validation statistics. Records contain no
actual load of the forecast day.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import trees as tr

H1 = pd.Timedelta(hours=1)


def r(x, d):
    return None if x is None or (isinstance(x, float) and np.isnan(x)) else float(round(float(x), d)) + 0.0


def ts(t) -> str:
    return pd.Timestamp(t).strftime("%Y-%m-%d %H:%M")


# ------------------------------------------------------------- model pieces
def shap(models, X) -> tuple[np.ndarray, np.ndarray]:
    """Mean TreeSHAP over the ensemble members: (24, 23) contributions and (24,) base values.
    Because the ensemble forecast is the mean of the members, base + contributions = forecast."""
    import catboost
    pool = catboost.Pool(tr.frame(X), cat_features=tr.CATS)
    vals = np.mean([m.get_feature_importance(pool, type="ShapValues") for m in models], axis=0)
    return vals[:, :-1], vals[:, -1]


def error_band(val_pred: pd.DataFrame, quantiles) -> pd.DataFrame:
    """Per target hour: quantiles of (actual - predicted) on the validation forecasts."""
    res = val_pred["y_true"] - val_pred["y_pred"]
    hour = pd.to_datetime(val_pred["target_time"]).dt.hour
    return res.groupby(hour).quantile(list(quantiles)).unstack()


# ----------------------------------------------------------------- record
def build_record(day: pd.Timestamp, x_input: pd.Series, filled: pd.Series, models: list, past_pred: pd.DataFrame,
                 band: pd.DataFrame, cfg: dict, meta: dict) -> dict:
    """x_input/filled: Step 3 causal input series; past_pred: final-model forecasts with
    columns issue_time, target_time, y_true, y_pred. Only data before `day` is read."""
    rd = cfg["rounding"]
    kw = lambda v: r(v, rd["kw"])
    cutoff = day - H1
    x_input, filled = x_input.loc[:cutoff], filled.loc[:cutoff]
    past = past_pred[pd.to_datetime(past_pred["target_time"]) < day]
    hist = x_input.loc[day - pd.Timedelta(hours=168): cutoff]
    flags = []
    if len(hist) != 168 or not np.isfinite(hist.to_numpy()).all():
        raise ValueError(f"{day}: input window incomplete")
    X = tr.day_features(hist.to_numpy(), day)
    members = np.array([tr.predict(m, X) for m in models])
    f = members.mean(axis=0)
    hours = pd.date_range(day, periods=24, freq="h")
    q_lo, q_hi = cfg["error_band"]["quantiles"]
    lo = f + band[q_lo].reindex(range(24)).to_numpy()
    hi = f + band[q_hi].reindex(range(24)).to_numpy()
    pk, mn = int(np.argmax(f)), int(np.argmin(f))
    neg = [ts(hours[i]) for i in np.where(f < 0)[0]]
    if neg:
        flags.append("NEGATIVE_FORECAST")
    outside = [ts(hours[i]) for i in np.where((f < lo) | (f > hi))[0]]   # judged on the unclipped band
    floor = cfg["error_band"].get("clip_lower_at_kw")
    clipped = []
    if floor is not None and (lo < floor).any():
        clipped = [ts(hours[i]) for i in np.where(lo < floor)[0]]
        lo = np.maximum(lo, floor)
        flags.append("BAND_CLIPPED_AT_ZERO")
    if outside:  # validation errors at that hour were mostly one-sided (systematic bias)
        flags.append("FORECAST_OUTSIDE_OWN_BAND")
    forecast = {
        "hourly": [{"time": ts(t), "load_kw": kw(v), "band_p10_kw": kw(a), "band_p90_kw": kw(b)}
                   for t, v, a, b in zip(hours, f, lo, hi)],
        "mean_kw": kw(f.mean()), "min_kw": kw(f[mn]), "min_time": ts(hours[mn]),
        "peak_kw": kw(f[pk]), "peak_time": ts(hours[pk]), "sum_of_hourly_forecasts_kwh": r(f.sum(), rd["kwh"]),
        "negative_hours": neg, "member_spread_max_kw": kw(np.max(members.max(0) - members.min(0))),
        "hours_outside_own_band": outside,
        "band_clipped_hours": clipped,
        "band_note": "the band is forecast + validation error percentiles; if the model was biased at an hour, "
                     "the forecast can lie outside its own band (listed in hours_outside_own_band); "
                     "the lower edge is clipped at 0 kW, the physical minimum (hours listed in band_clipped_hours)",
    }

    # recent load (input window, causal values; filled hours flagged)
    w = hist.to_numpy()
    yd = hist.iloc[-24:]
    fh = filled.loc[hist.index[0]: cutoff]
    if fh.sum():
        flags.append("FILLED_INPUT_HOURS")
    recent = {
        "window_start": ts(hist.index[0]), "window_end": ts(cutoff),
        "yesterday_mean_kw": kw(yd.mean()), "yesterday_peak_kw": kw(yd.max()), "yesterday_peak_time": ts(yd.idxmax()),
        "yesterday_min_kw": kw(yd.min()), "yesterday_min_time": ts(yd.idxmin()),
        "week_mean_kw": kw(w.mean()), "week_peak_kw": kw(w.max()), "week_peak_time": ts(hist.idxmax()),
        "same_hours_yesterday_vs_week_mean_kw": kw(yd.mean() - w.mean()),
        "filled_input_hours": int(fh.sum()), "filled_input_times": [ts(t) for t in fh.index[fh.to_numpy() == 1]],
    }

    # historical residuals of the final model (outcomes observed before the issue time)
    resid = {"definition": "actual minus predicted (kW); positive = the model under-forecast"}
    for wd in cfg["residual_windows_days"]:
        p = past[(pd.to_datetime(past["issue_time"]) >= day - pd.Timedelta(days=wd))]
        e = (p["y_true"] - p["y_pred"]).to_numpy()
        n_days = int(pd.to_datetime(p["issue_time"]).nunique())
        if n_days < wd:
            flags.append(f"RESIDUAL_WINDOW_{wd}D_INCOMPLETE")
        if len(e) == 0:
            resid[f"last_{wd}_days"] = {"days_available": 0, "hours": 0, "mean_kw": None, "mae_kw": None,
                                        "max_abs_kw": None, "max_abs_time": None, "share_under_forecast_pct": None}
            flags.append("MISSING_FIELD")
            continue
        j = int(np.argmax(np.abs(e)))
        resid[f"last_{wd}_days"] = {
            "days_available": n_days, "hours": int(len(e)), "mean_kw": kw(e.mean()), "mae_kw": kw(np.abs(e).mean()),
            "max_abs_kw": kw(abs(e[j])), "max_abs_time": ts(p["target_time"].iloc[j]),
            "share_under_forecast_pct": r(100 * (e > 0).mean(), rd["pct"])}

    # SHAP
    contrib, base = shap(models, X)
    names = tr.FEATURES
    mean_c = contrib.mean(axis=0)
    order = np.argsort(-np.abs(mean_c))
    vals_at_peak = X[pk]
    sh = {
        "method": cfg["shap"]["method"], "base_value_kw": kw(base.mean()),
        "identity": "mean_kw = base_value_kw + sum of daily_mean_contributions (up to rounding)",
        "daily_mean_contributions": [{"feature": names[i], "contribution_kw": kw(mean_c[i])} for i in range(len(names))],
        "top_features": [{"feature": names[i], "contribution_kw": kw(mean_c[i]),
                          "direction": "raises" if mean_c[i] > 0 else "lowers"} for i in order[:cfg["shap"]["top_k"]]],
        "groups": [{"group": g, "contribution_kw": kw(sum(mean_c[names.index(x)] for x in fs))}
                   for g, fs in cfg["feature_groups"].items()],
        "peak_hour": {"time": ts(hours[pk]), "forecast_kw": kw(f[pk]), "base_value_kw": kw(base[pk]),
                      "top_contributions": [{"feature": names[i], "contribution_kw": kw(contrib[pk, i]),
                                             "feature_value": r(vals_at_peak[i], rd["kw"])}
                                            for i in np.argsort(-np.abs(contrib[pk]))[:cfg["shap"]["peak_hour_top_k"]]]},
        "detail": {"features": names, "hourly_contributions_kw": np.round(contrib, rd["shap_detail_kw"]).tolist(),
                   "hourly_base_kw": np.round(base, rd["shap_detail_kw"]).tolist()},
    }
    add_err = float(np.max(np.abs(base + contrib.sum(axis=1) - f)))

    # sensitivity test: yesterday replaced by the same hours one week earlier
    alt_src = x_input.loc[day - pd.Timedelta(hours=192): day - pd.Timedelta(hours=169)]
    if len(alt_src) == 24 and np.isfinite(alt_src.to_numpy()).all():
        h2 = hist.to_numpy().copy()
        h2[-24:] = alt_src.to_numpy()
        f2 = np.mean([tr.predict(m, tr.day_features(h2, day)) for m in models], axis=0)
        d = f2 - f
        k = int(np.argmax(np.abs(d)))
        sens = {"method": cfg["sensitivity_test"]["method"],
                "substituted_hours": f"{ts(alt_src.index[0])} .. {ts(alt_src.index[-1])}",
                "mean_change_kw": kw(f2.mean() - f.mean()), "peak_change_kw": kw(f2.max() - f.max()),
                "max_abs_hourly_change_kw": kw(abs(d[k])), "max_change_time": ts(hours[k]),
                "limits": cfg["sensitivity_test"]["limits"]}
    else:
        sens = {"method": cfg["sensitivity_test"]["method"], "available": False,
                "reason": "the substitute hours are incomplete", "limits": cfg["sensitivity_test"]["limits"]}
        flags.append("SENSITIVITY_UNAVAILABLE")

    rec = {
        "record_version": cfg["record_version"], "forecast_id": f"catboost_ensemble_{day:%Y-%m-%d}",
        "forecast_day": f"{day:%Y-%m-%d}", "issue_time": ts(day), "information_cutoff": ts(cutoff),
        "horizon_hours": 24, "model": meta["model"],
        "units": {"load": "kW (hourly mean)", "energy": "kWh", "time": "naive local clock, no summer-time shift"},
        "forecast": forecast, "recent_load": recent, "historical_residuals": resid,
        "error_band": {"method": f"forecast + per-hour {int(q_lo * 100)}th and {int(q_hi * 100)}th percentiles of validation residuals",
                       "source": cfg["error_band"]["source"], "nominal_coverage_pct": cfg["error_band"]["nominal_coverage_pct"]},
        "shap": sh, "sensitivity_test": sens,
        "flags": sorted(set(flags)), "caveats": meta["caveats"], "sources": meta["sources"],
    }
    return rec, add_err, f


def missing_fields(rec) -> list[str]:
    """Paths of fields that are None (excluding blocks that are allowed to be unavailable)."""
    out = []

    def walk(o, p):
        if isinstance(o, dict):
            for k, v in o.items():
                walk(v, f"{p}.{k}" if p else k)
        elif isinstance(o, list):
            for i, v in enumerate(o):
                walk(v, f"{p}[{i}]")
        elif o is None:
            out.append(p)
    walk(rec, "")
    return out
