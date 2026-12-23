"""Forecast error metrics shared by Steps 4-6 (one definition for every model).

All metrics are computed on hourly predictions in kW. MAPE excludes hours whose
actual load is below `near_zero_kw` (documented in Step 1/Step 4); the number of
excluded hours is always reported with it.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def metrics(y_true, y_pred, near_zero_kw: float = 0.05) -> dict:
    y, p = np.asarray(y_true, float), np.asarray(y_pred, float)
    if y.shape != p.shape or np.isnan(y).any() or np.isnan(p).any():
        raise ValueError("y_true and y_pred must have the same shape and no NaN")
    e = p - y
    keep = np.abs(y) >= near_zero_kw
    return {
        "n": int(y.size),
        "MAE_kW": float(np.mean(np.abs(e))),
        "RMSE_kW": float(np.sqrt(np.mean(e ** 2))),
        "ME_kW": float(np.mean(e)),  # bias: positive = over-forecast
        "MAPE_pct": float(np.mean(np.abs(e[keep] / y[keep])) * 100) if keep.any() else None,
        "MAPE_excluded_hours": int((~keep).sum()),
        "WAPE_pct": float(np.sum(np.abs(e)) / np.sum(np.abs(y)) * 100),
    }


def table(pred: pd.DataFrame, near_zero_kw: float = 0.05, reference: str | None = None) -> pd.DataFrame:
    """One row per model from long-format predictions
    (columns: model, issue_time, horizon, y_true, y_pred)."""
    rows = []
    for m, g in pred.groupby("model", sort=False):
        rows.append({"model": m, "issues": int(g["issue_time"].nunique()),
                     **metrics(g["y_true"], g["y_pred"], near_zero_kw)})
    t = pd.DataFrame(rows)
    if reference is not None and reference in set(t["model"]):
        ref = float(t.loc[t["model"] == reference, "MAE_kW"].iloc[0])
        t["MAE_skill_vs_ref"] = 1 - t["MAE_kW"] / ref
    return t.sort_values("MAE_kW").reset_index(drop=True)


def by_horizon(pred: pd.DataFrame) -> pd.DataFrame:
    """MAE (kW) per model (columns) and horizon 1..24 (rows)."""
    g = pred.assign(ae=(pred["y_pred"] - pred["y_true"]).abs())
    return g.pivot_table(index="horizon", columns="model", values="ae", aggfunc="mean", sort=False)


def by_hour_of_day(pred: pd.DataFrame) -> pd.DataFrame:
    """MAE (kW) per model (columns) and clock hour of the TARGET (rows 0..23)."""
    g = pred.assign(ae=(pred["y_pred"] - pred["y_true"]).abs(),
                    hour=pd.to_datetime(pred["target_time"]).dt.hour)
    return g.pivot_table(index="hour", columns="model", values="ae", aggfunc="mean", sort=False)


def paired_day_bootstrap(pred: pd.DataFrame, model_a: str, model_b: str,
                         n_boot: int = 10000, seed: int = 0) -> dict:
    """Paired comparison on the same forecasts: one value per issue (day) =
    daily MAE(a) - daily MAE(b); days are resampled with replacement.
    Negative difference = model_a better. CI is the 2.5-97.5 percentile range."""
    ae = pred.assign(ae=(pred["y_pred"] - pred["y_true"]).abs())
    day = ae.pivot_table(index="issue_time", columns="model", values="ae", aggfunc="mean")
    d = (day[model_a] - day[model_b]).dropna().to_numpy()
    rng = np.random.default_rng(seed)
    boot = d[rng.integers(0, len(d), (n_boot, len(d)))].mean(axis=1)
    lo, hi = np.percentile(boot, [2.5, 97.5])
    return {"model_a": model_a, "model_b": model_b, "days": int(len(d)),
            "mean_MAE_diff_kW": float(d.mean()), "ci95_low_kW": float(lo), "ci95_high_kW": float(hi),
            "share_days_a_better": float((d < 0).mean()),
            "significant": bool(hi < 0 or lo > 0)}


def block_bootstrap_diff(pred: pd.DataFrame, model_a: str, model_b: str, calendar: pd.DatetimeIndex,
                         block_days: int = 7, n_boot: int = 10000, seed: int = 0) -> dict:
    """Paired comparison of daily MAE with a circular block bootstrap over CALENDAR days.

    One value per forecast day = daily MAE(a) - daily MAE(b) (negative = a better).
    Days of `calendar` without a forecast stay as gaps (NaN), so blocks keep the real
    calendar structure. Each resample draws ceil(D/block) circular blocks and averages
    the available days. Returns the mean difference, the 2.5-97.5 percentile interval
    and a two-sided bootstrap p-value (2 x the smaller tail share at 0)."""
    ae = pred.assign(ae=(pred["y_pred"] - pred["y_true"]).abs())
    day = ae.pivot_table(index="issue_time", columns="model", values="ae", aggfunc="mean")
    d = (day[model_a] - day[model_b]).dropna()
    days = pd.DatetimeIndex(calendar)
    grid = np.full(len(days), np.nan)
    pos = days.get_indexer(pd.DatetimeIndex(d.index).normalize())
    if (pos < 0).any():
        raise ValueError("forecast days outside the calendar")
    grid[pos] = d.to_numpy()
    rng = np.random.default_rng(seed)
    nb = -(-len(days) // block_days)
    boot = np.empty(n_boot)
    if not np.isfinite(grid).any():
        raise ValueError("no forecast days to compare")

    def draw(k):
        starts = rng.integers(0, len(days), (k, nb))
        return grid[((starts[:, :, None] + np.arange(block_days)) % len(days)).reshape(k, -1)[:, :len(days)]]

    for i in range(0, n_boot, 500):
        k = min(500, n_boot - i)
        g = draw(k)
        empty = ~np.isfinite(g).any(axis=1)
        while empty.any():               # a resample that hit only gap days has no data: draw it again
            g[empty] = draw(int(empty.sum()))
            empty = ~np.isfinite(g).any(axis=1)
        boot[i:i + k] = np.nanmean(g, axis=1)
    lo, hi = np.percentile(boot, [2.5, 97.5])
    p = float(min(1.0, 2 * min((boot >= 0).mean(), (boot <= 0).mean())))
    return {"model_a": model_a, "model_b": model_b, "days": int(len(d)), "calendar_days": int(len(days)),
            "block_days": block_days, "resamples": n_boot, "mean_MAE_diff_kW": float(d.mean()),
            "ci95_low_kW": float(lo), "ci95_high_kW": float(hi), "p_value": p,
            "share_days_a_better": float((d < 0).mean())}


def holm(p_values: list[float], alpha: float = 0.05) -> list[dict]:
    """Holm step-down adjustment. Returns adjusted p-values and decisions in input order."""
    m = len(p_values)
    order = np.argsort(p_values)
    adj = np.empty(m)
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (m - rank) * p_values[i]))
        adj[i] = running
    return [{"p_value": float(p_values[i]), "p_holm": float(adj[i]), "significant": bool(adj[i] < alpha)}
            for i in range(m)]
