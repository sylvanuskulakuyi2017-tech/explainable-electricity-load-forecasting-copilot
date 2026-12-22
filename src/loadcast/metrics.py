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
