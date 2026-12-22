"""Step 4 baseline forecasters.

All baselines forecast the same 24 target hours (t .. t+23) for the same Step 3
issue times, and use only information available at issue time t:

  persistence            load of hour t-1 for all 24 hours
  seasonal_naive_24h     load 24 h before each target hour
  seasonal_naive_168h    load 168 h before each target hour
  same_hour_mean_7d      mean of the same hour on each of the previous 7 days
  hour_of_week_profile   mean training-split load for that weekday and hour
  ridge                  linear model on exactly the LSTM inputs (X_seq, X_fut, X_ctx), 24 outputs
  sarima                 SARIMA(p,0,q)(P,1,Q)_24 + weekly Fourier terms, fitted once on the
                         end of the training split; its state is updated with each new hour,
                         and the parameters stay fixed

The naive baselines read `load_input_kw` from the Step 3 feature table, i.e. the
same causal input values (gaps up to 2 h filled from the past) that the LSTM sees.
SARIMA reads the raw hourly load; the Kalman filter skips missing hours.
"""
from __future__ import annotations

import itertools
import time
import warnings

import numpy as np
import pandas as pd
# imported at module level: statsmodels sets "always" warning filters on import,
# which would otherwise override the suppression used around fitting
from statsmodels.tsa.statespace import kalman_filter as kf
from statsmodels.tsa.statespace.sarimax import SARIMAX

H = 24
# keep only the predicted state means: the forecasts need nothing else, and the
# full covariance history would cost ~2 GB for one validation pass
LOW_MEMORY = (kf.MEMORY_NO_FORECAST_COV | kf.MEMORY_NO_PREDICTED_COV | kf.MEMORY_NO_FILTERED
              | kf.MEMORY_NO_GAIN | kf.MEMORY_NO_SMOOTHING | kf.MEMORY_NO_STD_FORECAST)


# ------------------------------------------------------------- naive family
def _inputs(ft: pd.DataFrame) -> np.ndarray:
    return ft["load_input_kw"].to_numpy()


def persistence(ft: pd.DataFrame, rows: np.ndarray) -> np.ndarray:
    x = _inputs(ft)
    return np.repeat(x[np.asarray(rows) - 1][:, None], H, axis=1)


def seasonal_naive(ft: pd.DataFrame, rows: np.ndarray, lag: int) -> np.ndarray:
    if not 24 <= lag <= 168:
        raise ValueError("lag must be within the 168 h input window and >= 24 h")
    x = _inputs(ft)
    return x[np.asarray(rows)[:, None] + np.arange(H) - lag]


def same_hour_mean(ft: pd.DataFrame, rows: np.ndarray, days: int = 7) -> np.ndarray:
    if not 1 <= days <= 7:
        raise ValueError("days must be 1..7 to stay inside the 168 h input window")
    x = _inputs(ft)
    idx = np.asarray(rows)[:, None, None] + np.arange(H)[None, :, None] - 24 * np.arange(1, days + 1)[None, None, :]
    return x[idx].mean(axis=2)


class HourOfWeekProfile:
    """Mean observed load per (weekday, hour) over the training split."""

    def fit(self, ft: pd.DataFrame, train_start, train_end):
        tr = ft[(ft.index >= train_start) & (ft.index <= train_end) & (ft["missing"] == 0)]
        self.table = tr.groupby([tr.index.dayofweek, tr.index.hour])["load_kw"].mean().unstack()
        self.fit_end = tr.index[-1]
        self.n_hours = int(len(tr))
        return self

    def predict(self, ft: pd.DataFrame, rows: np.ndarray) -> np.ndarray:
        idx = np.asarray(rows)[:, None] + np.arange(H)
        dow = ft.index.dayofweek.to_numpy()[idx]
        hour = ft.index.hour.to_numpy()[idx]
        return self.table.to_numpy()[dow, hour]


# -------------------------------------------------------------------- ridge
def flatten(a: dict) -> np.ndarray:
    n = len(a["y_z"])
    return np.concatenate([a["X_seq"].reshape(n, -1), a["X_fut"].reshape(n, -1), a["X_ctx"]], axis=1).astype(np.float64)


class RidgeDirect:
    """Multi-output ridge regression (closed form, numpy). Features are
    standardised with training means/stds; alpha is chosen on a hold-out block
    at the END of the training split (validation is not used)."""

    def _solve(self, X, Y, alpha):
        mu, sd = X.mean(0), X.std(0)
        sd[sd == 0] = 1.0
        Xs = (X - mu) / sd
        ym = Y.mean(0)
        beta = np.linalg.solve(Xs.T @ Xs + alpha * np.eye(X.shape[1]), Xs.T @ (Y - ym))
        return {"mu": mu, "sd": sd, "beta": beta, "ym": ym}

    @staticmethod
    def _apply(p, X):
        return ((X - p["mu"]) / p["sd"]) @ p["beta"] + p["ym"]

    def fit(self, a_train: dict, issue_time: np.ndarray, target_end: np.ndarray, scaler: dict,
            alphas: list[float], holdout_fraction: float):
        X, Y = flatten(a_train), a_train["y_z"].astype(np.float64)
        order = np.argsort(issue_time)
        cutoff = issue_time[order[int(len(order) * (1 - holdout_fraction))]]
        fit_m = target_end < cutoff          # no fit target reaches into the hold-out block
        hold_m = issue_time >= cutoff
        self.selection = []
        for al in alphas:
            p = self._solve(X[fit_m], Y[fit_m], al)
            mae = float(np.mean(np.abs(self._apply(p, X[hold_m]) - Y[hold_m])) * scaler["std"])
            self.selection.append({"alpha": al, "holdout_MAE_kW": mae})
        self.alpha = min(self.selection, key=lambda r: r["holdout_MAE_kW"])["alpha"]
        self.params = self._solve(X, Y, self.alpha)
        self.scaler = scaler
        self.holdout = {"cutoff": pd.Timestamp(cutoff), "fit_samples": int(fit_m.sum()),
                        "holdout_samples": int(hold_m.sum())}
        return self

    def predict(self, a: dict) -> np.ndarray:
        return self._apply(self.params, flatten(a)) * self.scaler["std"] + self.scaler["mean"]


# ------------------------------------------------------------------- SARIMA
def fourier(index: pd.DatetimeIndex, k: int) -> pd.DataFrame:
    t = (index - pd.Timestamp("2006-01-02")) / pd.Timedelta(hours=1)  # a Monday
    cols = {}
    for j in range(1, k + 1):
        cols[f"sin{j}"] = np.sin(2 * np.pi * j * t / 168)
        cols[f"cos{j}"] = np.cos(2 * np.pi * j * t / 168)
    return pd.DataFrame(cols, index=index)


class Sarima:
    def __init__(self, cfg: dict):
        self.cfg = cfg

    def _model(self, y: pd.Series, order, sorder):
        y = y.asfreq("h")
        return SARIMAX(y, exog=fourier(y.index, self.cfg["weekly_fourier_k"]), order=order,
                       seasonal_order=sorder, enforce_stationarity=False, enforce_invertibility=False)

    def select_and_fit(self, y_fit: pd.Series):
        """AIC grid on the training window only; the best converged model is kept."""
        c = self.cfg
        self.grid = []
        best = fallback = None
        for p, q, P, Q in itertools.product(c["p"], c["q"], c["P"], c["Q"]):
            order, sorder = (p, c["d"], q), (P, c["D"], Q, c["s"])
            t0 = time.time()
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                try:
                    res = self._model(y_fit, order, sorder).fit(disp=False, maxiter=c["maxiter"])
                    conv, aic = bool(res.mle_retvals.get("converged", True)), float(res.aic)
                except Exception as e:  # recorded, not hidden
                    res, conv, aic = None, False, float("nan")
                    self.grid.append({"order": str(order), "seasonal_order": str(sorder), "aic": None,
                                      "converged": False, "error": str(e)[:100], "seconds": round(time.time() - t0, 1)})
                    continue
            self.grid.append({"order": str(order), "seasonal_order": str(sorder), "aic": aic,
                              "converged": conv, "seconds": round(time.time() - t0, 1)})
            if conv and (best is None or aic < best[0]):
                best = (aic, order, sorder, res)
            if res is not None and (fallback is None or aic < fallback[0]):
                fallback = (aic, order, sorder, res)
        self.converged = best is not None
        if best is None:  # none converged: keep the lowest AIC, flagged in params_dict() and the report
            if fallback is None:
                raise RuntimeError("no SARIMA model in the grid could be fitted")
            best = fallback
        self.aic, self.order, self.seasonal_order, self.res = best
        self.fit_start, self.fit_end = y_fit.index[0], y_fit.index[-1]
        return self

    def filtered(self, y_full: pd.Series):
        """Run the Kalman filter over y_full with the FIXED fitted parameters
        (low-memory mode: only the predicted state means are stored)."""
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            res = self._model(y_full, self.order, self.seasonal_order).filter(
                self.res.params, conserve_memory=LOW_MEMORY)
        return res

    def statsmodels_forecast(self, y_hist: pd.Series) -> np.ndarray:
        """Reference 24-step forecast with statsmodels' own forecasting code
        (used only to cross-check `forecast`)."""
        k = self.cfg["weekly_fourier_k"]
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            r = self._model(y_hist, self.order, self.seasonal_order).filter(self.res.params, low_memory=True)
            fi = pd.date_range(y_hist.index[-1] + pd.Timedelta(hours=1), periods=H, freq="h")
            return r.get_forecast(H, exog=fourier(fi, k)).predicted_mean.to_numpy()

    def forecast(self, y_full: pd.Series, pos: np.ndarray, res_full=None) -> np.ndarray:
        """24-step forecasts for origins `pos` (positions in y_full). The forecast
        from origin i uses the predicted state a_{i|i-1}, which depends only on
        y_full[:i]; the state is then propagated with the fixed system matrices."""
        r = res_full if res_full is not None else self.filtered(y_full)
        ssm = r.model.ssm
        fixed = lambda m: m[:, :, 0] if m.ndim == 3 else m  # time-invariant matrices
        T, Z = fixed(np.asarray(ssm["transition"])), fixed(np.asarray(ssm["design"]))
        for name, m in (("transition", ssm["transition"]), ("design", ssm["design"])):
            if np.asarray(m).ndim == 3 and np.asarray(m).shape[2] > 1:
                raise ValueError(f"time-varying {name} matrix is not supported")
        c = np.asarray(ssm["state_intercept"]).reshape(T.shape[0], -1)[:, 0]
        d = np.asarray(ssm["obs_intercept"]).reshape(1, -1)
        d = np.broadcast_to(d, (1, len(y_full))) if d.shape[1] == 1 else d
        A = r.filter_results.predicted_state[:, np.asarray(pos)]
        out = np.empty((len(pos), H))
        for h in range(H):
            out[:, h] = (Z @ A)[0] + d[0, np.asarray(pos) + h]
            A = T @ A + c[:, None]
        return out

    def params_dict(self) -> dict:
        return {"order": list(self.order), "seasonal_order": list(self.seasonal_order),
                "converged": self.converged,
                "weekly_fourier_k": self.cfg["weekly_fourier_k"], "aic": self.aic,
                "fit_start": self.fit_start.strftime("%Y-%m-%d %H:%M"),
                "fit_end": self.fit_end.strftime("%Y-%m-%d %H:%M"),
                "n_fit_hours": int(self.res.nobs),
                "params": {k: float(v) for k, v in self.res.params.items()}}
