"""Step 4: baseline forecasts on the validation split.

    python scripts/run_baselines.py

Every baseline forecasts the same 24 hours for the same Step 3 validation issue
times. Primary set: forecasts issued at 00:00. Secondary set: all hourly issue
times. The test split is never read for prediction or fitting.

Stops before writing anything if the Step 3 files do not match their checksums
(exit 1) or a validity check fails (exit 2).

Outputs
  predictions/baselines_val_daily.csv         primary set, long format (+ .sha256)
  predictions/baselines_val_hourly.csv.gz     secondary set (+ .sha256)
  artifacts/baselines/                         fitted SARIMA, Ridge and profile parameters
  reports/baselines/                           report, results JSON, summary, metric tables, figure
Check:  python scripts/recompute_metrics.py reports/baselines/baselines_results.json
"""
from __future__ import annotations

import argparse
import hashlib
import json
import platform
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from loadcast import baselines as bl  # noqa: E402
from loadcast import dataset as ds  # noqa: E402
from loadcast import metrics as mt  # noqa: E402

SCRIPT_VERSION = "1.0.0"
DEC = 6
DEFINITIONS = {
    "persistence": ("load of hour t-1 for all 24 target hours", "input window", "-"),
    "seasonal_naive_24h": ("load 24 h before each target hour", "input window", "-"),
    "seasonal_naive_168h": ("load 168 h before each target hour", "input window", "-"),
    "same_hour_mean_7d": ("mean of the same hour on the previous 7 days", "input window", "-"),
    "hour_of_week_profile": ("mean training load for the target's weekday and hour", "calendar", "train split"),
    "ridge": ("linear model on X_seq, X_fut, X_ctx; 24 outputs", "same inputs as the LSTM", "train split"),
    "sarima": ("SARIMA + weekly Fourier terms; state updated hourly, parameters fixed", "all past hours", "end of train split"),
}


class Stop(Exception):
    def __init__(self, code, checks):
        self.code, self.checks = code, checks


def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with Path(p).open("rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def jsonable(o):
    if isinstance(o, dict):
        return {str(k): jsonable(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [jsonable(v) for v in o]
    if isinstance(o, (pd.Timestamp, datetime, np.datetime64)):
        return pd.Timestamp(o).strftime("%Y-%m-%d %H:%M")
    if isinstance(o, np.integer):
        return int(o)
    if isinstance(o, (np.floating, float)):
        return None if np.isnan(o) else float(o)
    if isinstance(o, np.bool_):
        return bool(o)
    return o


def md_table(rows: list[dict], fmt="{:.4f}") -> str:
    if not rows:
        return "_none_\n"
    cols = list(rows[0])
    f = lambda v: fmt.format(v) if isinstance(v, float) else ("" if v is None else str(v))
    return "\n".join(["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)] +
                     ["| " + " | ".join(f(r[c]) for c in cols) + " |" for r in rows]) + "\n"


def chk(cid, name, passed, detail=""):
    return {"id": cid, "check": name, "passed": bool(passed), "detail": detail}


# ---------------------------------------------------------------- inputs
def integrity(features: Path, ds_config: Path) -> tuple[list[dict], dict]:
    c = []
    man_p = features / "split_manifest.json"
    if not man_p.exists():
        raise Stop(1, [chk("S0", "split_manifest.json present", False, str(man_p))])
    man = json.loads(man_p.read_text())
    for name in ("hourly_features.csv", "samples.csv", "scaler.json"):
        p = features / name
        ok = p.exists() and Path(str(p) + ".sha256").exists() and \
            sha256(p) == Path(str(p) + ".sha256").read_text().split()[0]
        c.append(chk(f"S{len(c) + 1}", f"{name} matches its Step 3 checksum", ok))
    c.append(chk(f"S{len(c) + 1}", "config/dataset.json unchanged since Step 3",
                 sha256(ds_config) == man["config_sha256"]))
    if not all(x["passed"] for x in c):
        raise Stop(1, c)
    return c, man


# ------------------------------------------------------------ prediction
def long_format(model: str, sub: pd.DataFrame, y_true: np.ndarray, y_pred: np.ndarray) -> pd.DataFrame:
    n = len(sub)
    issue = np.repeat(sub["issue_time"].to_numpy(), bl.H)
    hz = np.tile(np.arange(1, bl.H + 1), n)
    return pd.DataFrame({"model": model, "issue_time": issue,
                         "target_time": issue + (hz - 1) * np.timedelta64(1, "h"), "horizon": hz,
                         "daily_issue": np.repeat(sub["daily_issue"].to_numpy(), bl.H),
                         "y_true": np.round(y_true.ravel().astype(float), DEC),
                         "y_pred": np.round(y_pred.ravel().astype(float), DEC)})


def predict_all(ft, samples, scaler, splits, cfg, cfg_ds, rng):
    tr = samples[samples["split"] == "train"]
    val = samples[samples["split"] == "val"]
    rows = val["row"].to_numpy()
    a_val = ds.build_arrays(ft, rows, scaler, cfg_ds)
    fitted, preds, timing = {}, {}, {}

    t = time.time()
    preds["persistence"] = bl.persistence(ft, rows)
    preds["seasonal_naive_24h"] = bl.seasonal_naive(ft, rows, 24)
    preds["seasonal_naive_168h"] = bl.seasonal_naive(ft, rows, 168)
    preds["same_hour_mean_7d"] = bl.same_hour_mean(ft, rows, cfg["same_hour_mean_days"])
    timing["naive (4 models)"] = time.time() - t

    t = time.time()
    prof = bl.HourOfWeekProfile().fit(ft, splits["train"]["start"], splits["train"]["end"])
    preds["hour_of_week_profile"] = prof.predict(ft, rows)
    fitted["profile"] = prof
    timing["hour_of_week_profile"] = time.time() - t

    t = time.time()
    a_tr = ds.build_arrays(ft, tr["row"].to_numpy(), scaler, cfg_ds)
    ridge = bl.RidgeDirect().fit(a_tr, tr["issue_time"].to_numpy(), tr["target_end"].to_numpy(), scaler,
                                 cfg["ridge"]["alphas"], cfg["ridge"]["holdout_fraction"])
    preds["ridge"] = ridge.predict(a_val)
    fitted["ridge"] = ridge
    del a_tr
    timing["ridge"] = time.time() - t

    t = time.time()
    sc = cfg["sarima"]
    fit_start = splits["train"]["end"] - pd.Timedelta(days=sc["fit_window_days"]) + pd.Timedelta(hours=1)
    y = ft["load_kw"]
    sar = bl.Sarima(sc).select_and_fit(y[fit_start: splits["train"]["end"]])
    y_full = y[fit_start: splits["val"]["end"]]
    base = ft.index.get_loc(fit_start)
    res_full = sar.filtered(y_full)
    preds["sarima"] = sar.forecast(y_full, rows - base, res_full)
    fitted.update(sarima=sar, sarima_y_full=y_full, sarima_base=base, sarima_res=res_full)
    timing["sarima (grid + filter + forecast)"] = time.time() - t

    preds = {m: preds[m] for m in cfg["models"]}
    long = pd.concat([long_format(m, val, a_val["y_kw"], p) for m, p in preds.items()], ignore_index=True)
    return long, preds, a_val, fitted, timing


# ------------------------------------------------------------- validity
def validity(long, preds, a_val, ft, samples, scaler, splits, cfg, cfg_ds, fitted, rng) -> list[dict]:
    val = samples[samples["split"] == "val"]
    rows = val["row"].to_numpy()
    out = []
    keys = {m: set(zip(g["issue_time"], g["horizon"])) for m, g in long.groupby("model")}
    first = next(iter(keys.values()))
    out.append(chk("B1", "every model forecasts the same issue times x 24 horizons, no missing predictions",
                   all(k == first for k in keys.values()) and len(first) == len(val) * bl.H
                   and not long["y_pred"].isna().any(),
                   f"{len(val)} issue times x 24 = {len(first)} per model, {len(keys)} models"))

    test_start = splits["test"]["start"]
    fit_ends = {"scaler": pd.Timestamp(scaler["fit_end"]), "profile": fitted["profile"].fit_end,
                "ridge (last fit target)": samples.loc[samples["split"] == "train", "target_end"].max(),
                "sarima": fitted["sarima"].fit_end}
    out.append(chk("B2", "test split untouched; all fitting ends inside the training split",
                   long["target_time"].max() < test_start and all(v <= splits["train"]["end"] for v in fit_ends.values())
                   and set(val["split"]) == {"val"},
                   {k: v.strftime("%Y-%m-%d %H:%M") for k, v in fit_ends.items()}))

    # B3 naive forecasts read back by timestamp
    pick = rng.choice(len(val), min(cfg["checks"]["hand_check_origins"], len(val)), replace=False)
    x = ft["load_input_kw"]
    err = 0.0
    for j in pick:
        t = val["issue_time"].iloc[j]
        tt = pd.date_range(t, periods=bl.H, freq="h")
        exp = {"persistence": np.repeat(x[t - pd.Timedelta(hours=1)], bl.H),
               "seasonal_naive_24h": x[tt - pd.Timedelta(hours=24)].to_numpy(),
               "seasonal_naive_168h": x[tt - pd.Timedelta(hours=168)].to_numpy(),
               "same_hour_mean_7d": np.mean([x[tt - pd.Timedelta(days=d)].to_numpy()
                                             for d in range(1, cfg["same_hour_mean_days"] + 1)], axis=0)}
        err = max(err, max(float(np.max(np.abs(preds[m][j] - v))) for m, v in exp.items()))
    out.append(chk("B3", "naive forecasts equal values read back by timestamp", err < 1e-9,
                   f"{len(pick)} origins, max diff {err:.1e}"))

    # B4 causality: perturb every value from the issue time on
    n = cfg["checks"]["perturbation_origins_per_model"]
    pick = rng.choice(len(val), min(n, len(val)), replace=False)
    changed = {}
    for j in pick:
        r = rows[j]
        ft2 = ft.copy()
        load = ft2["load_kw"].copy()
        fut = load.index >= load.index[r]
        load[fut] = rng.uniform(0.1, 8.0, fut.sum())
        load[fut & (rng.random(len(load)) < 0.1)] = np.nan
        ft2["load_kw"] = load
        ft2[["load_input_kw", "input_filled", "run_len_so_far", "fill_source_time"]] = \
            ds.causal_fill(load, cfg_ds["missing"]["max_input_fill_hours"])
        rr = np.array([r])
        new = {"persistence": bl.persistence(ft2, rr), "seasonal_naive_24h": bl.seasonal_naive(ft2, rr, 24),
               "seasonal_naive_168h": bl.seasonal_naive(ft2, rr, 168),
               "same_hour_mean_7d": bl.same_hour_mean(ft2, rr, cfg["same_hour_mean_days"]),
               "hour_of_week_profile": fitted["profile"].predict(ft2, rr),
               "ridge": fitted["ridge"].predict(ds.build_arrays(ft2, rr, scaler, cfg_ds))}
        s = fitted["sarima"]
        y2 = ft2["load_kw"][fitted["sarima_y_full"].index[0]: fitted["sarima_y_full"].index[-1]]
        new["sarima"] = s.forecast(y2, rr - fitted["sarima_base"])
        for m, v in new.items():
            changed[m] = changed.get(m, 0) + int(not np.allclose(v[0], preds[m][j], atol=1e-9, rtol=0))
    out.append(chk("B4", "perturbing all values at and after the issue time leaves every forecast unchanged",
                   sum(changed.values()) == 0, f"{len(pick)} origins per model; changed: {changed}"))

    # B5 SARIMA fast forecast equals statsmodels' own forecast
    s, yf, base = fitted["sarima"], fitted["sarima_y_full"], fitted["sarima_base"]
    pick = rng.choice(len(val), min(cfg["checks"]["sarima_crosscheck_origins"], len(val)), replace=False)
    diff = 0.0
    for j in pick:
        ref = s.statsmodels_forecast(yf.iloc[: rows[j] - base])
        diff = max(diff, float(np.max(np.abs(ref - preds["sarima"][j]))))
    out.append(chk("B5", "SARIMA state-propagation forecast equals statsmodels get_forecast", diff < 1e-6,
                   f"{len(pick)} origins, max diff {diff:.1e} kW"))

    # B6 targets equal the observed hourly load
    obs = ft["load_kw"].reindex(pd.DatetimeIndex(long["target_time"]))
    out.append(chk("B6", "y_true equals observed load_kw at target_time (none missing)",
                   bool(np.allclose(obs.to_numpy(), long["y_true"].to_numpy(), atol=1e-6)) and not obs.isna().any()))
    return out


# --------------------------------------------------------------- reporting
def horizon_png(hz: pd.DataFrame, path: Path, title: str) -> bool:
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return False
    fig, ax = plt.subplots(figsize=(9, 4.2), dpi=150)
    order = hz.mean().sort_values().index
    for m in order:
        ax.plot(hz.index, hz[m], marker="o", ms=2.5, lw=1.4, label=m)
    ax.set_xlabel("Forecast horizon (hours after issue)")
    ax.set_ylabel("MAE (kW)")
    ax.set_title(title, fontsize=10)
    ax.set_xticks([1, 6, 12, 18, 24])
    ax.grid(alpha=0.3)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(fontsize=7.5, frameon=False, loc="upper left", bbox_to_anchor=(1.01, 1.0),
              title="sorted by mean MAE", title_fontsize=7.5)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)
    return True


def summary_text(r: dict) -> str:
    L = ["=" * 78, f"BASELINES  {r['meta']['run_utc']}  (script {SCRIPT_VERSION}, config {r['config']['version']})", "=" * 78,
         f"Evaluation        validation split; primary = {r['sets']['primary']['issues']} forecasts at 00:00, "
         f"secondary = {r['sets']['secondary']['issues']:,} hourly forecasts; test split not used",
         f"SARIMA            {tuple(r['fitted']['sarima']['order'])}x{tuple(r['fitted']['sarima']['seasonal_order'])} "
         f"AIC {r['fitted']['sarima']['aic']:.1f}{'' if r['fitted']['sarima']['converged'] else ' NOT CONVERGED'} (fit {r['fitted']['sarima']['fit_start'][:10]} .. {r['fitted']['sarima']['fit_end'][:10]})",
         f"Ridge             alpha {r['fitted']['ridge']['alpha']:g} (chosen on hold-out inside train)",
         "-" * 78, f"{'model':<22}{'MAE kW':>9}{'RMSE kW':>9}{'MAPE %':>8}{'bias kW':>9}{'skill':>8}   (primary)"]
    for m in r["metrics"]["primary"]:
        L.append(f"{m['model']:<22}{m['MAE_kW']:>9.4f}{m['RMSE_kW']:>9.4f}{m['MAPE_pct']:>8.2f}{m['ME_kW']:>9.4f}"
                 f"{m['MAE_skill_vs_ref']:>8.3f}")
    L += ["-" * 78, f"MAPE excluded hours (actual < {r['config']['near_zero_kw']} kW): "
          f"{r['metrics']['primary'][0]['MAPE_excluded_hours']} primary, {r['metrics']['secondary'][0]['MAPE_excluded_hours']} secondary",
          f"Validity checks   {sum(c['passed'] for c in r['validity_checks'])}/{len(r['validity_checks'])} passed",
          "=" * 78]
    return "\n".join(L)


def report_md(r: dict, summary: str, hz_primary: pd.DataFrame) -> str:
    defs = [{"model": m, "definition": d[0], "uses": d[1], "fitted on": d[2]} for m, d in DEFINITIONS.items()
            if m in r["config"]["models"]]
    sel = [1, 2, 3, 6, 12, 18, 24]
    hz_rows = [{"model": m, **{f"h{h}": float(hz_primary.loc[h, m]) for h in sel}} for m in hz_primary.columns]
    fmt_m = lambda rows: [{k: v for k, v in x.items()} for x in rows]
    return f"""# Baseline report (Step 4)

Generated by `scripts/run_baselines.py` v{SCRIPT_VERSION} with `config/baselines.json` v{r['config']['version']}
on {r['meta']['run_utc']} (Python {r['meta']['python']}, pandas {r['meta']['pandas']}, numpy {r['meta']['numpy']},
statsmodels {r['meta']['statsmodels']}; runtime {r['meta']['runtime_s']} s).

## Summary
```
{summary}
```

## 1. Models
{md_table(defs)}
All models forecast hours t .. t+23 for the same Step 3 validation issue times and use only information
available at t. Naive baselines use the same causal input values as the LSTM (gaps up to 2 h filled from the past).

## 2. Evaluation sets (validation split)
| set | issue times | hourly predictions per model | file |
|---|---|---|---|
| primary: issued at 00:00 | {r['sets']['primary']['issues']} | {r['sets']['primary']['predictions_per_model']:,} | `{r['prediction_files']['primary']}` |
| secondary: every hour | {r['sets']['secondary']['issues']:,} | {r['sets']['secondary']['predictions_per_model']:,} | `{r['prediction_files']['secondary']}` |

MAPE excludes hours with actual load below {r['config']['near_zero_kw']} kW; excluded hours:
{r['metrics']['primary'][0]['MAPE_excluded_hours']} (primary), {r['metrics']['secondary'][0]['MAPE_excluded_hours']} (secondary).
Skill = 1 - MAE / MAE({r['config']['reference_model']}); positive means better than the reference.

## 3. Primary results (00:00 issues)
{md_table(fmt_m(r['metrics']['primary']))}
## 4. Secondary results (all hourly issues)
{md_table(fmt_m(r['metrics']['secondary']))}
## 5. MAE by horizon, primary set (kW)
{md_table(hz_rows)}
Full table: `reports/baselines/horizon_mae_primary.csv`. {'Figure: `reports/baselines/horizon_mae_primary.png`.' if r['figure'] else ''}

## 6. Fitted baselines
**SARIMA:** order {tuple(r['fitted']['sarima']['order'])} x {tuple(r['fitted']['sarima']['seasonal_order'])}, weekly Fourier
K = {r['fitted']['sarima']['weekly_fourier_k']}, fitted on {r['fitted']['sarima']['fit_start']} .. {r['fitted']['sarima']['fit_end']}
({r['fitted']['sarima']['n_fit_hours']:,} h, last {r['config']['sarima']['fit_window_days']} days of the training split).
Converged: **{r['fitted']['sarima']['converged']}**{' (WARNING: no grid model converged; the lowest-AIC model is used)' if not r['fitted']['sarima']['converged'] else ''}.
Parameters are fixed; for each validation hour the Kalman filter state is updated with the observed load.
Missing hours are skipped by the filter (no filling).

Order selection by AIC (training window only):
{md_table(r['fitted']['sarima_grid'], fmt="{:.2f}")}
**Ridge:** alpha chosen on a hold-out block at the end of the training split
(cutoff {r['fitted']['ridge']['holdout']['cutoff']}, {r['fitted']['ridge']['holdout']['fit_samples']:,} fit /
{r['fitted']['ridge']['holdout']['holdout_samples']:,} hold-out samples), then refitted on all training samples.
{md_table(r['fitted']['ridge']['selection'])}
**Hour-of-week profile:** mean of {r['fitted']['profile']['n_hours']:,} observed training hours per weekday and hour
(`artifacts/baselines/hour_of_week_profile.csv`).

## 7. Validity checks
{md_table(r['validity_checks'])}
## 8. Model selection rule (fixed before Step 5)
> {r['config']['selection_rule']}

## 9. Outputs and checksums
{md_table([{'file': k, 'sha256': v} for k, v in r['outputs'].items()])}
Recalculate every metric from the saved predictions and the observed loads:
```
python scripts/recompute_metrics.py reports/baselines/baselines_results.json
```
"""


# ---------------------------------------------------------------------- main
def run(a) -> int:
    t0 = time.time()
    import statsmodels
    cfg = json.loads(a.config.read_text())
    cfg_ds = ds.load_config(a.dataset_config)
    rng = np.random.default_rng(cfg["random_seed"])
    a.report_dir.mkdir(parents=True, exist_ok=True)
    meta = {"script_version": SCRIPT_VERSION, "run_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "python": platform.python_version(), "pandas": pd.__version__, "numpy": np.__version__,
            "statsmodels": statsmodels.__version__, "config_sha256": sha256(a.config)}
    try:
        checks, man = integrity(a.features, a.dataset_config)
        ft, samples, scaler = ds.load_built(a.features)
        splits = {k: {kk: pd.Timestamp(vv) if kk in ("start", "end") else vv for kk, vv in v.items()}
                  for k, v in man["splits"].items()}
        long, preds, a_val, fitted, timing = predict_all(ft, samples, scaler, splits, cfg, cfg_ds, rng)
        vchecks = validity(long, preds, a_val, ft, samples, scaler, splits, cfg, cfg_ds, fitted, rng)
        if not all(c["passed"] for c in vchecks):
            raise Stop(2, checks + vchecks)

        prim = long[long["daily_issue"] == 1].drop(columns="daily_issue")
        sec = long.drop(columns="daily_issue")
        m_prim = mt.table(prim, cfg["near_zero_kw"], cfg["reference_model"])
        m_sec = mt.table(sec, cfg["near_zero_kw"], cfg["reference_model"])
        hz_p, hz_s = mt.by_horizon(prim), mt.by_horizon(sec)

        # ---- write predictions (temp names first, renamed after the round-trip check)
        a.pred_dir.mkdir(parents=True, exist_ok=True)
        f_p, f_s = a.pred_dir / "baselines_val_daily.csv", a.pred_dir / "baselines_val_hourly.csv.gz"
        tmp_p, tmp_s = f_p.with_suffix(".tmp"), Path(str(f_s) + ".tmp")
        for df, path, comp in ((prim, tmp_p, None), (sec, tmp_s, {"method": "gzip", "mtime": 0})):
            out = df.copy()
            for c in ("issue_time", "target_time"):
                out[c] = pd.to_datetime(out[c]).dt.strftime("%Y-%m-%d %H:%M")
            out.to_csv(path, index=False, float_format=f"%.{DEC}f", lineterminator="\n", compression=comp)
        back = mt.table(pd.read_csv(tmp_p), cfg["near_zero_kw"], cfg["reference_model"])
        rt = float(np.max(np.abs(back.set_index("model")["MAE_kW"] - m_prim.set_index("model")["MAE_kW"])))
        vchecks.append(chk("B7", "metrics recomputed from the written prediction file equal the reported metrics",
                           rt < 1e-9, f"max MAE diff {rt:.1e}"))
        if not vchecks[-1]["passed"]:
            tmp_p.unlink(), tmp_s.unlink()
            raise Stop(2, checks + vchecks)
        tmp_p.replace(f_p), tmp_s.replace(f_s)
        outputs = {}
        for p in (f_p, f_s):
            outputs[str(p)] = sha256(p)
            Path(str(p) + ".sha256").write_text(f"{outputs[str(p)]}  {p.name}\n")

        # ---- fitted parameters
        a.artifact_dir.mkdir(parents=True, exist_ok=True)
        sar, rid, prof = fitted["sarima"], fitted["ridge"], fitted["profile"]
        (a.artifact_dir / "sarima_params.json").write_text(json.dumps(jsonable(sar.params_dict()), indent=2) + "\n")
        pd.DataFrame(sar.grid).to_csv(a.artifact_dir / "sarima_order_selection.csv", index=False)
        sar.res.save(a.artifact_dir / "sarima.pkl", remove_data=True)
        np.savez_compressed(a.artifact_dir / "ridge.npz", **rid.params)
        ridge_info = {"alpha": rid.alpha, "selection": rid.selection, "holdout": rid.holdout,
                      "n_features": int(rid.params["beta"].shape[0]),
                      "features": "X_seq (168x7) + X_fut (24x7) + X_ctx (2), flattened"}
        (a.artifact_dir / "ridge.json").write_text(json.dumps(jsonable(ridge_info), indent=2) + "\n")
        prof_tab = prof.table.copy()
        prof_tab.index = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
        prof_tab.to_csv(a.artifact_dir / "hour_of_week_profile.csv", float_format="%.6f")
        for p in sorted(a.artifact_dir.iterdir()):
            outputs[str(p)] = sha256(p)

        # ---- tables, figure, report
        m_prim.to_csv(a.report_dir / "metrics_primary.csv", index=False, float_format="%.6f")
        m_sec.to_csv(a.report_dir / "metrics_secondary.csv", index=False, float_format="%.6f")
        hz_p.to_csv(a.report_dir / "horizon_mae_primary.csv", float_format="%.6f")
        hz_s.to_csv(a.report_dir / "horizon_mae_secondary.csv", float_format="%.6f")
        fig = horizon_png(hz_p, a.report_dir / "horizon_mae_primary.png",
                          f"Validation MAE by horizon, forecasts issued at 00:00 (n = {prim['issue_time'].nunique()} days)")
        meta["runtime_s"] = round(time.time() - t0, 1)
        meta["timing_s"] = {k: round(v, 1) for k, v in timing.items()}
        r = jsonable({
            "meta": meta, "config": cfg, "input_checks": checks,
            "sets": {"primary": {"issues": int(prim["issue_time"].nunique()), "predictions_per_model": int(len(prim) // len(cfg["models"]))},
                     "secondary": {"issues": int(sec["issue_time"].nunique()), "predictions_per_model": int(len(sec) // len(cfg["models"]))}},
            "prediction_files": {"primary": str(f_p), "secondary": str(f_s)},
            "observed_load_file": str(a.observed),
            "metrics": {"primary": m_prim.to_dict("records"), "secondary": m_sec.to_dict("records")},
            "fitted": {"sarima": sar.params_dict(), "sarima_grid": sar.grid, "ridge": ridge_info,
                       "profile": {"n_hours": prof.n_hours, "fit_end": prof.fit_end}},
            "validity_checks": vchecks, "figure": fig, "outputs": outputs})
        summary = summary_text(r)
        print(summary)
        (a.report_dir / "baselines_summary.txt").write_text(summary + "\n")
        (a.report_dir / "baselines_results.json").write_text(json.dumps(r, indent=2))
        (a.report_dir / "baselines_report.md").write_text(report_md(r, summary, hz_p))
        print(f"\nWritten: {f_p}, {f_s} (+ .sha256), {a.artifact_dir}/, {a.report_dir}/")
        return 0
    except Stop as s:
        fail = jsonable({"meta": meta, "status": "FAILED", "exit_code": s.code,
                         "stage": "input checks" if s.code == 1 else "validity checks", "checks": s.checks})
        (a.report_dir / "baselines_failure.json").write_text(json.dumps(fail, indent=2, default=str))
        print(f"BASELINES STOPPED ({fail['stage']} failed). No predictions were written.", file=sys.stderr)
        for c in s.checks:
            if not c["passed"]:
                print(f"  [FAIL] {c['id']} {c['check']}: {c.get('detail', '')}", file=sys.stderr)
        return s.code


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", type=Path, default=Path("config/baselines.json"))
    ap.add_argument("--dataset-config", type=Path, default=Path("config/dataset.json"))
    ap.add_argument("--features", type=Path, default=Path("data/features"))
    ap.add_argument("--pred-dir", type=Path, default=Path("predictions"))
    ap.add_argument("--artifact-dir", type=Path, default=Path("artifacts/baselines"))
    ap.add_argument("--report-dir", type=Path, default=Path("reports/baselines"))
    ap.add_argument("--observed", type=Path, default=Path("data/processed/hourly_load.csv"),
                    help="observed hourly loads (Step 2), recorded for recompute_metrics.py")
    return run(ap.parse_args())


if __name__ == "__main__":
    sys.exit(main())
