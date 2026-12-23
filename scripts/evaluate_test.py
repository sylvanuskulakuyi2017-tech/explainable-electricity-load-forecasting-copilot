"""Step 6: one-time evaluation of every frozen model on the UCI test split.

    python scripts/evaluate_test.py            # first and only scoring run
    python scripts/evaluate_test.py --replay   # later: recompute and compare, writes nothing new

Order (pre-registered in docs/selection_amendment.md section 8 and config/evaluation.json):
  1. Verify every frozen hash (Step 3 data, baselines, LSTM freeze, tree freeze, amendment,
     configs). Any mismatch stops the run before the test split is read (exit 1).
  2. Reload every frozen model and replay its saved VALIDATION forecasts, proving that the
     models scored on test are the frozen ones (exit 2 on mismatch).
  3. Append to artifacts/test_access_log.jsonl, then score the test split:
     primary = 192 forecasts issued at 00:00 (all models);
     secondary = all hourly issues (LSTM and baselines only), EXPLORATORY.
  4. Metrics: MAE (primary), MAPE (required secondary), RMSE, WAPE, bias, negative forecasts.
     Primary comparisons with a 7-day circular block bootstrap and Holm adjustment;
     secondary comparisons unadjusted and labelled exploratory.
  5. Write artifacts/test_lock.json. A second run without --replay is refused (exit 3).

Outputs: predictions/test_daily.csv, predictions/test_hourly_exploratory.csv.gz (+ .sha256),
         reports/test/*, artifacts/test_lock.json, artifacts/test_access_log.jsonl
Check:   python scripts/recompute_metrics.py reports/test/test_results.json
"""
from __future__ import annotations

import argparse
import hashlib
import json
import platform
import subprocess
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
from loadcast import trees as tr  # noqa: E402

SCRIPT_VERSION = "1.0.0"
DEC = 6
CSV_TOL = 6e-7          # comparison with CSV files that store 6 decimals


class Stop(Exception):
    def __init__(self, code, checks):
        self.code, self.checks = code, checks


def sha256(p) -> str:
    h = hashlib.sha256()
    with Path(p).open("rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def chk(cid, name, passed, detail=""):
    return {"id": cid, "check": name, "passed": bool(passed), "detail": detail}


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


def md_table(rows, fmt="{:.4f}") -> str:
    if not rows:
        return "_none_\n"
    cols = list(rows[0])
    f = lambda v: fmt.format(v) if isinstance(v, float) else ("" if v is None else str(v))
    return "\n".join(["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)] +
                     ["| " + " | ".join(f(r[c]) for c in cols) + " |" for r in rows]) + "\n"


def git_committed(path: Path) -> tuple[bool, str]:
    try:
        log = subprocess.run(["git", "log", "-1", "--format=%H %cI", "--", str(path)], cwd=ROOT,
                             capture_output=True, text=True, check=True).stdout.strip()
        dirty = subprocess.run(["git", "status", "--porcelain", "--", str(path)], cwd=ROOT,
                               capture_output=True, text=True, check=True).stdout.strip()
        return bool(log) and not dirty, log or "not committed"
    except (subprocess.CalledProcessError, FileNotFoundError):
        return False, "git not available"


# ------------------------------------------------------------------ 1. hashes
def integrity(a, ev) -> tuple[list[dict], dict]:
    c = []
    add = lambda name, ok, d="": c.append(chk(f"X{len(c) + 1}", name, ok, d))
    man = json.loads((a.features / "split_manifest.json").read_text())
    for name in ("hourly_features.csv", "samples.csv", "scaler.json"):
        p = a.features / name
        add(f"{name} matches its Step 3 checksum", p.exists() and sha256(p) == Path(str(p) + ".sha256").read_text().split()[0])
    add("config/dataset.json unchanged since Step 3", sha256(a.dataset_config) == man["config_sha256"])
    bres = json.loads(a.baselines_results.read_text())
    add("config/baselines.json unchanged since Step 4", sha256(a.baselines_config) == bres["meta"]["config_sha256"])
    saved = {Path(k).name: v for k, v in bres["outputs"].items()}
    bad = [p.name for p in sorted(a.baseline_artifacts.iterdir()) if p.name in saved and sha256(p) != saved[p.name]]
    need = {"ridge.npz", "sarima.pkl", "sarima_params.json", "hour_of_week_profile.csv"}
    add("baseline artifacts unchanged since Step 4", not bad and need <= {p.name for p in a.baseline_artifacts.iterdir()},
        bad or "ridge, sarima, profile present")
    lf = a.lstm_dir / "frozen.json"
    lsha = sha256(lf)
    add("LSTM freeze unchanged (frozen.json)", lsha.startswith(ev["frozen_sha256_prefix"]["lstm"]), lsha[:16])
    lfz = json.loads(lf.read_text())
    badl = [k for k, v in lfz["checkpoints"].items() if sha256(a.lstm_dir / k) != v]
    add("LSTM-B checkpoints match frozen hashes", not badl, badl or f"{len(lfz['checkpoints'])} checkpoints")
    tf = a.tree_dir / "frozen.json"
    tsha = sha256(tf)
    add("tree freeze unchanged (frozen.json)", tsha.startswith(ev["frozen_sha256_prefix"]["trees"]), tsha[:16])
    tfz = json.loads(tf.read_text())
    badt = [k for k, v in tfz["files"].items() if sha256(a.tree_dir / k) != v]
    add("tree model files match frozen hashes", not badt, badt or f"{len(tfz['files'])} files")
    paths = {"hourly_features.csv": a.features / "hourly_features.csv", "samples.csv": a.features / "samples.csv",
             "config/dataset.json": a.dataset_config, "config/trees.json": a.trees_config,
             "config/baselines.json": a.baselines_config, "artifacts/lstm/frozen.json": lf,
             "docs/selection_amendment.md": a.amendment}
    badi = [k for k, v in tfz["inputs"].items() if k in paths and sha256(paths[k]) != v]
    add("inputs recorded in the tree freeze unchanged (incl. amendment)", not badi, badi or "all match")
    proj = json.loads(a.project_config.read_text())
    add("config/project.json names the frozen models consistently",
        proj["primary_model"] == ev["models"]["final"] == tfz["final_model"]
        and proj["frozen_models"]["catboost"]["sha256_prefix"] == ev["frozen_sha256_prefix"]["trees"]
        and proj["frozen_models"]["lstm_b"]["sha256_prefix"] == ev["frozen_sha256_prefix"]["lstm"])
    if a.no_git:
        add("protocol and project decisions committed to git", True, "skipped (--no-git, tests only)")
    else:
        g1, g2 = git_committed(a.config), git_committed(a.project_config)
        add("protocol and project decisions committed to git", g1[0] and g2[0], f"evaluation: {g1[1]}; project: {g2[1]}")
    return c, {"manifest": man, "baselines": bres, "lstm": lfz, "trees": tfz}


# -------------------------------------------------------------- models
def load_models(a, ctx, scaler, cfg_bl):
    import catboost
    import joblib
    import statsmodels.api  # noqa: F401  (registers the results classes)
    from statsmodels.tsa.statespace.sarimax import SARIMAXResults
    tfz = ctx["trees"]
    trees = {}
    for f in tfz["files"]:
        if f.endswith(".cbm"):
            m = catboost.CatBoostRegressor()
            m.load_model(str(a.tree_dir / f))
            trees[f[:-4]] = m
        elif f.endswith(".joblib"):
            trees[f[:-7]] = joblib.load(a.tree_dir / f)
    ridge = bl.RidgeDirect()
    ridge.params = dict(np.load(a.baseline_artifacts / "ridge.npz"))
    ridge.scaler = scaler
    sp = json.loads((a.baseline_artifacts / "sarima_params.json").read_text())
    sar = bl.Sarima(cfg_bl["sarima"])
    sar.res = SARIMAXResults.load(a.baseline_artifacts / "sarima.pkl")
    sar.order, sar.seasonal_order = tuple(sp["order"]), tuple(sp["seasonal_order"])
    sar.fit_start = pd.Timestamp(sp["fit_start"])
    return trees, ridge, sar


def lstm_models(a, ctx):
    import torch
    from loadcast import model as lm
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    lfz = ctx["lstm"]
    ms = [lm.load_checkpoint(a.lstm_dir / f"lstm_{lfz['selected_config']}_s{s}.pt", device)[0] for s in lfz["seeds"]]
    return ms, device, lm


def lstm_predict(ms, lm, device, arrays, scaler) -> dict:
    T = lm.to_tensors(arrays, device)
    seeds = [lm.predict_z(m, *T[:3]) * scaler["std"] + scaler["mean"] for m in ms]
    return {"members": seeds, "ensemble": np.mean(seeds, axis=0)}


def baseline_predict(ft, rows, arrays, ridge, sar, prof, cfg_bl, y_end) -> dict:
    y = ft["load_kw"]
    y_full = y[sar.fit_start: y_end]
    base = ft.index.get_loc(sar.fit_start)
    out = {"persistence": bl.persistence(ft, rows), "seasonal_naive_24h": bl.seasonal_naive(ft, rows, 24),
           "seasonal_naive_168h": bl.seasonal_naive(ft, rows, 168),
           "same_hour_mean_7d": bl.same_hour_mean(ft, rows, cfg_bl["same_hour_mean_days"]),
           "hour_of_week_profile": prof.predict(ft, rows), "ridge": ridge.predict(arrays),
           "sarima": sar.forecast(y_full, rows - base)}
    return out


def long_format(model, issue_times, y_true, y_pred):
    issue = np.repeat(np.asarray(issue_times, dtype="datetime64[ns]"), 24)
    hz = np.tile(np.arange(1, 25), len(issue_times))
    return pd.DataFrame({"model": model, "issue_time": issue,
                         "target_time": issue + (hz - 1) * np.timedelta64(1, "h"), "horizon": hz,
                         "y_true": np.round(np.asarray(y_true, float).ravel(), DEC),
                         "y_pred": np.round(np.asarray(y_pred, float).ravel(), DEC)})


def saved_val(path: Path, model: str, n: int) -> np.ndarray:
    d = pd.read_csv(path)
    d = d[d["model"] == model].sort_values(["issue_time", "horizon"])
    return d["y_pred"].to_numpy().reshape(n, 24)


# -------------------------------------------------------------- reporting
def figures(hz, hod, out: Path) -> list[str]:
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return []
    made = []
    for tab, name, xl, title in ((hz, "test_horizon_mae.png", "Forecast horizon (hours after 00:00 issue)", "Test MAE by horizon (192 days)"),
                                 (hod, "test_hour_of_day_mae.png", "Target hour of day", "Test MAE by hour of day (192 days)")):
        fig, ax = plt.subplots(figsize=(9, 4), dpi=150)
        for m in tab.columns:
            ax.plot(tab.index, tab[m], marker="o", ms=2.5, lw=2.2 if m == "catboost_ensemble" else 1.2, label=m)
        ax.set_xlabel(xl)
        ax.set_ylabel("MAE (kW)")
        ax.set_title(title, fontsize=10)
        ax.grid(alpha=0.3)
        ax.spines[["top", "right"]].set_visible(False)
        ax.legend(fontsize=7.5, frameon=False, loc="upper left", bbox_to_anchor=(1.01, 1.0))
        fig.tight_layout()
        fig.savefig(out / name)
        plt.close(fig)
        made.append(name)
    return made


def summary_text(r) -> str:
    L = ["=" * 84, f"TEST EVALUATION  {r['meta']['run_utc']}  (script {SCRIPT_VERSION}; one-time scoring; device {r['meta']['device']})",
         "=" * 84,
         f"Integrity checks  {sum(c['passed'] for c in r['integrity_checks'])}/{len(r['integrity_checks'])} passed;  "
         f"validation replay {sum(c['passed'] for c in r['replay_checks'])}/{len(r['replay_checks'])} passed",
         f"Test set          {r['sets']['primary_issues']} days issued at 00:00 ({r['sets']['primary_predictions']:,} hours)  "
         f"{r['sets']['period']};  mean actual load {r['sets']['mean_actual_kw']:.3f} kW", "-" * 84,
         f"{'model':<22}{'MAE kW':>9}{'MAPE %':>9}{'RMSE kW':>9}{'WAPE %':>9}{'bias kW':>9}{'neg.':>6}   (primary, test)"]
    for m in r["metrics"]["primary"]:
        L.append(f"{m['model']:<22}{m['MAE_kW']:>9.4f}{m['MAPE_pct']:>9.2f}{m['RMSE_kW']:>9.4f}{m['WAPE_pct']:>9.2f}"
                 f"{m['ME_kW']:>9.4f}{r['negative_forecasts']['primary'][m['model']]:>6}")
    L += ["-" * 84, "Pre-registered comparisons (7-day block bootstrap, Holm over the two):"]
    for b in r["comparisons"]["primary"]:
        L.append(f"  {b['model_a']} - {b['model_b']:<18} {b['mean_MAE_diff_kW']:+.4f} kW  95% CI [{b['ci95_low_kW']:+.4f}, "
                 f"{b['ci95_high_kW']:+.4f}]  p_Holm {b['p_holm']:.4f}  {'SIGNIFICANT' if b['significant'] else 'not significant'}")
    L.append("Exploratory comparisons (unadjusted):")
    for b in r["comparisons"]["secondary"]:
        L.append(f"  {b['model_a']} - {b['model_b']:<18} {b['mean_MAE_diff_kW']:+.4f} kW  95% CI [{b['ci95_low_kW']:+.4f}, "
                 f"{b['ci95_high_kW']:+.4f}]  p {b['p_value']:.4f}")
    L += ["-" * 84] + [f"* {s}" for s in r["statements"]] + ["=" * 84]
    return "\n".join(L)


def report_md(r, summary) -> str:
    sel_h = [1, 2, 3, 6, 8, 12, 18, 20, 21, 24]
    return f"""# Test evaluation report (Step 6), one-time scoring

Generated by `scripts/evaluate_test.py` v{SCRIPT_VERSION} on {r['meta']['run_utc']} (device {r['meta']['device']}, runtime {r['meta']['runtime_s']} s).
Protocol: `docs/selection_amendment.md` section 8 and `config/evaluation.json` (committed before this run).
**This is the first and only scoring of the test split; no model or setting was changed afterwards.**

## Summary
```
{summary}
```

## 1. Integrity (before the test split was read)
{md_table(r['integrity_checks'])}
## 2. Frozen models reproduce their validation forecasts
{md_table(r['replay_checks'])}
## 3. Primary results: {r['sets']['primary_issues']} forecasts issued at 00:00, {r['sets']['period']}
{md_table(r['metrics']['primary'])}
MAPE excludes hours with actual load below {r['config']['near_zero_kw']} kW (excluded: {r['metrics']['primary'][0]['MAPE_excluded_hours']}).
WAPE = total absolute error / total actual load x 100. Negative forecasts are kept raw and flagged:
{r['negative_forecasts']['primary']}

## 4. Pre-registered comparisons (confirmatory)
Difference = daily MAE(a) - daily MAE(b), negative = a better; 7-day circular block bootstrap over the
{r['comparisons']['primary'][0]['calendar_days']} calendar days of the test period, {r['config']['bootstrap']['resamples']:,} resamples;
Holm adjustment over the two comparisons.
{md_table(r['comparisons']['primary'])}
## 5. Exploratory comparisons (unadjusted)
{md_table(r['comparisons']['secondary'])}
## 6. Statements
""" + "\n".join(f"- {s}" for s in r["statements"]) + f"""

## 7. MAE by horizon and by hour of day (primary)
{md_table([{'horizon': int(h), **{m: float(v) for m, v in row.items()}} for h, row in r['horizon_mae'].items() if int(h) in sel_h])}
Full tables: `reports/test/horizon_mae.csv`, `reports/test/hour_of_day_mae.csv`. Figures: {', '.join(r['figures'])}.

## 8. Exploratory secondary set: all hourly issues (LSTM and baselines)
{md_table(r['metrics']['secondary'])}
The tree models forecast from 00:00 only and are not part of this set.

## 9. Validation vs test (same models, primary sets)
{md_table(r['validation_vs_test'])}
Mean actual load: validation {r['sets']['val_mean_actual_kw']:.3f} kW (mostly winter), test {r['sets']['mean_actual_kw']:.3f} kW (late April to November).

## 10. Outputs
{md_table([{'file': k, 'sha256': v} for k, v in r['outputs'].items()])}
Recompute every metric: `python scripts/recompute_metrics.py reports/test/test_results.json`
"""


# ------------------------------------------------------------------- main
def run(a) -> int:
    t0 = time.time()
    ev = json.loads(a.config.read_text())
    cfg_ds = ds.load_config(a.dataset_config)
    cfg_bl = json.loads(a.baselines_config.read_text())
    a.report_dir.mkdir(parents=True, exist_ok=True)
    lock = a.artifact_root / "test_lock.json"
    meta = {"script_version": SCRIPT_VERSION, "run_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "python": platform.python_version(), "numpy": np.__version__, "pandas": pd.__version__,
            "config_sha256": sha256(a.config), "mode": "replay" if a.replay else "first scoring"}
    try:
        if lock.exists() and not a.replay:
            raise Stop(3, [chk("X0", "test split not yet scored", False,
                               f"{lock} exists: the test was already scored; use --replay to recompute and compare")])
        if a.replay and not lock.exists():
            raise Stop(3, [chk("X0", "replay needs an earlier scoring run", False, f"{lock} missing")])
        checks, ctx = integrity(a, ev)
        ft, samples, scaler = ds.load_built(a.features)
        te = samples[samples["split"] == "test"]
        prim = te[te["daily_issue"] == 1]
        checks.append(chk(f"X{len(checks) + 1}", "test issues: primary 00:00 / all hourly",
                          len(prim) == ev["test_set"]["expected_primary_issues"] and len(te) == ev["test_set"]["expected_secondary_issues"],
                          f"{len(prim)} / {len(te)}"))
        if not all(c["passed"] for c in checks):
            raise Stop(1, checks)

        # ---------------------------------------------------- 2. validation replay
        trees, ridge, sar = load_models(a, ctx, scaler, cfg_bl)
        ms, device, lm = lstm_models(a, ctx)
        meta["device"] = str(device)
        splits = {k: {kk: pd.Timestamp(vv) if kk in ("start", "end") else vv for kk, vv in v.items()}
                  for k, v in ctx["manifest"]["splits"].items()}
        prof = bl.HourOfWeekProfile().fit(ft, splits["train"]["start"], splits["train"]["end"])
        saved_prof = pd.read_csv(a.baseline_artifacts / "hour_of_week_profile.csv", index_col=0).to_numpy()
        tol = ev["replay_tolerance_kw"]
        val = samples[(samples["split"] == "val") & (samples["daily_issue"] == 1)]
        d_va = tr.issue_days(samples, "val")
        Xv, _ = tr.build(ft, d_va)
        rc = []
        tree_val = {k: tr.predict(m, Xv).reshape(-1, 24) for k, m in trees.items()}
        tree_val["catboost_ensemble"] = np.mean([tree_val[k] for k in ev["models"]["catboost_members"]], axis=0)
        dmax = max(float(np.max(np.abs(np.round(v, DEC) - saved_val(a.pred_dir / "trees_val_daily.csv", k, len(d_va)))))
                   for k, v in tree_val.items())
        rc.append(chk("V1", "tree models replay their validation forecasts", dmax <= tol["trees"] + CSV_TOL, f"max diff {dmax:.1e} kW"))
        a_val = ds.build_arrays(ft, val["row"].to_numpy(), scaler, cfg_ds)
        lv = lstm_predict(ms, lm, device, a_val, scaler)
        dmax = float(np.max(np.abs(lv["ensemble"] - saved_val(a.pred_dir / "lstm_val_daily.csv",
                                                              f"lstm_{ctx['lstm']['selected_config']}_ensemble", len(val)))))
        rc.append(chk("V2", "LSTM-B ensemble replays its validation forecasts", dmax <= tol["lstm"], f"max diff {dmax:.1e} kW ({device})"))
        bv = baseline_predict(ft, val["row"].to_numpy(), a_val, ridge, sar, prof, cfg_bl, splits["val"]["end"])
        dmax = max(float(np.max(np.abs(np.round(v, DEC) - saved_val(a.pred_dir / "baselines_val_daily.csv", k, len(val)))))
                   for k, v in bv.items())
        rc.append(chk("V3", "all seven baselines replay their validation forecasts", dmax <= tol["baselines"] + CSV_TOL,
                      f"max diff {dmax:.1e} kW"))
        rc.append(chk("V4", "hour-of-week profile equals the saved Step 4 profile",
                      np.allclose(prof.table.to_numpy(), saved_prof, atol=1e-6)))
        if not all(c["passed"] for c in rc):
            raise Stop(2, checks + rc)

        # ---------------------------------------------------- 3. test scoring
        a.artifact_root.mkdir(parents=True, exist_ok=True)
        with (a.artifact_root / "test_access_log.jsonl").open("a") as f:
            f.write(json.dumps({"time_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                                "event": "test split read", "mode": meta["mode"], "script": SCRIPT_VERSION}) + "\n")
        d_te = tr.issue_days(samples, "test")
        Xt, yt = tr.build(ft, d_te)
        rows_p, rows_s = prim["row"].to_numpy(), te["row"].to_numpy()
        a_p = ds.build_arrays(ft, rows_p, scaler, cfg_ds)
        a_s = ds.build_arrays(ft, rows_s, scaler, cfg_ds)
        y_p = a_p["y_kw"].astype(float)
        if not np.allclose(y_p.ravel(), yt, atol=1e-9):
            raise Stop(2, checks + rc + [chk("V5", "tree targets equal Step 3 targets", False)])
        P = {k: tr.predict(m, Xt).reshape(-1, 24) for k, m in trees.items()}
        P["catboost_ensemble"] = np.mean([P[k] for k in ev["models"]["catboost_members"]], axis=0)
        lp = lstm_predict(ms, lm, device, a_p, scaler)
        cfgname = ctx["lstm"]["selected_config"]
        for s, p in zip(ctx["lstm"]["seeds"], lp["members"]):
            P[f"lstm_{cfgname}_s{s}"] = p
        P[f"lstm_{cfgname}_ensemble"] = lp["ensemble"]
        P.update(baseline_predict(ft, rows_p, a_p, ridge, sar, prof, cfg_bl, splits["test"]["end"]))
        expected = {ev["models"]["final"], *ev["models"]["catboost_members"], *ev["models"]["comparators"]}
        if set(P) != expected:
            raise Stop(2, checks + rc + [chk("V5", "scored models equal the pre-registered list", False, sorted(set(P) ^ expected))])
        long_p = pd.concat([long_format(k, prim["issue_time"], y_p, v) for k, v in P.items()], ignore_index=True)
        ls = lstm_predict(ms, lm, device, a_s, scaler)
        S = {f"lstm_{cfgname}_s{s}": p for s, p in zip(ctx["lstm"]["seeds"], ls["members"])}
        S[f"lstm_{cfgname}_ensemble"] = ls["ensemble"]
        S.update(baseline_predict(ft, rows_s, a_s, ridge, sar, prof, cfg_bl, splits["test"]["end"]))
        long_s = pd.concat([long_format(k, te["issue_time"], a_s["y_kw"], v) for k, v in S.items()], ignore_index=True)

        # ---------------------------------------------------- 4. metrics and comparisons
        nz = ev["near_zero_kw"]
        m_p = mt.table(long_p, nz, ev["reference_model"])
        m_s = mt.table(long_s, nz, ev["reference_model"])
        neg = {"primary": {k: int((np.asarray(v) < 0).sum()) for k, v in P.items()},
               "secondary": {k: int((np.asarray(v) < 0).sum()) for k, v in S.items()}}
        cal = pd.date_range(splits["test"]["start"], splits["test"]["end"].normalize(), freq="D")
        bs = ev["bootstrap"]
        prim_cmp = [mt.block_bootstrap_diff(long_p, x, y, cal, bs["block_days"], bs["resamples"], bs["seed"])
                    for x, y in ev["primary_comparisons"]]
        for c_, h_ in zip(prim_cmp, mt.holm([c_["p_value"] for c_ in prim_cmp], bs["alpha"])):
            c_.update(p_holm=h_["p_holm"], significant=h_["significant"])
        sec_cmp = [mt.block_bootstrap_diff(long_p, x, y, cal, bs["block_days"], bs["resamples"], bs["seed"])
                   for x, y in ev["secondary_comparisons"]]
        statements = []
        for c_ in prim_cmp:
            if c_["significant"]:
                word = "lower" if c_["mean_MAE_diff_kW"] < 0 else "HIGHER"
                statements.append(f"CONFIRMATORY: {c_['model_a']} has significantly {word} test MAE than {c_['model_b']} "
                                  f"({c_['mean_MAE_diff_kW']:+.4f} kW, 95% CI [{c_['ci95_low_kW']:+.4f}, {c_['ci95_high_kW']:+.4f}], "
                                  f"Holm p = {c_['p_holm']:.4f}).")
            else:
                statements.append(f"CONFIRMATORY: no significant difference in test MAE between {c_['model_a']} and {c_['model_b']} "
                                  f"({c_['mean_MAE_diff_kW']:+.4f} kW, 95% CI [{c_['ci95_low_kW']:+.4f}, {c_['ci95_high_kW']:+.4f}], "
                                  f"Holm p = {c_['p_holm']:.4f}); report as comparable, not better.")
        best = m_p.iloc[0]["model"]
        statements.append(f"Lowest test MAE: {best}." + ("" if best == ev["models"]["final"] else
                          f" The final model {ev['models']['final']} is not the best on test; this is reported as is."))
        hz = mt.by_horizon(long_p[long_p["model"].isin([ev["models"]["final"], "ridge", f"lstm_{cfgname}_ensemble", "histgb_s17", "sarima", "seasonal_naive_168h"])])
        hod = mt.by_hour_of_day(long_p[long_p["model"].isin(hz.columns)])

        vres = {r_["model"]: r_["MAE_kW"] for r_ in json.loads((a.root / "reports/trees/trees_results.json").read_text())["metrics"]["primary"]} \
            if (a.root / "reports/trees/trees_results.json").exists() else {}
        for x in ctx["baselines"]["metrics"]["primary"]:
            vres[x["model"]] = x["MAE_kW"]
        lres = a.root / "reports/lstm/lstm_results.json"
        if lres.exists():
            for x in json.loads(lres.read_text())["metrics"]["primary"]:
                vres[x["model"]] = x["MAE_kW"]
        vt = [{"model": r_["model"], "val_MAE_kW": vres.get(r_["model"]), "test_MAE_kW": r_["MAE_kW"]} for r_ in m_p.to_dict("records")]

        # ---------------------------------------------------- 5. outputs
        a.pred_dir.mkdir(parents=True, exist_ok=True)
        f_p, f_s = a.pred_dir / "test_daily.csv", a.pred_dir / "test_hourly_exploratory.csv.gz"
        outputs = {}
        target = a.report_dir / "replay" if a.replay else None
        for df, path, comp in ((long_p, f_p, None), (long_s, f_s, {"method": "gzip", "mtime": 0})):
            o = df.copy()
            for c_ in ("issue_time", "target_time"):
                o[c_] = pd.to_datetime(o[c_]).dt.strftime("%Y-%m-%d %H:%M")
            write_to = (target / path.name) if a.replay else path
            write_to.parent.mkdir(parents=True, exist_ok=True)
            o.to_csv(write_to, index=False, float_format=f"%.{DEC}f", lineterminator="\n", compression=comp)
            outputs[str(path)] = sha256(write_to)
        if a.replay:
            prev = json.loads(lock.read_text())["outputs"]
            same = {k: prev.get(k) == v for k, v in outputs.items()}
            txt = "\n".join(f"{k}: {'IDENTICAL' if s else 'DIFFERENT'}" for k, s in same.items())
            (a.report_dir / "replay_check.txt").write_text(f"Replay {meta['run_utc']} (device {device})\n{txt}\n")
            print(txt)
            return 0 if all(same.values()) else 2
        for p in (f_p, f_s):
            Path(str(p) + ".sha256").write_text(f"{outputs[str(p)]}  {p.name}\n")
        m_p.to_csv(a.report_dir / "metrics_primary.csv", index=False, float_format="%.6f")
        m_s.to_csv(a.report_dir / "metrics_secondary_exploratory.csv", index=False, float_format="%.6f")
        pd.DataFrame(prim_cmp + sec_cmp).to_csv(a.report_dir / "comparisons.csv", index=False, float_format="%.6f")
        hz.to_csv(a.report_dir / "horizon_mae.csv", float_format="%.6f")
        hod.to_csv(a.report_dir / "hour_of_day_mae.csv", float_format="%.6f")
        figs = figures(hz, hod, a.report_dir)
        meta["runtime_s"] = round(time.time() - t0, 1)
        val_mean = float(ds.build_arrays(ft, val["row"].to_numpy(), scaler, cfg_ds)["y_kw"].mean())
        r = jsonable({
            "meta": meta, "config": ev, "integrity_checks": checks, "replay_checks": rc,
            "sets": {"primary_issues": len(prim), "primary_predictions": len(prim) * 24, "secondary_issues": len(te),
                     "period": f"{splits['test']['start']:%Y-%m-%d} to {splits['test']['end']:%Y-%m-%d}",
                     "mean_actual_kw": float(y_p.mean()), "val_mean_actual_kw": val_mean},
            "prediction_files": {"primary": str(f_p), "secondary": str(f_s)}, "observed_load_file": str(a.observed),
            "near_zero_kw": nz, "metrics": {"primary": m_p.to_dict("records"), "secondary": m_s.to_dict("records")},
            "negative_forecasts": neg, "comparisons": {"primary": prim_cmp, "secondary": sec_cmp},
            "statements": statements, "horizon_mae": {int(h): row.to_dict() for h, row in hz.round(6).iterrows()},
            "hour_of_day_mae": {int(h): row.to_dict() for h, row in hod.round(6).iterrows()},
            "validation_vs_test": vt, "figures": figs, "outputs": outputs})
        summary = summary_text(r)
        print(summary)
        (a.report_dir / "test_summary.txt").write_text(summary + "\n")
        (a.report_dir / "test_results.json").write_text(json.dumps(r, indent=2))
        (a.report_dir / "test_report.md").write_text(report_md(r, summary))
        lock.write_text(json.dumps(jsonable({"scored_utc": meta["run_utc"], "script": SCRIPT_VERSION,
                                             "evaluation_config_sha256": meta["config_sha256"],
                                             "tree_frozen_sha256": sha256(a.tree_dir / "frozen.json"),
                                             "lstm_frozen_sha256": sha256(a.lstm_dir / "frozen.json"),
                                             "outputs": outputs, "results_sha256": sha256(a.report_dir / "test_results.json")}),
                                   indent=2) + "\n")
        print(f"\nWritten: {f_p}, {f_s} (+ .sha256), {a.report_dir}/, {lock}")
        return 0
    except Stop as s:
        fail = jsonable({"meta": meta, "status": "FAILED", "exit_code": s.code, "checks": s.checks})
        (a.report_dir / "test_failure.json").write_text(json.dumps(fail, indent=2, default=str))
        stage = {1: "integrity (test split NOT read)", 2: "frozen-model replay", 3: "one-time rule"}[s.code]
        print(f"STEP 6 STOPPED: {stage}.", file=sys.stderr)
        for c in s.checks:
            if not c["passed"]:
                print(f"  [FAIL] {c['id']} {c['check']}: {c.get('detail', '')}", file=sys.stderr)
        return s.code


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", type=Path, default=Path("config/evaluation.json"))
    ap.add_argument("--project-config", type=Path, default=Path("config/project.json"))
    ap.add_argument("--dataset-config", type=Path, default=Path("config/dataset.json"))
    ap.add_argument("--baselines-config", type=Path, default=Path("config/baselines.json"))
    ap.add_argument("--trees-config", type=Path, default=Path("config/trees.json"))
    ap.add_argument("--baselines-results", type=Path, default=Path("reports/baselines/baselines_results.json"))
    ap.add_argument("--baseline-artifacts", type=Path, default=Path("artifacts/baselines"))
    ap.add_argument("--features", type=Path, default=Path("data/features"))
    ap.add_argument("--observed", type=Path, default=Path("data/processed/hourly_load.csv"))
    ap.add_argument("--lstm-dir", type=Path, default=Path("artifacts/lstm"))
    ap.add_argument("--tree-dir", type=Path, default=Path("artifacts/trees"))
    ap.add_argument("--amendment", type=Path, default=Path("docs/selection_amendment.md"))
    ap.add_argument("--artifact-root", type=Path, default=Path("artifacts"))
    ap.add_argument("--pred-dir", type=Path, default=Path("predictions"))
    ap.add_argument("--report-dir", type=Path, default=Path("reports/test"))
    ap.add_argument("--root", type=Path, default=Path("."))
    ap.add_argument("--replay", action="store_true", help="recompute after the one-time scoring and compare, without overwriting")
    ap.add_argument("--no-git", action="store_true", help="skip the git commit check (tests only)")
    return run(ap.parse_args())


if __name__ == "__main__":
    sys.exit(main())
