"""Step 5D: freeze the tree models (CatBoost 3-seed ensemble = final model; histogram
boosting = exploratory comparator) BEFORE any test data are read.

    python scripts/freeze_trees.py

1. Checks: Step 3 files and config unchanged, LSTM freeze and selection rule unchanged,
   the amendment (docs/selection_amendment.md) approved and committed, Step 5B evidence present.
2. Data are truncated at the end of the validation split before anything is built,
   so no test-period value is in memory.
3. Features for the 958 training and 197 validation midnight issues are built from the
   Step 3 feature table and compared with an independent reconstruction that follows the
   exploratory script (hourly_load.csv + ffill(limit=2)).
4. The models are retrained with the unchanged Step 5B settings, and must replay the saved
   Step 5B validation forecasts (tolerance 1e-6 kW). Exit 2 if not.
5. The models are saved, reloaded and must reproduce their forecasts (tolerance 1e-9 kW).
6. Writes artifacts/trees/frozen.json with the SHA-256 of every model file, the feature
   order, the settings, the versions, the data hashes and the amendment hash.

Outputs: artifacts/trees/*, predictions/trees_val_daily.csv (+ .sha256), reports/trees/*
Check:   python scripts/recompute_metrics.py reports/trees/trees_results.json
"""
from __future__ import annotations

import argparse
import hashlib
import json
import platform
import re
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from loadcast import dataset as ds  # noqa: E402
from loadcast import metrics as mt  # noqa: E402
from loadcast import trees as tr  # noqa: E402

SCRIPT_VERSION = "1.0.0"
DEC = 6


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


def md_table(rows, fmt="{:.6f}") -> str:
    if not rows:
        return "_none_\n"
    cols = list(rows[0])
    f = lambda v: fmt.format(v) if isinstance(v, float) else ("" if v is None else str(v))
    return "\n".join(["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)] +
                     ["| " + " | ".join(f(r[c]) for c in cols) + " |" for r in rows]) + "\n"


# --------------------------------------------------------------- checks
def git_committed(path: Path) -> tuple[bool, str]:
    try:
        log = subprocess.run(["git", "log", "-1", "--format=%H %cI", "--", str(path)], cwd=ROOT,
                             capture_output=True, text=True, check=True).stdout.strip()
        dirty = subprocess.run(["git", "status", "--porcelain", "--", str(path)], cwd=ROOT,
                               capture_output=True, text=True, check=True).stdout.strip()
        return bool(log) and not dirty, log or "not committed"
    except (subprocess.CalledProcessError, FileNotFoundError):
        return False, "git not available"


def input_checks(a, cfg) -> list[dict]:
    c = []
    man = json.loads((a.features / "split_manifest.json").read_text())
    for name in ("hourly_features.csv", "samples.csv", "scaler.json"):
        p = a.features / name
        c.append(chk(f"T{len(c) + 1}", f"{name} matches its Step 3 checksum",
                     p.exists() and sha256(p) == Path(str(p) + ".sha256").read_text().split()[0]))
    c.append(chk(f"T{len(c) + 1}", "config/dataset.json unchanged since Step 3", sha256(a.dataset_config) == man["config_sha256"]))
    bres = json.loads(a.baselines_results.read_text())
    c.append(chk(f"T{len(c) + 1}", "config/baselines.json (original selection rule) unchanged",
                 sha256(a.baselines_config) == bres["meta"]["config_sha256"]))
    fz = a.lstm_dir / "frozen.json"
    lstm_sha = sha256(fz) if fz.exists() else ""
    c.append(chk(f"T{len(c) + 1}", "LSTM freeze unchanged (artifacts/lstm/frozen.json)",
                 lstm_sha.startswith(cfg["expected"]["lstm_frozen_sha256_prefix"]), lstm_sha[:16]))
    am = a.amendment
    text = am.read_text() if am.exists() else ""
    m = re.search(r"Approved by:\s*`?([^`\n]*)`?", text)
    approved = bool(m) and m.group(1).strip("_ ").strip() != ""
    c.append(chk(f"T{len(c) + 1}", "selection amendment present and approved (name on the approval line)",
                 approved, m.group(1).strip() if m else "missing"))
    if a.no_git:
        c.append(chk(f"T{len(c) + 1}", "amendment committed to git before the freeze", True, "skipped (--no-git, tests only)"))
    else:
        ok, info = git_committed(am)
        c.append(chk(f"T{len(c) + 1}", "amendment committed to git before the freeze (and unchanged since)", ok, info))
    for k, p in cfg["step5b_evidence"].items():
        c.append(chk(f"T{len(c) + 1}", f"Step 5B evidence present: {k}", (a.root / p).exists(), p))
    return c


# ------------------------------------------------- independent reconstruction
def independent_features(hourly_csv: Path, days: pd.DatetimeIndex, end: pd.Timestamp, nrows: int) -> np.ndarray:
    """Follows the exploratory path (try_boosting.py / verify_step5b.py): raw hourly
    load, ffill(limit=2), features written out again here (not via trees.day_features)."""
    d = pd.read_csv(hourly_csv, keep_default_na=False, na_values=[""], usecols=["timestamp", "load_kw"], nrows=nrows)
    d["timestamp"] = pd.to_datetime(d["timestamp"], format="%Y-%m-%d %H:%M")
    s = d.set_index("timestamp")["load_kw"].loc[:end]
    filled = s.ffill(limit=2).to_numpy()
    out = []
    for day in days:
        i = s.index.get_loc(day)
        hist = filled[i - 168:i]
        dd = hist.reshape(7, 24)
        fixed = [day.weekday(), int(day.weekday() >= 5), day.month, hist[-1], hist[-3:].mean(),
                 hist[-24:].mean(), hist[-24:].max(), hist.mean(), hist.std(), np.median(hist),
                 dd[:, 18:23].mean()]
        out.append(np.column_stack([np.arange(24), dd.T, dd.mean(0), np.median(dd, axis=0), dd.std(0),
                                    dd[-3:].mean(0), np.tile(fixed, (24, 1))]))
    return np.vstack(out)


def read_evidence(path: Path, times: pd.DatetimeIndex, y: np.ndarray, col: str) -> np.ndarray:
    d = pd.read_csv(path)
    d["target_time"] = pd.to_datetime(d["target_time"])
    d = d.set_index("target_time").sort_index()
    if not d.index.equals(times):
        raise ValueError(f"{path}: target times differ from the validation grid")
    if not np.allclose(d["y_true"].to_numpy(), y, atol=1e-5):
        raise ValueError(f"{path}: y_true differs from the observed load")
    return d[col].to_numpy(dtype=float)


def long_format(model, days, y_true, y_pred):
    issue = np.repeat(days.to_numpy(), 24)
    hz = np.tile(np.arange(1, 25), len(days))
    return pd.DataFrame({"model": model, "issue_time": issue,
                         "target_time": issue + (hz - 1) * np.timedelta64(1, "h"), "horizon": hz,
                         "y_true": np.round(y_true, DEC), "y_pred": np.round(y_pred, DEC)})


# ----------------------------------------------------------------- main
def run(a) -> int:
    t0 = time.time()
    import catboost
    import joblib
    import sklearn
    cfg = json.loads(a.config.read_text())
    a.report_dir.mkdir(parents=True, exist_ok=True)
    meta = {"script_version": SCRIPT_VERSION, "run_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "python": platform.python_version(), "numpy": np.__version__, "pandas": pd.__version__,
            "catboost": catboost.__version__, "sklearn": sklearn.__version__, "config_sha256": sha256(a.config)}
    try:
        checks = input_checks(a, cfg)
        if not all(c["passed"] for c in checks):
            raise Stop(1, checks)

        man = json.loads((a.features / "split_manifest.json").read_text())
        val_end = pd.Timestamp(man["splits"]["val"]["end"])
        n_rows = int((val_end - pd.Timestamp(man["splits"]["train"]["start"])) / pd.Timedelta(hours=1)) + 1
        ft, samples, _ = ds.load_built(a.features, nrows=n_rows)   # rows end at the last validation hour
        d_tr, d_va = tr.issue_days(samples, "train"), tr.issue_days(samples, "val")
        checks.append(chk("T12", "midnight issues: train / validation", len(d_tr) == cfg["expected"]["train_midnight_issues"]
                          and len(d_va) == cfg["expected"]["val_midnight_issues"], f"{len(d_tr)} / {len(d_va)}"))
        checks.append(chk("T13", "feature order equals config/trees.json", tr.FEATURES == cfg["features"]
                          and tr.CATS == cfg["catboost_categorical"], f"{len(tr.FEATURES)} features"))
        X_tr, y_tr = tr.build(ft, d_tr)
        X_va, y_va = tr.build(ft, d_va)
        ind = np.vstack([independent_features(a.observed, d, val_end, n_rows) for d in (d_tr, d_va)])
        diff = float(np.max(np.abs(ind - np.vstack([X_tr, X_va]))))
        checks.append(chk("T14", "features equal an independent reconstruction from hourly_load.csv + ffill(limit=2)",
                          diff <= 1e-10, f"max diff {diff:.1e}"))
        checks.append(chk("T15", "no test-period row read (both files read only up to the last validation hour)",
                          ft.index.max() == val_end and ft.index[0] == pd.Timestamp(man["splits"]["train"]["start"]),
                          f"{len(ft)} rows, last {val_end}"))
        if not all(c["passed"] for c in checks):
            raise Stop(1, checks)

        # ------------------------------------------------ retrain with Step 5B settings
        models, preds, timing = {}, {}, {}
        t = time.time()
        models["histgb_s17"] = tr.fit_histgb(X_tr, y_tr, cfg["histgb"])
        preds["histgb_s17"] = tr.predict(models["histgb_s17"], X_va)
        timing["histgb_s17"] = round(time.time() - t, 1)
        for s in cfg["catboost_seeds"]:
            t = time.time()
            print(f"training catboost seed {s}", flush=True)
            models[f"catboost_s{s}"] = tr.fit_catboost(X_tr, y_tr, cfg["catboost"], s)
            preds[f"catboost_s{s}"] = tr.predict(models[f"catboost_s{s}"], X_va)
            timing[f"catboost_s{s}"] = round(time.time() - t, 1)
        seeds = [f"catboost_s{s}" for s in cfg["catboost_seeds"]]
        preds["catboost_ensemble"] = np.mean([preds[k] for k in seeds], axis=0)

        # ------------------------------------------------ replay Step 5B evidence
        times = pd.DatetimeIndex(np.repeat(d_va.to_numpy(), 24)) + pd.to_timedelta(np.tile(np.arange(24), len(d_va)), unit="h")
        ev = cfg["step5b_evidence"]
        ref = {"histgb_s17": read_evidence(a.root / ev["histgb"], times, y_va, "y_pred"),
               "catboost_s17": read_evidence(a.root / ev["catboost_s17"], times, y_va, "y_pred")}
        vr = a.root / ev["verification_run"]
        for k, col in (("catboost_s29", "cat_29"), ("catboost_s43", "cat_43"), ("catboost_ensemble", "cat_ensemble")):
            ref[k] = read_evidence(vr, times, y_va, col)
        replay = {k: float(np.max(np.abs(preds[k] - ref[k]))) for k in ref}
        tol = cfg["replay_tolerance_kw"]
        vchecks = [chk("R1", "retrained models replay the saved Step 5B validation forecasts",
                       all(v <= tol for v in replay.values()) or a.accept_replay_drift,
                       {k: f"{v:.1e}" for k, v in replay.items()} | ({"accepted_drift": True} if a.accept_replay_drift
                                                                    and any(v > tol for v in replay.values()) else {}))]
        if not vchecks[-1]["passed"]:
            raise Stop(2, checks + vchecks)

        # ------------------------------------------------ save, reload, hash
        out = a.artifact_dir
        out.mkdir(parents=True, exist_ok=True)
        files = {}
        for k, m in models.items():
            if k.startswith("catboost"):
                p = out / f"{k}.cbm"
                m.save_model(str(p))
            else:
                p = out / f"{k}.joblib"
                joblib.dump(m, p)
            files[p.name] = sha256(p)
        (out / "feature_order.json").write_text(json.dumps({"features": tr.FEATURES, "catboost_categorical": tr.CATS,
                                                            "issue_hour": 0, "definition": "src/loadcast/trees.py day_features"},
                                                           indent=2) + "\n")
        files["feature_order.json"] = sha256(out / "feature_order.json")
        reloaded = {}
        for k in models:
            if k.startswith("catboost"):
                m = catboost.CatBoostRegressor()
                m.load_model(str(out / f"{k}.cbm"))
            else:
                m = joblib.load(out / f"{k}.joblib")
            reloaded[k] = tr.predict(m, X_va)
        reloaded["catboost_ensemble"] = np.mean([reloaded[k] for k in seeds], axis=0)
        rl = {k: float(np.max(np.abs(reloaded[k] - preds[k]))) for k in preds}
        vchecks.append(chk("R2", "saved model files reload and reproduce their forecasts",
                           all(v <= cfg["reload_tolerance_kw"] for v in rl.values()), {k: f"{v:.1e}" for k, v in rl.items()}))
        if not vchecks[-1]["passed"]:
            raise Stop(2, checks + vchecks)

        # ------------------------------------------------ validation record
        long = pd.concat([long_format(k, d_va, y_va, p) for k, p in preds.items()], ignore_index=True)
        neg = {k: int((p < 0).sum()) for k, p in preds.items()}
        a.pred_dir.mkdir(parents=True, exist_ok=True)
        f_p = a.pred_dir / "trees_val_daily.csv"
        o = long.copy()
        for c in ("issue_time", "target_time"):
            o[c] = pd.to_datetime(o[c]).dt.strftime("%Y-%m-%d %H:%M")
        o.to_csv(f_p, index=False, float_format=f"%.{DEC}f", lineterminator="\n")
        Path(str(f_p) + ".sha256").write_text(f"{sha256(f_p)}  {f_p.name}\n")
        m_prim = mt.table(long, cfg["near_zero_kw"])

        frozen = {
            "frozen_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "final_model": "catboost_ensemble", "definition": cfg["final_model"],
            "members": [f"{k}.cbm" for k in seeds], "ensemble_weights": [1 / len(seeds)] * len(seeds),
            "comparators_frozen_here": ["histgb_s17.joblib"],
            "other_frozen_comparators": {"LSTM-B ensemble": "artifacts/lstm/frozen.json"},
            "files": files, "issue_hour": 0, "features": tr.FEATURES, "catboost_categorical": tr.CATS,
            "settings": {"histgb": cfg["histgb"], "catboost": cfg["catboost"], "seeds": cfg["catboost_seeds"]},
            "versions": {k: meta[k] for k in ("python", "numpy", "pandas", "catboost", "sklearn")},
            "inputs": {"hourly_features.csv": sha256(a.features / "hourly_features.csv"), "samples.csv": sha256(a.features / "samples.csv"),
                       "config/dataset.json": sha256(a.dataset_config), "config/trees.json": meta["config_sha256"],
                       "config/baselines.json": sha256(a.baselines_config), "artifacts/lstm/frozen.json": sha256(a.lstm_dir / "frozen.json"),
                       "docs/selection_amendment.md": sha256(a.amendment)},
            "validation_primary": {r["model"]: {"MAE_kW": r["MAE_kW"], "RMSE_kW": r["RMSE_kW"], "MAPE_pct": r["MAPE_pct"]}
                                   for r in m_prim.to_dict("records")},
            "negative_forecasts_validation": neg,
            "rule": "Step 6 verifies every hash above before reading the test split. No model, feature, setting or rule changes after Step 6.",
        }
        fz = out / "frozen.json"
        fz.write_text(json.dumps(jsonable(frozen), indent=2) + "\n")
        fz_sha = sha256(fz)
        Path(str(fz) + ".sha256").write_text(f"{fz_sha}  frozen.json\n")

        meta["runtime_s"] = round(time.time() - t0, 1)
        r = jsonable({"meta": meta, "config": cfg, "input_checks": checks, "validity_checks": vchecks,
                      "replay_max_abs_diff_kW": replay, "reload_max_abs_diff_kW": rl, "timing_s": timing,
                      "prediction_files": {"primary": str(f_p)}, "observed_load_file": str(a.observed),
                      "near_zero_kw": cfg["near_zero_kw"], "metrics": {"primary": m_prim.to_dict("records")},
                      "negative_forecasts_validation": neg, "frozen": frozen, "frozen_sha256": fz_sha})
        L = ["=" * 76, f"TREE FREEZE  {meta['run_utc']}  (script {SCRIPT_VERSION}; catboost {meta['catboost']}, sklearn {meta['sklearn']})",
             "=" * 76, f"Input checks      {sum(c['passed'] for c in checks)}/{len(checks)} passed",
             f"Replay of 5B      max |diff| {max(replay.values()):.1e} kW  (tolerance {tol})",
             f"Reload            max |diff| {max(rl.values()):.1e} kW", "-" * 76,
             f"{'model':<20}{'MAE kW':>10}{'RMSE kW':>10}{'MAPE %':>9}{'neg. fc':>9}   (validation, 00:00 issues)"]
        for row in m_prim.to_dict("records"):
            L.append(f"{row['model']:<20}{row['MAE_kW']:>10.6f}{row['RMSE_kW']:>10.6f}{row['MAPE_pct']:>9.2f}{neg[row['model']]:>9}")
        L += ["-" * 76, f"Frozen            artifacts/trees/frozen.json  sha256 {fz_sha[:16]}..", "=" * 76]
        summary = "\n".join(L)
        print(summary)
        (a.report_dir / "trees_summary.txt").write_text(summary + "\n")
        (a.report_dir / "trees_results.json").write_text(json.dumps(r, indent=2))
        (a.report_dir / "trees_report.md").write_text(f"""# Tree models: freeze record (Step 5D)

Generated by `scripts/freeze_trees.py` v{SCRIPT_VERSION} on {meta['run_utc']}; runtime {meta['runtime_s']} s.
Status of the models: **exploratory in origin (Step 5B), frozen here before any test data were read.**

## Summary
```
{summary}
```

## Input checks
{md_table(checks)}
## Replay, reload and validity
{md_table(vchecks)}
## Validation metrics (primary set, 00:00 issues)
{md_table(m_prim.to_dict('records'))}
Negative forecasts (kept raw, flagged): {neg}

## Frozen files
{md_table([{'file': k, 'sha256': v} for k, v in files.items()])}
`artifacts/trees/frozen.json` SHA-256: `{fz_sha}`

Recompute: `python scripts/recompute_metrics.py reports/trees/trees_results.json`
""")
        return 0
    except Stop as s:
        fail = jsonable({"meta": meta, "status": "FAILED", "exit_code": s.code,
                         "stage": "input checks" if s.code == 1 else "replay/reload", "checks": s.checks})
        (a.report_dir / "trees_failure.json").write_text(json.dumps(fail, indent=2, default=str))
        print(f"FREEZE STOPPED ({fail['stage']} failed). Nothing was frozen.", file=sys.stderr)
        for c in s.checks:
            if not c["passed"]:
                print(f"  [FAIL] {c['id']} {c['check']}: {c.get('detail', '')}", file=sys.stderr)
        return s.code


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", type=Path, default=Path("config/trees.json"))
    ap.add_argument("--dataset-config", type=Path, default=Path("config/dataset.json"))
    ap.add_argument("--baselines-config", type=Path, default=Path("config/baselines.json"))
    ap.add_argument("--baselines-results", type=Path, default=Path("reports/baselines/baselines_results.json"))
    ap.add_argument("--features", type=Path, default=Path("data/features"))
    ap.add_argument("--observed", type=Path, default=Path("data/processed/hourly_load.csv"))
    ap.add_argument("--lstm-dir", type=Path, default=Path("artifacts/lstm"))
    ap.add_argument("--amendment", type=Path, default=Path("docs/selection_amendment.md"))
    ap.add_argument("--root", type=Path, default=Path("."), help="base folder of the Step 5B evidence paths")
    ap.add_argument("--artifact-dir", type=Path, default=Path("artifacts/trees"))
    ap.add_argument("--pred-dir", type=Path, default=Path("predictions"))
    ap.add_argument("--report-dir", type=Path, default=Path("reports/trees"))
    ap.add_argument("--no-git", action="store_true", help="skip the git commit check (tests only)")
    ap.add_argument("--accept-replay-drift", action="store_true",
                    help="freeze even if the retrained models differ from Step 5B (the drift is recorded)")
    return run(ap.parse_args())


if __name__ == "__main__":
    sys.exit(main())
