"""Step 7: build one evidence record per test forecast (192 days, issued at 00:00).

    python scripts/build_evidence.py

Inputs (all frozen or committed): the CatBoost ensemble (artifacts/trees), its saved
validation and test forecasts, the Step 3 causal input values, config/evidence.json.
Records contain NO actual load of the forecast day; actuals go to a separate file.

Checks
  E*  frozen models and committed forecasts unchanged (exit 1)
  C1  the models reproduce the committed test forecasts exactly
  C2  SHAP additivity: base value + contributions = forecast, every hour
  C3  causality: changing every value from the forecast day on leaves the record unchanged
  C4  no record contains the forecast day's actual load
  C5  every missing field is flagged
  C6  independent hand check of selected records from the raw files
  (exit 2 if any fails; nothing is written to evidence/ in that case)

Outputs: evidence/test/<YYYY-MM-DD>.json, evidence/index.csv, evidence/actuals_test.csv,
         evidence/manifest.json (+ .sha256), reports/evidence/*
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import platform
import shutil
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from loadcast import dataset as ds  # noqa: E402
from loadcast import evidence as evm  # noqa: E402
from loadcast import trees as tr  # noqa: E402

SCRIPT_VERSION = "1.0.0"
CSV_TOL = 6e-7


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


def md_table(rows, fmt="{:.3f}") -> str:
    if not rows:
        return "_none_\n"
    cols = list(rows[0])
    f = lambda v: fmt.format(v) if isinstance(v, float) else ("" if v is None else str(v))
    return "\n".join(["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)] +
                     ["| " + " | ".join(f(r[c]) for c in cols) + " |" for r in rows]) + "\n"


def read_pred(path: Path, model: str) -> pd.DataFrame:
    d = pd.read_csv(path)
    d = d[d["model"] == model].copy()
    for c in ("issue_time", "target_time"):
        d[c] = pd.to_datetime(d[c], format="%Y-%m-%d %H:%M")
    return d.sort_values(["issue_time", "horizon"]).reset_index(drop=True)


# ------------------------------------------------------------------ checks
def integrity(a, proj) -> list[dict]:
    c = []
    add = lambda n, ok, d="": c.append(chk(f"E{len(c) + 1}", n, ok, d))
    for name in ("hourly_features.csv", "samples.csv", "scaler.json"):
        p = a.features / name
        add(f"{name} matches its Step 3 checksum", sha256(p) == Path(str(p) + ".sha256").read_text().split()[0])
    fz_p = a.tree_dir / "frozen.json"
    fz_sha = sha256(fz_p)
    add("tree freeze unchanged", fz_sha.startswith(proj["frozen_models"]["catboost"]["sha256_prefix"]), fz_sha[:16])
    fz = json.loads(fz_p.read_text())
    bad = [k for k, v in fz["files"].items() if sha256(a.tree_dir / k) != v]
    add("CatBoost member files match frozen hashes", not bad, bad or ", ".join(fz["members"]))
    lock = json.loads(a.test_lock.read_text()) if a.test_lock.exists() else {}
    tp = a.pred_dir / "test_daily.csv"
    add("Step 6 completed and test forecasts unchanged (test_lock.json)",
        bool(lock) and lock["outputs"].get(str(Path("predictions") / "test_daily.csv"), lock["outputs"].get(str(tp))) == sha256(tp))
    vp = a.pred_dir / "trees_val_daily.csv"
    add("validation forecasts of the trees unchanged", sha256(vp) == Path(str(vp) + ".sha256").read_text().split()[0])
    return c


# --------------------------------------------------------- hand check
def hand_check(day, rec, hourly_csv: Path, past: pd.DataFrame, test_pred: pd.DataFrame, windows) -> list[dict]:
    """Recompute selected record values from the raw files with plain Python."""
    d = pd.read_csv(hourly_csv, keep_default_na=False, na_values=[""], usecols=["timestamp", "load_kw"])
    d["timestamp"] = pd.to_datetime(d["timestamp"], format="%Y-%m-%d %H:%M")
    s = d.set_index("timestamp")["load_kw"].loc[:day - pd.Timedelta(hours=1)].ffill(limit=2)
    week = s.iloc[-168:].tolist()
    yd = week[-24:]
    fc = test_pred[test_pred["issue_time"] == day]["y_pred"].tolist()
    rows = [("recent_load.yesterday_mean_kw", sum(yd) / 24, rec["recent_load"]["yesterday_mean_kw"]),
            ("recent_load.yesterday_peak_kw", max(yd), rec["recent_load"]["yesterday_peak_kw"]),
            ("recent_load.week_mean_kw", sum(week) / 168, rec["recent_load"]["week_mean_kw"]),
            ("forecast.mean_kw", sum(fc) / 24, rec["forecast"]["mean_kw"]),
            ("forecast.peak_kw", max(fc), rec["forecast"]["peak_kw"]),
            ("forecast.sum_of_hourly_forecasts_kwh", sum(fc), rec["forecast"]["sum_of_hourly_forecasts_kwh"])]
    for w in windows:
        p = past[(past["issue_time"] >= day - pd.Timedelta(days=w)) & (past["target_time"] < day)]
        e = [a - b for a, b in zip(p["y_true"], p["y_pred"])]
        if e:
            rows += [(f"historical_residuals.last_{w}_days.mean_kw", sum(e) / len(e), rec["historical_residuals"][f"last_{w}_days"]["mean_kw"]),
                     (f"historical_residuals.last_{w}_days.mae_kw", sum(abs(x) for x in e) / len(e),
                      rec["historical_residuals"][f"last_{w}_days"]["mae_kw"])]
    return [{"day": f"{day:%Y-%m-%d}", "field": k, "recomputed": round(v, 3) + 0.0, "record": rv,
             "match": abs(round(v, 3) - rv) <= 0.0015} for k, v, rv in rows]


# ------------------------------------------------------------------ main
def run(a) -> int:
    t0 = time.time()
    import catboost
    cfg = json.loads(a.config.read_text())
    proj = json.loads(a.project_config.read_text())
    a.report_dir.mkdir(parents=True, exist_ok=True)
    meta_run = {"script_version": SCRIPT_VERSION, "run_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                "python": platform.python_version(), "catboost": catboost.__version__, "config_sha256": sha256(a.config)}
    try:
        checks = integrity(a, proj)
        if not all(c["passed"] for c in checks):
            raise Stop(1, checks)
        fz = json.loads((a.tree_dir / "frozen.json").read_text())
        models = []
        for f in fz["members"]:
            m = catboost.CatBoostRegressor()
            m.load_model(str(a.tree_dir / f))
            models.append(m)
        ft, samples, _ = ds.load_built(a.features)
        days = tr.issue_days(samples, "test")
        checks.append(chk(f"E{len(checks) + 1}", "number of test forecast days", len(days) == cfg["expected_days"], len(days)))
        if not all(c["passed"] for c in checks):
            raise Stop(1, checks)
        val_pred = read_pred(a.pred_dir / "trees_val_daily.csv", "catboost_ensemble")
        test_pred = read_pred(a.pred_dir / "test_daily.csv", "catboost_ensemble")
        past = pd.concat([val_pred, test_pred], ignore_index=True)[["issue_time", "target_time", "y_true", "y_pred"]]
        band = evm.error_band(val_pred, cfg["error_band"]["quantiles"])
        tres = json.loads(a.trees_results.read_text())
        vmet = next(m for m in tres["metrics"]["primary"] if m["model"] == "catboost_ensemble")
        bias = vmet["ME_kW"]
        caveats = list(cfg["caveats"]) + [
            f"On validation (2009-09-20 to 2010-04-23) the model's hourly forecasts were on average {abs(bias):.3f} kW "
            f"{'below' if bias < 0 else 'above'} the actual load (validation MAE {vmet['MAE_kW']:.3f} kW)."]
        meta = {"model": {"name": "catboost_ensemble", "definition": fz["definition"], "members": fz["members"],
                          "frozen_json_sha256": sha256(a.tree_dir / "frozen.json"),
                          "training_period": "2006-12-17 to 2009-09-19 (958 forecasts issued at 00:00)",
                          "validation_mae_kw": round(vmet["MAE_kW"], 3)},
                "caveats": caveats,
                "sources": {"artifacts/trees/frozen.json": sha256(a.tree_dir / "frozen.json"),
                            "data/features/hourly_features.csv": sha256(a.features / "hourly_features.csv"),
                            "predictions/trees_val_daily.csv": sha256(a.pred_dir / "trees_val_daily.csv"),
                            "predictions/test_daily.csv": sha256(a.pred_dir / "test_daily.csv"),
                            "config/evidence.json": meta_run["config_sha256"]}}
        x_in, filled = ft["load_input_kw"], ft["input_filled"]

        # ------------------------------------------------ records
        records, add_errs, rep_err = {}, [], 0.0
        for day in days:
            rec, ae, f = evm.build_record(day, x_in, filled, models, past, band, cfg, meta)
            saved = test_pred[test_pred["issue_time"] == day]["y_pred"].to_numpy()
            rep_err = max(rep_err, float(np.max(np.abs(np.round(f, 6) - saved))))
            add_errs.append(ae)
            records[day] = rec
        vc = [chk("C1", "frozen models reproduce the committed test forecasts", rep_err <= CSV_TOL, f"max diff {rep_err:.1e} kW"),
              chk("C2", "SHAP additivity: base + contributions = forecast (every hour)",
                  max(add_errs) <= cfg["checks"]["shap_additivity_tolerance_kw"], f"max error {max(add_errs):.1e} kW")]

        # C3 causality
        rng = np.random.default_rng(20261224)
        pick = [days[i] for i in sorted(rng.choice(len(days), min(cfg["checks"]["perturbation_days"], len(days)), replace=False))]
        changed = 0
        for day in pick:
            load = ft["load_kw"].copy()
            fut = load.index >= day
            load[fut] = rng.uniform(0.1, 8.0, fut.sum())
            load[fut & (rng.random(len(load)) < 0.1)] = np.nan
            cf = ds.causal_fill(load, 2)
            p2 = past.copy()
            m2 = p2["target_time"] >= day
            p2.loc[m2, ["y_true", "y_pred"]] = rng.uniform(0.1, 8.0, (m2.sum(), 2))
            rec2, _, _ = evm.build_record(day, cf["load_input_kw"], cf["input_filled"], models, p2, band, cfg, meta)
            changed += json.dumps(rec2, sort_keys=True) != json.dumps(records[day], sort_keys=True)
        vc.append(chk("C3", "changing every value from the forecast day on leaves the record unchanged", changed == 0,
                      f"{len(pick)} days perturbed, {changed} records changed"))

        # C4 no actual of the forecast day: no actual-outcome field exists in any record
        # (C3 already shows the records do not depend on the forecast day's actuals)
        def keys(o):
            if isinstance(o, dict):
                for k, v in o.items():
                    yield k
                    yield from keys(v)
            elif isinstance(o, list):
                for v in o:
                    yield from keys(v)
        bad_keys = {k for rcd in records.values() for k in keys(rcd) if any(w in k.lower() for w in ("actual", "y_true", "observed_load"))}
        vc.append(chk("C4", "records contain no actual load of the forecast day (actuals in a separate file)",
                      not bad_keys, sorted(bad_keys) or "no actual-outcome field in any record"))

        # C5 missing fields flagged
        unflagged = [d.strftime("%Y-%m-%d") for d, rcd in records.items() if evm.missing_fields(rcd) and "MISSING_FIELD" not in rcd["flags"]]
        vc.append(chk("C5", "every missing field is flagged", not unflagged, unflagged or "no unflagged gaps"))

        # C6 hand check
        fd = [d for d, rcd in records.items() if rcd["recent_load"]["filled_input_hours"] > 0]
        hc_days = [days[0], days[len(days) // 2], fd[0] if fd else days[-1]][: cfg["checks"]["hand_check_days"]]
        hc = [row for d in hc_days for row in hand_check(d, records[d], a.observed, past, test_pred, cfg["residual_windows_days"])]
        vc.append(chk("C6", "independent hand check of selected records from the raw files",
                      all(x["match"] for x in hc), f"{len(hc)} values on {len(hc_days)} days"))
        if not all(c["passed"] for c in vc):
            raise Stop(2, checks + vc)

        # ------------------------------------------------ write (atomic)
        out = a.out_dir
        tmp = out.parent / f".{out.name}.tmp"
        if tmp.exists():
            shutil.rmtree(tmp)
        (tmp / "test").mkdir(parents=True)
        idx = []
        for day, rcd in records.items():
            p = tmp / "test" / f"{day:%Y-%m-%d}.json"
            p.write_text(json.dumps(rcd, indent=1) + "\n")
            idx.append({"forecast_day": f"{day:%Y-%m-%d}", "file": f"test/{p.name}", "sha256": sha256(p),
                        "mean_kw": rcd["forecast"]["mean_kw"], "peak_kw": rcd["forecast"]["peak_kw"],
                        "peak_time": rcd["forecast"]["peak_time"], "flags": ";".join(rcd["flags"])})
        pd.DataFrame(idx).to_csv(tmp / "index.csv", index=False, lineterminator="\n")
        act = test_pred[["issue_time", "target_time", "y_true"]].rename(columns={"y_true": "actual_kw"})
        for c in ("issue_time", "target_time"):
            act[c] = act[c].dt.strftime("%Y-%m-%d %H:%M")
        act.to_csv(tmp / "actuals_test.csv", index=False, float_format="%.6f", lineterminator="\n")
        manifest = {"record_version": cfg["record_version"], "built_utc": meta_run["run_utc"], "script": SCRIPT_VERSION,
                    "records": len(records), "index_sha256": sha256(tmp / "index.csv"),
                    "actuals_file": "actuals_test.csv (evaluation only; not part of any record)",
                    "actuals_sha256": sha256(tmp / "actuals_test.csv"), "model": meta["model"], "sources": meta["sources"]}
        (tmp / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
        (tmp / "manifest.json.sha256").write_text(f"{sha256(tmp / 'manifest.json')}  manifest.json\n")
        if out.exists():
            shutil.rmtree(out)
        tmp.rename(out)

        # ------------------------------------------------ report (evaluation uses actuals here only)
        cover = []
        for day, rcd in records.items():
            y = test_pred[test_pred["issue_time"] == day]["y_true"].to_numpy()
            lo = np.array([h["band_p10_kw"] for h in rcd["forecast"]["hourly"]])
            hi = np.array([h["band_p90_kw"] for h in rcd["forecast"]["hourly"]])
            cover.append(((y >= lo) & (y <= hi)).mean())
        flags = pd.Series([f for rcd in records.values() for f in rcd["flags"]]).value_counts().to_dict()
        gimp = pd.DataFrame([{g["group"]: abs(g["contribution_kw"]) for g in rcd["shap"]["groups"]} for rcd in records.values()]).mean()
        fimp = pd.DataFrame([{c["feature"]: abs(c["contribution_kw"]) for c in rcd["shap"]["daily_mean_contributions"]}
                             for rcd in records.values()]).mean().sort_values(ascending=False)
        figs = []
        try:
            import matplotlib
            matplotlib.use("Agg")
            import matplotlib.pyplot as plt
            fig, ax = plt.subplots(figsize=(7, 5), dpi=150)
            top = fimp.iloc[:12][::-1]
            ax.barh(top.index, top.values, color="#2E75B6")
            ax.set_xlabel("mean |daily SHAP contribution| (kW)")
            ax.set_title("Which inputs moved the test forecasts most (192 days)", fontsize=10)
            ax.spines[["top", "right"]].set_visible(False)
            fig.tight_layout()
            fig.savefig(a.report_dir / "shap_global.png")
            plt.close(fig)
            figs.append("shap_global.png")
        except ImportError:
            pass
        meta_run["runtime_s"] = round(time.time() - t0, 1)
        res = {"meta": meta_run, "config": cfg, "integrity_checks": checks, "validity_checks": vc, "records": len(records),
               "flags": flags, "band_coverage_test_pct": round(100 * float(np.mean(cover)), 1),
               "shap_group_mean_abs_kw": {k: round(float(v), 4) for k, v in gimp.items()},
               "shap_feature_mean_abs_kw": {k: round(float(v), 4) for k, v in fimp.items()},
               "hand_check": hc, "example_record": f"evidence/test/{days[0]:%Y-%m-%d}.json", "figures": figs,
               "manifest_sha256": sha256(out / "manifest.json")}
        L = ["=" * 78, f"EVIDENCE  {meta_run['run_utc']}  (script {SCRIPT_VERSION}, record v{cfg['record_version']})", "=" * 78,
             f"Checks            integrity {sum(c['passed'] for c in checks)}/{len(checks)}, validity {sum(c['passed'] for c in vc)}/{len(vc)}",
             f"Records           {len(records)} (evidence/test/), actuals kept separately (evidence/actuals_test.csv)",
             f"SHAP additivity   max error {max(add_errs):.1e} kW;  reproduction of test forecasts {rep_err:.1e} kW",
             f"Error band        nominal 80%, observed coverage on test {res['band_coverage_test_pct']}% (evaluation only)",
             f"Flags             {flags}",
             "SHAP groups       " + ", ".join(f"{k} {v:.3f}" for k, v in sorted(res['shap_group_mean_abs_kw'].items(), key=lambda kv: -kv[1])),
             f"Top features      " + ", ".join(f"{k} {v:.3f}" for k, v in list(res['shap_feature_mean_abs_kw'].items())[:5]),
             f"Manifest          evidence/manifest.json  sha256 {res['manifest_sha256'][:16]}..", "=" * 78]
        summary = "\n".join(L)
        print(summary)
        (a.report_dir / "evidence_summary.txt").write_text(summary + "\n")
        (a.report_dir / "evidence_results.json").write_text(json.dumps(res, indent=2, default=str))
        (a.report_dir / "evidence_report.md").write_text(f"""# Explanation evidence (Step 7)

Generated by `scripts/build_evidence.py` v{SCRIPT_VERSION} on {meta_run['run_utc']} (runtime {meta_run['runtime_s']} s).
One record per test forecast in `evidence/test/`. Records contain only information available at 00:00 of the forecast day.

## Summary
```
{summary}
```

## Checks
{md_table(checks + vc)}
## Record contents
| block | content |
|---|---|
| forecast | 24 hourly values with the 10-90% validation error band; mean, min, peak (+ times), sum of hourly forecasts |
| recent_load | input window: yesterday mean/peak/min (+ times), week mean/peak, filled input hours |
| historical_residuals | actual - predicted of the model's earlier forecasts, last 7 and last 28 days |
| shap | base value, daily mean contribution of all 23 features, top 5, 5 groups, peak hour top 3; full 24 x 23 detail |
| sensitivity_test | yesterday replaced by the same hours a week earlier; change in mean, peak, largest hourly change |
| flags / caveats | {', '.join(sorted(flags)) or 'none'}; {len(caveats)} fixed caveats |

## Error band (evaluation, uses test actuals; not part of any record)
Nominal coverage 80%; observed {res['band_coverage_test_pct']}% of test hours.

## SHAP summary over the 192 days (mean absolute daily contribution, kW)
{md_table([{'group': k, 'mean_abs_kW': v} for k, v in sorted(res['shap_group_mean_abs_kw'].items(), key=lambda kv: -kv[1])], fmt='{:.4f}')}
{md_table([{'feature': k, 'mean_abs_kW': v} for k, v in list(res['shap_feature_mean_abs_kw'].items())[:10]], fmt='{:.4f}')}
These are model sensitivities, not real-world causes.

## Hand check (independent recomputation from the raw files)
{md_table(hc)}
""")
        print(f"\nWritten: {out}/ ({len(records)} records, index, actuals, manifest), {a.report_dir}/")
        return 0
    except Stop as s:
        fail = {"meta": meta_run, "status": "FAILED", "exit_code": s.code, "checks": s.checks}
        (a.report_dir / "evidence_failure.json").write_text(json.dumps(fail, indent=2, default=str))
        print(f"STEP 7 STOPPED ({'integrity' if s.code == 1 else 'validity'} checks failed). Nothing written to {a.out_dir}/.", file=sys.stderr)
        for c in s.checks:
            if not c["passed"]:
                print(f"  [FAIL] {c['id']} {c['check']}: {c.get('detail', '')}", file=sys.stderr)
        return s.code


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", type=Path, default=Path("config/evidence.json"))
    ap.add_argument("--project-config", type=Path, default=Path("config/project.json"))
    ap.add_argument("--features", type=Path, default=Path("data/features"))
    ap.add_argument("--observed", type=Path, default=Path("data/processed/hourly_load.csv"))
    ap.add_argument("--tree-dir", type=Path, default=Path("artifacts/trees"))
    ap.add_argument("--trees-results", type=Path, default=Path("reports/trees/trees_results.json"))
    ap.add_argument("--test-lock", type=Path, default=Path("artifacts/test_lock.json"))
    ap.add_argument("--pred-dir", type=Path, default=Path("predictions"))
    ap.add_argument("--out-dir", type=Path, default=Path("evidence"))
    ap.add_argument("--report-dir", type=Path, default=Path("reports/evidence"))
    return run(ap.parse_args())


if __name__ == "__main__":
    sys.exit(main())
