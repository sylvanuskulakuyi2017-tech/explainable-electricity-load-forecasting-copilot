"""Tests for Step 6 (scripts/evaluate_test.py and the new metrics) on a SYNTHETIC end-to-end
pipeline: dataset -> baselines -> tiny LSTM -> tree freeze -> one-time test evaluation."""
import copy
import hashlib
import json
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from loadcast import dataset as ds  # noqa: E402
from loadcast import metrics as mt  # noqa: E402
from loadcast import trees as tr  # noqa: E402

CFG = {n: json.loads((ROOT / "config" / f"{n}.json").read_text())
       for n in ("dataset", "baselines", "lstm", "trees", "evaluation", "project")}


# ------------------------------------------------------------- metric units
def _pred(models, days=60, seed=0, start="2010-05-01"):
    rng = np.random.default_rng(seed)
    issue = pd.date_range(start, periods=days, freq="D")
    y = rng.uniform(0.3, 3, (days, 24))
    out = []
    for m, noise in models.items():
        p = y + rng.normal(0, noise, y.shape)
        out.append(pd.DataFrame({"model": m, "issue_time": np.repeat(issue, 24), "horizon": np.tile(np.arange(1, 25), days),
                                 "y_true": y.ravel(), "y_pred": p.ravel()}))
    return pd.concat(out, ignore_index=True), issue


def test_wape():
    assert abs(mt.metrics([1.0, 2.0, 4.0], [2.0, 2.0, 2.0])["WAPE_pct"] - 300 / 7) < 1e-12


def test_block_bootstrap_detects_and_ignores():
    p, cal = _pred({"good": 0.05, "bad": 0.5})
    b = mt.block_bootstrap_diff(p, "good", "bad", cal, 7, 2000, 1)
    assert b["ci95_high_kW"] < 0 and b["p_value"] < 0.01
    p2 = pd.concat([p[p["model"] == "good"], p[p["model"] == "good"].assign(model="same")])
    b2 = mt.block_bootstrap_diff(p2, "good", "same", cal, 7, 2000, 1)
    assert b2["mean_MAE_diff_kW"] == 0 and b2["p_value"] == 1.0


def test_block_bootstrap_keeps_calendar_gaps():
    p, cal = _pred({"a": 0.1, "b": 0.2})
    p = p[~p["issue_time"].isin(cal[10:20])]                      # 10 days without forecasts
    b = mt.block_bootstrap_diff(p, "a", "b", cal, 7, 500, 1)
    assert b["days"] == 50 and b["calendar_days"] == 60


def test_holm():
    r = mt.holm([0.03, 0.04])
    assert [x["p_holm"] for x in r] == [0.06, 0.06] and not any(x["significant"] for x in r)
    r = mt.holm([0.001, 0.2])
    assert r[0]["significant"] and abs(r[0]["p_holm"] - 0.002) < 1e-12 and not r[1]["significant"]


# --------------------------------------------------------- end-to-end
def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def run(script, *args, cwd=None):
    return subprocess.run([sys.executable, str(ROOT / "scripts" / script), *map(str, args)],
                          capture_output=True, text=True, cwd=cwd)


def hourly(days=110):
    idx = pd.date_range("2007-01-01", periods=days * 24, freq="h")
    rng = np.random.default_rng(5)
    load = 0.8 + 0.6 * np.sin(2 * np.pi * (idx.hour - 7) / 24) ** 2 + 0.2 * (idx.dayofweek >= 5) + rng.gamma(2, 0.05, len(idx))
    s = pd.Series(load.round(6), index=idx)
    s[pd.Timestamp("2007-01-20 05:00")] = np.nan
    s[pd.Timestamp("2007-04-05 10:00"): pd.Timestamp("2007-04-05 16:00")] = np.nan   # gap inside the test split
    df = pd.DataFrame({"load_kw": s, "missing": s.isna().astype(int)})
    df.index.name = "timestamp"
    return df


@pytest.fixture(scope="module")
def project(tmp_path_factory):
    b = tmp_path_factory.mktemp("eval")
    h = hourly()
    (b / "processed").mkdir()
    csv = b / "processed" / "hourly_load.csv"
    o = h.reset_index()
    o["timestamp"] = o["timestamp"].dt.strftime("%Y-%m-%d %H:%M")
    o.to_csv(csv, index=False, float_format="%.6f", lineterminator="\n")
    Path(str(csv) + ".sha256").write_text(f"{sha(csv)}  hourly_load.csv\n")
    (b / "prep.json").write_text(json.dumps({"output": {"sha256": sha(csv), "rows": len(h)}}))
    dcfg = copy.deepcopy(CFG["dataset"])
    dcfg["leakage_checks"]["perturbation_samples_per_split"] = 2
    (b / "config").mkdir()
    (b / "config" / "dataset.json").write_text(json.dumps(dcfg))
    assert run("build_dataset.py", "--hourly", csv, "--prep-results", b / "prep.json", "--config", b / "config/dataset.json",
               "--out-dir", b / "features", "--report-dir", b / "dsrep").returncode == 0
    bcfg = copy.deepcopy(CFG["baselines"])
    bcfg["sarima"].update(fit_window_days=14, p=[1], q=[0], P=[0], Q=[1], maxiter=100)
    bcfg["checks"].update(perturbation_origins_per_model=2, sarima_crosscheck_origins=1, hand_check_origins=3)
    (b / "config" / "baselines.json").write_text(json.dumps(bcfg))
    r = run("run_baselines.py", "--config", b / "config/baselines.json", "--dataset-config", b / "config/dataset.json",
            "--features", b / "features", "--pred-dir", b / "predictions", "--artifact-dir", b / "artifacts/baselines",
            "--report-dir", b / "reports/baselines", "--observed", csv)
    assert r.returncode == 0, r.stderr

    ft, samples, scaler = ds.load_built(b / "features")
    lcfg = copy.deepcopy(CFG["lstm"])
    nv = int((samples["split"] == "val").sum())
    npr = int(samples.loc[samples["split"] == "val", "daily_issue"].sum())
    lcfg["expected"].update(train_samples=int((samples["split"] == "train").sum()), val_samples=nv, primary_val_issues=npr,
                            scaler_mean=scaler["mean"], scaler_std=scaler["std"],
                            primary_predictions_per_model=npr * 24, secondary_predictions_per_model=nv * 24)
    lcfg["configs"] = {"B": {"size": "tiny", "lstm_layers": 1, "hidden": 8, "dense": 8, "lstm_dropout": 0.0, "head_dropout": 0.1}}
    lcfg["training"]["max_epochs"] = 2
    lcfg["evaluation"]["bootstrap"]["resamples"] = 300
    (b / "config" / "lstm.json").write_text(json.dumps(lcfg))
    r = run("train_lstm.py", "--config", b / "config/lstm.json", "--dataset-config", b / "config/dataset.json",
            "--baselines-config", b / "config/baselines.json", "--baselines-results", b / "reports/baselines/baselines_results.json",
            "--features", b / "features", "--pred-dir", b / "predictions", "--artifact-dir", b / "artifacts/lstm",
            "--report-dir", b / "reports/lstm", "--observed", csv, "--allow-cpu", cwd=b)
    assert r.returncode == 0, r.stdout[-2000:] + r.stderr[-2000:]

    (b / "docs").mkdir()
    (b / "docs" / "selection_amendment.md").write_text("# amendment\n\nApproved by: `Test Student`  Date: `2026-12-23`\n")
    tcfg = copy.deepcopy(CFG["trees"])
    tcfg["histgb"]["max_iter"] = 20
    tcfg["catboost"].update(iterations=30, thread_count=2)
    d_tr, d_va = tr.issue_days(samples, "train"), tr.issue_days(samples, "val")
    tcfg["expected"].update(train_midnight_issues=len(d_tr), val_midnight_issues=len(d_va),
                            lstm_frozen_sha256_prefix=sha(b / "artifacts/lstm/frozen.json")[:16])
    X, y = tr.build(ft, d_tr)
    V, yv = tr.build(ft, d_va)
    times = pd.DatetimeIndex(np.repeat(d_va.to_numpy(), 24)) + pd.to_timedelta(np.tile(np.arange(24), len(d_va)), unit="h")
    hp = tr.predict(tr.fit_histgb(X, y, tcfg["histgb"]), V)
    cats = {s: tr.predict(tr.fit_catboost(X, y, tcfg["catboost"], s), V) for s in tcfg["catboost_seeds"]}
    (b / "ev" / "vr").mkdir(parents=True)
    pd.DataFrame({"target_time": times, "y_true": yv, "y_pred": hp}).to_csv(b / "ev/hist.csv", index=False)
    pd.DataFrame({"target_time": times, "y_true": yv, "y_pred": cats[17]}).to_csv(b / "ev/cat.csv", index=False)
    pd.DataFrame({"target_time": times, "y_true": yv, "cat_29": cats[29], "cat_43": cats[43],
                  "cat_ensemble": np.mean(list(cats.values()), axis=0)}).to_csv(b / "ev/vr/validation.csv", index=False)
    tcfg["step5b_evidence"] = {"histgb": "ev/hist.csv", "catboost_s17": "ev/cat.csv", "verification_run": "ev/vr/validation.csv"}
    (b / "config" / "trees.json").write_text(json.dumps(tcfg))
    r = run("freeze_trees.py", "--config", b / "config/trees.json", "--dataset-config", b / "config/dataset.json",
            "--baselines-config", b / "config/baselines.json", "--baselines-results", b / "reports/baselines/baselines_results.json",
            "--features", b / "features", "--observed", csv, "--lstm-dir", b / "artifacts/lstm",
            "--amendment", b / "docs/selection_amendment.md", "--root", b, "--artifact-dir", b / "artifacts/trees",
            "--pred-dir", b / "predictions", "--report-dir", b / "reports/trees", "--no-git")
    assert r.returncode == 0, r.stdout + r.stderr

    te = samples[samples["split"] == "test"]
    ecfg = copy.deepcopy(CFG["evaluation"])
    ecfg["test_set"].update(expected_primary_issues=int(te["daily_issue"].sum()), expected_secondary_issues=len(te))
    ecfg["frozen_sha256_prefix"] = {"trees": sha(b / "artifacts/trees/frozen.json")[:16], "lstm": sha(b / "artifacts/lstm/frozen.json")[:16]}
    ecfg["bootstrap"]["resamples"] = 1000
    (b / "config" / "evaluation.json").write_text(json.dumps(ecfg))
    pcfg = copy.deepcopy(CFG["project"])
    pcfg["frozen_models"]["catboost"]["sha256_prefix"] = ecfg["frozen_sha256_prefix"]["trees"]
    pcfg["frozen_models"]["lstm_b"]["sha256_prefix"] = ecfg["frozen_sha256_prefix"]["lstm"]
    (b / "config" / "project.json").write_text(json.dumps(pcfg))
    return b


def evaluate(b, *extra):
    return run("evaluate_test.py", "--config", b / "config/evaluation.json", "--project-config", b / "config/project.json",
               "--dataset-config", b / "config/dataset.json", "--baselines-config", b / "config/baselines.json",
               "--trees-config", b / "config/trees.json", "--baselines-results", b / "reports/baselines/baselines_results.json",
               "--baseline-artifacts", b / "artifacts/baselines", "--features", b / "features",
               "--observed", b / "processed/hourly_load.csv", "--lstm-dir", b / "artifacts/lstm", "--tree-dir", b / "artifacts/trees",
               "--amendment", b / "docs/selection_amendment.md", "--artifact-root", b / "artifacts", "--pred-dir", b / "predictions",
               "--report-dir", b / "reports/test", "--root", b, "--no-git", *extra, cwd=b)


@pytest.fixture(scope="module")
def evaluated(project):
    r = evaluate(project)
    assert r.returncode == 0, r.stdout[-3000:] + r.stderr[-3000:]
    return project, json.loads((project / "reports/test/test_results.json").read_text())


def test_first_run_all_checks_and_models(evaluated):
    b, res = evaluated
    assert all(c["passed"] for c in res["integrity_checks"] + res["replay_checks"])
    models = {m["model"] for m in res["metrics"]["primary"]}
    ev = res["config"]["models"]
    assert models == {ev["final"], *ev["catboost_members"], *ev["comparators"]}
    assert all("WAPE_pct" in m and "MAPE_pct" in m for m in res["metrics"]["primary"])
    assert not any(m["model"].startswith(("catboost", "histgb")) for m in res["metrics"]["secondary"])


def test_comparisons_follow_protocol(evaluated):
    _, res = evaluated
    pc = res["comparisons"]["primary"]
    assert [(c["model_a"], c["model_b"]) for c in pc] == [tuple(x) for x in res["config"]["primary_comparisons"]]
    assert all("p_holm" in c and c["block_days"] == 7 for c in pc)
    assert all("p_holm" not in c for c in res["comparisons"]["secondary"])


def test_lock_and_access_log(evaluated):
    b, res = evaluated
    lock = json.loads((b / "artifacts/test_lock.json").read_text())
    assert lock["outputs"] == res["outputs"]
    assert len((b / "artifacts/test_access_log.jsonl").read_text().splitlines()) == 1


def test_recompute_reproduces_test_metrics(evaluated):
    b, _ = evaluated
    r = run("recompute_metrics.py", b / "reports/test/test_results.json", cwd=b)
    assert r.returncode == 0 and "ALL METRICS REPRODUCED" in r.stdout, r.stdout


def test_second_scoring_refused_replay_identical(evaluated):
    b, _ = evaluated
    r = evaluate(b)
    assert r.returncode == 3 and "already scored" in r.stderr
    r = evaluate(b, "--replay")
    assert r.returncode == 0, r.stdout + r.stderr
    assert "DIFFERENT" not in (b / "reports/test/replay_check.txt").read_text()


def test_tampered_model_stops_before_test_is_read(project, tmp_path):
    c = tmp_path / "t"
    shutil.copytree(project, c, ignore=shutil.ignore_patterns("test_lock.json", "test_access_log.jsonl", "test"))
    f = c / "artifacts/trees/catboost_s29.cbm"
    f.write_bytes(f.read_bytes() + b"\0")
    r = evaluate(c)
    assert r.returncode == 1 and "tree model files" in r.stderr
    assert not (c / "artifacts/test_access_log.jsonl").exists()
