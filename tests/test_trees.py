"""Tests for the tree pipeline (src/loadcast/trees.py) and scripts/freeze_trees.py on
SYNTHETIC data with small models."""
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
sys.path.insert(0, str(ROOT / "scripts"))
from loadcast import dataset as ds  # noqa: E402
from loadcast import trees as tr  # noqa: E402

CFG_DS = ds.load_config(ROOT / "config" / "dataset.json")
CFG_BL = json.loads((ROOT / "config" / "baselines.json").read_text())
CFG_TR = json.loads((ROOT / "config" / "trees.json").read_text())


# ------------------------------------------------------------------ features
def test_feature_list_matches_config():
    assert tr.FEATURES == CFG_TR["features"] and len(tr.FEATURES) == 23
    assert tr.CATS == CFG_TR["catboost_categorical"]


def test_day_features_values():
    hist = np.arange(168, dtype=float)
    day = pd.Timestamp("2009-10-03")                    # a Saturday in October
    f = pd.DataFrame(tr.day_features(hist, day), columns=tr.FEATURES)
    assert f.shape == (24, 23)
    assert list(f["hour"]) == list(range(24))
    assert (f["lag_1d"] == hist[144:168]).all() and (f["lag_7d"] == hist[0:24]).all()
    assert (f["weekday"] == 5).all() and (f["weekend"] == 1).all() and (f["month"] == 10).all()
    assert (f["last"] == 167).all() and np.allclose(f["mean_24h"], hist[-24:].mean())
    assert np.allclose(f["evening_mean"], hist.reshape(7, 24)[:, 18:23].mean())


def hourly(days=90):
    idx = pd.date_range("2007-01-01", periods=days * 24, freq="h")
    rng = np.random.default_rng(5)
    load = 0.8 + 0.6 * np.sin(2 * np.pi * (idx.hour - 7) / 24) ** 2 + 0.2 * (idx.dayofweek >= 5) + rng.gamma(2, 0.05, len(idx))
    s = pd.Series(load.round(6), index=idx)
    s[pd.Timestamp("2007-01-20 05:00")] = np.nan                                         # 1 h gap (filled)
    s[pd.Timestamp("2007-02-03 10:00"): pd.Timestamp("2007-02-03 11:00")] = np.nan       # 2 h gap (filled)
    s[pd.Timestamp("2007-02-20 00:00"): pd.Timestamp("2007-02-20 05:00")] = np.nan       # 6 h gap (window skipped)
    df = pd.DataFrame({"load_kw": s, "missing": s.isna().astype(int)})
    df.index.name = "timestamp"
    return df


@pytest.fixture(scope="module")
def built():
    h = hourly()
    splits = ds.compute_splits(h.index, CFG_DS)
    ft = ds.build_feature_table(h, CFG_DS, splits)
    samples, _ = ds.build_samples(ft, CFG_DS)
    return h, splits, ft, samples


def test_issue_days_are_step3_midnight_samples(built):
    _, _, ft, samples = built
    for split in ("train", "val"):
        d = tr.issue_days(samples, split)
        exp = samples[(samples["split"] == split) & (samples["daily_issue"] == 1)]["issue_time"]
        assert (d.hour == 0).all() and len(d) == len(exp)


def test_features_equal_independent_reconstruction(built, tmp_path):
    import freeze_trees as fz
    h, splits, ft, samples = built
    csv = tmp_path / "h.csv"
    o = h.reset_index()
    o["timestamp"] = o["timestamp"].dt.strftime("%Y-%m-%d %H:%M")
    o.to_csv(csv, index=False, float_format="%.6f")
    d = tr.issue_days(samples, "train")
    X, _ = tr.build(ds.build_feature_table(pd.read_csv(csv, parse_dates=["timestamp"]).set_index("timestamp"),
                                           CFG_DS, splits), d)
    ind = fz.independent_features(csv, d, splits["val"]["end"], len(h))
    assert np.max(np.abs(X - ind)) <= 1e-10


def test_features_use_only_the_past(built):
    h, splits, ft, samples = built
    d = tr.issue_days(samples, "val")
    day = d[len(d) // 2]
    X0, _ = tr.build(ft, pd.DatetimeIndex([day]))
    h2 = h.copy()
    h2.loc[h2.index >= day, "load_kw"] = 9.0
    h2.loc[h2.index >= day + pd.Timedelta(hours=3), "load_kw"] = np.nan
    X1, y1 = tr.build(ds.build_feature_table(h2, CFG_DS, splits), pd.DatetimeIndex([day]))
    assert np.array_equal(X0, X1) and (y1[:3] == 9.0).all()


def test_build_refuses_non_midnight(built):
    _, _, ft, samples = built
    with pytest.raises(ValueError):
        tr.build(ft, pd.DatetimeIndex([tr.issue_days(samples, "val")[0] + pd.Timedelta(hours=6)]))


def test_catboost_is_deterministic(built):
    _, _, ft, samples = built
    X, y = tr.build(ft, tr.issue_days(samples, "train"))
    p = {**CFG_TR["catboost"], "iterations": 30, "thread_count": 2}
    a = tr.predict(tr.fit_catboost(X, y, p, 17), X)
    b = tr.predict(tr.fit_catboost(X, y, p, 17), X)
    c = tr.predict(tr.fit_catboost(X, y, {**p, "thread_count": 1}, 17), X)
    assert np.array_equal(a, b) and np.array_equal(a, c)


# ---------------------------------------------------------------- freeze CLI
def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def run(script, *args):
    return subprocess.run([sys.executable, str(ROOT / "scripts" / script), *map(str, args)], capture_output=True, text=True)


@pytest.fixture(scope="module")
def project(tmp_path_factory):
    b = tmp_path_factory.mktemp("trees")
    h = hourly()
    (b / "processed").mkdir()
    csv = b / "processed" / "hourly_load.csv"
    o = h.reset_index()
    o["timestamp"] = o["timestamp"].dt.strftime("%Y-%m-%d %H:%M")
    o.to_csv(csv, index=False, float_format="%.6f", lineterminator="\n")
    Path(str(csv) + ".sha256").write_text(f"{sha(csv)}  hourly_load.csv\n")
    (b / "prep.json").write_text(json.dumps({"output": {"sha256": sha(csv), "rows": len(h)}}))
    dcfg = copy.deepcopy(CFG_DS)
    dcfg["leakage_checks"]["perturbation_samples_per_split"] = 2
    (b / "ds.json").write_text(json.dumps(dcfg))
    assert run("build_dataset.py", "--hourly", csv, "--prep-results", b / "prep.json", "--config", b / "ds.json",
               "--out-dir", b / "features", "--report-dir", b / "dsrep").returncode == 0
    bcfg = copy.deepcopy(CFG_BL)
    bcfg["sarima"].update(fit_window_days=14, p=[1], q=[0], P=[0], Q=[1], maxiter=100)
    bcfg["checks"].update(perturbation_origins_per_model=2, sarima_crosscheck_origins=1, hand_check_origins=3)
    (b / "bl.json").write_text(json.dumps(bcfg))
    r = run("run_baselines.py", "--config", b / "bl.json", "--dataset-config", b / "ds.json", "--features", b / "features",
            "--pred-dir", b / "predictions", "--artifact-dir", b / "art_bl", "--report-dir", b / "rep_bl", "--observed", csv)
    assert r.returncode == 0, r.stderr
    (b / "lstm").mkdir()
    (b / "lstm" / "frozen.json").write_text('{"selected_config": "B"}\n')
    (b / "docs").mkdir()
    (b / "docs" / "selection_amendment.md").write_text("# amendment\n\nApproved by: `Test Student`  Date: `2026-12-23`\n")

    # small settings + Step 5B-style evidence produced with exactly these settings
    tcfg = copy.deepcopy(CFG_TR)
    tcfg["histgb"]["max_iter"] = 20
    tcfg["catboost"].update(iterations=30, thread_count=2)
    ft, samples, _ = ds.load_built(b / "features")
    d_tr, d_va = tr.issue_days(samples, "train"), tr.issue_days(samples, "val")
    tcfg["expected"].update(train_midnight_issues=len(d_tr), val_midnight_issues=len(d_va),
                            lstm_frozen_sha256_prefix=sha(b / "lstm" / "frozen.json")[:16])
    X, y = tr.build(ft, d_tr)
    V, yv = tr.build(ft, d_va)
    times = pd.DatetimeIndex(np.repeat(d_va.to_numpy(), 24)) + pd.to_timedelta(np.tile(np.arange(24), len(d_va)), unit="h")
    hp = tr.predict(tr.fit_histgb(X, y, tcfg["histgb"]), V)
    cats = {s: tr.predict(tr.fit_catboost(X, y, tcfg["catboost"], s), V) for s in tcfg["catboost_seeds"]}
    ev = b / "ev"
    (ev / "vr").mkdir(parents=True)
    pd.DataFrame({"target_time": times, "y_true": yv, "y_pred": hp}).to_csv(ev / "hist.csv", index=False)
    pd.DataFrame({"target_time": times, "y_true": yv, "y_pred": cats[17], "hist_pred": hp}).to_csv(ev / "cat.csv", index=False)
    pd.DataFrame({"target_time": times, "y_true": yv, "hist": hp, "cat_17": cats[17], "cat_29": cats[29], "cat_43": cats[43],
                  "cat_ensemble": np.mean(list(cats.values()), axis=0)}).to_csv(ev / "vr" / "validation.csv", index=False)
    tcfg["step5b_evidence"] = {"histgb": "ev/hist.csv", "catboost_s17": "ev/cat.csv", "verification_run": "ev/vr/validation.csv"}
    (b / "trees.json").write_text(json.dumps(tcfg))
    return b


def freeze(b, *extra):
    return run("freeze_trees.py", "--config", b / "trees.json", "--dataset-config", b / "ds.json",
               "--baselines-config", b / "bl.json", "--baselines-results", b / "rep_bl" / "baselines_results.json",
               "--features", b / "features", "--observed", b / "processed" / "hourly_load.csv", "--lstm-dir", b / "lstm",
               "--amendment", b / "docs" / "selection_amendment.md", "--root", b, "--artifact-dir", b / "art_trees",
               "--pred-dir", b / "predictions", "--report-dir", b / "rep_trees", "--no-git", *extra)


@pytest.fixture(scope="module")
def frozen(project):
    r = freeze(project)
    assert r.returncode == 0, r.stdout + r.stderr
    return project, json.loads((project / "rep_trees" / "trees_results.json").read_text())


def test_freeze_passes_and_hashes_match(frozen):
    b, res = frozen
    assert all(c["passed"] for c in res["input_checks"] + res["validity_checks"])
    fz = json.loads((b / "art_trees" / "frozen.json").read_text())
    assert fz["final_model"] == "catboost_ensemble" and len(fz["members"]) == 3
    for name, h in fz["files"].items():
        assert sha(b / "art_trees" / name) == h
    assert fz["inputs"]["docs/selection_amendment.md"] == sha(b / "docs" / "selection_amendment.md")
    assert max(res["replay_max_abs_diff_kW"].values()) <= 1e-12   # exact up to CSV float round-trip


def test_freeze_reads_no_test_rows(frozen):
    _, res = frozen
    t15 = next(c for c in res["input_checks"] if c["id"] == "T15")
    man = json.loads((frozen[0] / "features" / "split_manifest.json").read_text())
    assert t15["passed"] and man["splits"]["val"]["end"] in t15["detail"]


def test_recompute_reproduces_tree_metrics(frozen):
    b, _ = frozen
    r = subprocess.run([sys.executable, str(ROOT / "scripts" / "recompute_metrics.py"), str(b / "rep_trees" / "trees_results.json")],
                       capture_output=True, text=True, cwd=b)
    assert r.returncode == 0 and "ALL METRICS REPRODUCED" in r.stdout, r.stdout


def copy_project(b, tmp_path):
    c = tmp_path / "c"
    shutil.copytree(b, c, ignore=shutil.ignore_patterns("art_trees", "rep_trees", "trees_val_daily*"))
    cfg = json.loads((c / "trees.json").read_text())
    (c / "trees.json").write_text(json.dumps(cfg))
    return c


def test_replay_drift_stops_freeze(project, tmp_path):
    c = copy_project(project, tmp_path)
    f = c / "ev" / "vr" / "validation.csv"
    d = pd.read_csv(f)
    d.loc[0, "cat_29"] += 0.01
    d.to_csv(f, index=False)
    r = freeze(c)
    assert r.returncode == 2 and "R1" in r.stderr and not (c / "art_trees" / "frozen.json").exists()


def test_unapproved_amendment_stops_freeze(project, tmp_path):
    c = copy_project(project, tmp_path)
    (c / "docs" / "selection_amendment.md").write_text("Approved by: `__________________` (student)\n")
    r = freeze(c)
    assert r.returncode == 1 and "approved" in r.stderr


def test_changed_lstm_freeze_stops_freeze(project, tmp_path):
    c = copy_project(project, tmp_path)
    (c / "lstm" / "frozen.json").write_text('{"selected_config": "C"}\n')
    r = freeze(c)
    assert r.returncode == 1 and "LSTM freeze" in r.stderr
