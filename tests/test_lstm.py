"""Tests for Step 5 (src/loadcast/model.py, metrics additions, scripts/train_lstm.py)
on SYNTHETIC data, CPU only, with tiny models and few epochs."""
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
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
from loadcast import dataset as ds  # noqa: E402
from loadcast import metrics as mt  # noqa: E402
from loadcast import model as lm  # noqa: E402

CFG_DS = ds.load_config(ROOT / "config" / "dataset.json")
CFG_BL = json.loads((ROOT / "config" / "baselines.json").read_text())
CFG_LSTM = json.loads((ROOT / "config" / "lstm.json").read_text())


# ------------------------------------------------------------------ model
def test_param_counts_match_plan():
    counts = {c: lm.n_params(lm.LSTMForecaster(**{k: v for k, v in h.items() if k != "size"}))
              for c, h in CFG_LSTM["configs"].items()}
    assert counts == {"A": 12536, "B": 68568, "C": 243608}


def test_forward_shape_and_lag_path():
    m = lm.LSTMForecaster()
    out = m(torch.randn(5, 168, 7), torch.randn(5, 24, 7), torch.randn(5, 2))
    assert out.shape == (5, 24)


def test_checkpoint_roundtrip(tmp_path):
    torch.manual_seed(0)
    m = lm.LSTMForecaster(lstm_layers=2, hidden=8, dense=8, lstm_dropout=0.1)
    x = (torch.randn(4, 168, 7), torch.randn(4, 24, 7), torch.randn(4, 2))
    lm.save_checkpoint(tmp_path / "m.pt", m, {"seed": 1})
    m2, meta = lm.load_checkpoint(tmp_path / "m.pt")
    assert meta["seed"] == 1
    assert np.array_equal(lm.predict_z(m, *x), lm.predict_z(m2, *x))


def test_ensemble_is_equal_weight_mean():
    torch.manual_seed(0)
    ms = [lm.LSTMForecaster(hidden=4, dense=4) for _ in range(3)]
    x = (torch.randn(3, 168, 7), torch.randn(3, 24, 7), torch.randn(3, 2), torch.zeros(3, 24))
    sc = {"mean": 1.0, "std": 2.0}
    exp = np.mean([lm.predict_z(m, *x[:3]) * 2.0 + 1.0 for m in ms], axis=0)
    assert np.allclose(lm.ensemble_predict_kw(ms, x, sc), exp)


# ---------------------------------------------------------------- metrics
def _pred(models: dict, days=50, seed=0):
    rng = np.random.default_rng(seed)
    issue = pd.date_range("2009-10-01", periods=days, freq="D")
    rows = []
    y = rng.uniform(0.3, 3, (days, 24))
    for m, noise in models.items():
        p = y + rng.normal(0, noise, y.shape)
        for i, t in enumerate(issue):
            for h in range(24):
                rows.append((m, t, t + pd.Timedelta(hours=h), h + 1, y[i, h], p[i, h]))
    return pd.DataFrame(rows, columns=["model", "issue_time", "target_time", "horizon", "y_true", "y_pred"])


def test_bootstrap_detects_clear_difference():
    b = mt.paired_day_bootstrap(_pred({"good": 0.05, "bad": 0.5}), "good", "bad", 2000, 1)
    assert b["significant"] and b["ci95_high_kW"] < 0 and b["share_days_a_better"] > 0.95


def test_bootstrap_no_difference_for_identical_models():
    p = _pred({"a": 0.2})
    p = pd.concat([p, p.assign(model="b")])
    b = mt.paired_day_bootstrap(p, "a", "b", 2000, 1)
    assert b["mean_MAE_diff_kW"] == 0 and not b["significant"]


def test_hour_of_day_table():
    t = mt.by_hour_of_day(_pred({"a": 0.1}, days=5))
    assert list(sorted(t.index)) == list(range(24))


# ------------------------------------------------------------- determinism
def test_training_is_reproducible_on_cpu():
    import train_lstm as tl
    rng = np.random.default_rng(0)
    T = tuple(torch.as_tensor(rng.normal(size=s), dtype=torch.float32)
              for s in [(200, 168, 7), (200, 24, 7), (200, 2), (200, 24)])
    hold = tuple(t[:50] for t in T)
    tc = copy.deepcopy(CFG_LSTM["training"])
    tc["max_epochs"] = 2
    hp = {"lstm_layers": 1, "hidden": 8, "dense": 8, "lstm_dropout": 0.0, "head_dropout": 0.1}
    res = []
    for _ in range(2):
        m, info = tl.train_run("t", hp, 17, T, hold, tc, {"std": 1.0, "mean": 0.0}, torch.device("cpu"),
                               Path("/tmp/lstm_test_logs"))
        res.append((info["holdout_MAE_kW"], lm.predict_z(m, *hold[:3])))
    assert res[0][0] == res[1][0] and np.array_equal(res[0][1], res[1][1])


# ---------------------------------------------------------- end-to-end CLI
def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def hourly(days=60):
    idx = pd.date_range("2007-01-01", periods=days * 24, freq="h")
    rng = np.random.default_rng(5)
    load = 0.8 + 0.6 * np.sin(2 * np.pi * (idx.hour - 7) / 24) ** 2 + 0.2 * (idx.dayofweek >= 5) + rng.gamma(2, 0.05, len(idx))
    s = pd.Series(load.round(6), index=idx)
    s[pd.Timestamp("2007-01-20 05:00")] = np.nan
    df = pd.DataFrame({"load_kw": s, "missing": s.isna().astype(int)})
    df.index.name = "timestamp"
    return df


def run(script, *args, cwd=None):
    return subprocess.run([sys.executable, str(ROOT / "scripts" / script), *map(str, args)],
                          capture_output=True, text=True, cwd=cwd)


@pytest.fixture(scope="module")
def pipeline(tmp_path_factory):
    b = tmp_path_factory.mktemp("lstm")
    h = hourly()
    (b / "processed").mkdir()
    csv = b / "processed" / "hourly_load.csv"
    out = h.reset_index()
    out["timestamp"] = out["timestamp"].dt.strftime("%Y-%m-%d %H:%M")
    out.to_csv(csv, index=False, float_format="%.6f", lineterminator="\n")
    Path(str(csv) + ".sha256").write_text(f"{sha(csv)}  hourly_load.csv\n")
    (b / "prep.json").write_text(json.dumps({"output": {"sha256": sha(csv), "rows": len(h)}}))
    dcfg = copy.deepcopy(CFG_DS)
    dcfg["leakage_checks"]["perturbation_samples_per_split"] = 2
    (b / "ds.json").write_text(json.dumps(dcfg))
    r = run("build_dataset.py", "--hourly", csv, "--prep-results", b / "prep.json", "--config", b / "ds.json",
            "--out-dir", b / "features", "--report-dir", b / "dsrep")
    assert r.returncode == 0, r.stderr
    bcfg = copy.deepcopy(CFG_BL)
    bcfg["sarima"].update(fit_window_days=14, p=[1], q=[0], P=[0], Q=[1], maxiter=100)
    bcfg["checks"].update(perturbation_origins_per_model=2, sarima_crosscheck_origins=1, hand_check_origins=3)
    (b / "bl.json").write_text(json.dumps(bcfg))
    r = run("run_baselines.py", "--config", b / "bl.json", "--dataset-config", b / "ds.json", "--features", b / "features",
            "--pred-dir", b / "predictions", "--artifact-dir", b / "artifacts" / "baselines",
            "--report-dir", b / "report_bl", "--observed", csv)
    assert r.returncode == 0, r.stdout + r.stderr

    ft, samples, scaler = ds.load_built(b / "features")
    lcfg = copy.deepcopy(CFG_LSTM)
    nval = int((samples["split"] == "val").sum())
    nprim = int(samples.loc[samples["split"] == "val", "daily_issue"].sum())
    lcfg["expected"].update(train_samples=int((samples["split"] == "train").sum()), val_samples=nval,
                            primary_val_issues=nprim, scaler_mean=round(scaler["mean"], 6), scaler_std=round(scaler["std"], 6),
                            primary_predictions_per_model=nprim * 24, secondary_predictions_per_model=nval * 24)
    lcfg["expected"]["scaler_mean"], lcfg["expected"]["scaler_std"] = scaler["mean"], scaler["std"]
    lcfg["configs"] = {"A": {"size": "tiny", "lstm_layers": 1, "hidden": 8, "dense": 8, "lstm_dropout": 0.0, "head_dropout": 0.1},
                       "B": {"size": "tiny2", "lstm_layers": 2, "hidden": 8, "dense": 8, "lstm_dropout": 0.1, "head_dropout": 0.1}}
    lcfg["training"]["max_epochs"] = 3
    lcfg["evaluation"]["bootstrap"]["resamples"] = 500
    (b / "lstm.json").write_text(json.dumps(lcfg))
    return b, lcfg


def train(b, extra=()):
    return run("train_lstm.py", "--config", b / "lstm.json", "--dataset-config", b / "ds.json",
               "--baselines-config", b / "bl.json", "--baselines-results", b / "report_bl" / "baselines_results.json",
               "--features", b / "features", "--pred-dir", b / "predictions", "--artifact-dir", b / "artifacts" / "lstm",
               "--report-dir", b / "report_lstm", "--observed", b / "processed" / "hourly_load.csv", "--allow-cpu", *extra)


@pytest.fixture(scope="module")
def trained(pipeline):
    b, lcfg = pipeline
    r = train(b)
    assert r.returncode == 0, r.stdout[-3000:] + r.stderr[-3000:]
    return b, lcfg, json.loads((b / "report_lstm" / "lstm_results.json").read_text())


def test_all_runs_selection_and_ensemble(trained):
    b, lcfg, res = trained
    assert len(res["runs"]) == len(lcfg["configs"]) * len(lcfg["seeds"])
    by = res["selection"]["by_config"]
    sel = res["selection"]["selected_config"]
    assert sel == min(by, key=lambda c: by[c]["mean_MAE_kW"])
    pred = pd.read_csv(b / "predictions" / "lstm_val_daily.csv")
    ens = pred[pred["model"] == f"lstm_{sel}_ensemble"].reset_index(drop=True)
    seeds = [pred[pred["model"] == f"lstm_{sel}_s{s}"].reset_index(drop=True)["y_pred"] for s in lcfg["seeds"]]
    assert np.allclose(ens["y_pred"], np.mean(seeds, axis=0), atol=2e-6)   # equal-weight mean (CSV rounding)
    assert all(c["passed"] for c in res["input_checks"] + res["validity_checks"])


def test_frozen_file_lists_three_checkpoints_with_hashes(trained):
    b, lcfg, res = trained
    fz = json.loads((b / "artifacts" / "lstm" / "frozen.json").read_text())
    assert fz["seeds"] == [17, 29, 43] and len(fz["checkpoints"]) == 3
    for name, h in fz["checkpoints"].items():
        assert sha(b / "artifacts" / "lstm" / name) == h
    assert sha(b / "artifacts" / "lstm" / "frozen.json") == res["frozen_sha256"]


def test_recompute_reproduces_lstm_metrics(trained):
    b, _, _ = trained
    r = run("recompute_metrics.py", b / "report_lstm" / "lstm_results.json", cwd=b)
    assert r.returncode == 0 and "ALL METRICS REPRODUCED" in r.stdout, r.stdout


def test_comparison_uses_same_forecasts_as_baselines(trained):
    _, _, res = trained
    models = {m["model"] for m in res["comparison_primary"]}
    assert set(CFG_BL["models"]) <= models
    assert {m["n"] for m in res["comparison_primary"]} == {res["sets"]["primary_issues"] * 24}
    assert len(res["bootstrap"]) == 3


def test_no_validation_in_training_logs(trained):
    b, _, _ = trained
    for f in (b / "artifacts" / "lstm" / "logs").glob("*.csv"):
        assert set(pd.read_csv(f).columns) == {"epoch", "train_MAE_kW", "holdout_MAE_kW", "lr", "seconds", "best"}


def test_stops_if_selection_rule_changed(pipeline, tmp_path):
    b, _ = pipeline
    c = tmp_path / "c"
    shutil.copytree(b, c, ignore=shutil.ignore_patterns("report_lstm", "lstm"))
    cfg = json.loads((c / "bl.json").read_text())
    cfg["selection_rule"] += " (edited after seeing results)"
    (c / "bl.json").write_text(json.dumps(cfg))
    r = train(c)
    assert r.returncode == 1 and "E5" in r.stderr
    assert not (c / "artifacts" / "lstm" / "frozen.json").exists()


def test_stops_on_unexpected_sample_count(pipeline, tmp_path):
    b, _ = pipeline
    c = tmp_path / "e"
    shutil.copytree(b, c, ignore=shutil.ignore_patterns("report_lstm", "lstm"))
    cfg = json.loads((c / "lstm.json").read_text())
    cfg["expected"]["train_samples"] += 1
    (c / "lstm.json").write_text(json.dumps(cfg))
    r = train(c)
    assert r.returncode == 1 and "E6" in r.stderr
