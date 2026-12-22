"""Tests for Step 4 (baselines, metrics, run_baselines.py, recompute_metrics.py)
on SYNTHETIC hourly data."""
import copy
import hashlib
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from loadcast import baselines as bl  # noqa: E402
from loadcast import dataset as ds  # noqa: E402
from loadcast import metrics as mt  # noqa: E402

CFG_DS = ds.load_config(ROOT / "config" / "dataset.json")
CFG_BL = json.loads((ROOT / "config" / "baselines.json").read_text())
T0 = pd.Timestamp("2007-01-01 00:00")


def hourly(days=60) -> pd.DataFrame:
    idx = pd.date_range(T0, periods=days * 24, freq="h")
    rng = np.random.default_rng(5)
    load = 0.8 + 0.6 * np.sin(2 * np.pi * (idx.hour - 7) / 24) ** 2 + 0.2 * (idx.dayofweek >= 5) \
        + rng.gamma(2, 0.05, len(idx))
    s = pd.Series(load.round(6), index=idx)
    s[pd.Timestamp("2007-01-20 05:00")] = np.nan
    s[pd.Timestamp("2007-02-03 10:00"): pd.Timestamp("2007-02-03 11:00")] = np.nan
    df = pd.DataFrame({"load_kw": s, "missing": s.isna().astype(int)})
    df.index.name = "timestamp"
    return df


@pytest.fixture(scope="module")
def built():
    h = hourly()
    splits = ds.compute_splits(h.index, CFG_DS)
    ft = ds.build_feature_table(h, CFG_DS, splits)
    scaler = ds.fit_scaler(ft, splits)
    samples, _ = ds.build_samples(ft, CFG_DS)
    return h, splits, ft, scaler, samples


# --------------------------------------------------------------- naive family
def test_naive_definitions(built):
    _, _, ft, _, samples = built
    r = int(samples.loc[samples["split"] == "val", "row"].iloc[5])
    x = ft["load_input_kw"].to_numpy()
    rows = np.array([r])
    assert np.array_equal(bl.persistence(ft, rows)[0], np.repeat(x[r - 1], 24))
    assert np.array_equal(bl.seasonal_naive(ft, rows, 24)[0], x[r - 24:r])
    assert np.array_equal(bl.seasonal_naive(ft, rows, 168)[0], x[r - 168:r - 144])
    exp = np.mean([x[r + np.arange(24) - 24 * d] for d in range(1, 8)], axis=0)
    assert np.allclose(bl.same_hour_mean(ft, rows, 7)[0], exp)


def test_naive_refuses_values_outside_window(built):
    _, _, ft, _, samples = built
    rows = samples["row"].to_numpy()[:3]
    with pytest.raises(ValueError):
        bl.seasonal_naive(ft, rows, 200)
    with pytest.raises(ValueError):
        bl.same_hour_mean(ft, rows, 8)


def test_profile_uses_training_only(built):
    h, splits, ft, _, samples = built
    p1 = bl.HourOfWeekProfile().fit(ft, splits["train"]["start"], splits["train"]["end"])
    ft2 = ft.copy()
    ft2.loc[ft2.index >= splits["val"]["start"], "load_kw"] = 50.0
    p2 = bl.HourOfWeekProfile().fit(ft2, splits["train"]["start"], splits["train"]["end"])
    assert p1.table.equals(p2.table) and p1.fit_end <= splits["train"]["end"]
    t = ft.index[int(samples["row"].iloc[0])]
    assert p1.predict(ft, samples["row"].to_numpy()[:1])[0, 0] == p1.table.loc[t.dayofweek, t.hour]


# ---------------------------------------------------------------------- ridge
def test_ridge_recovers_linear_relation():
    rng = np.random.default_rng(0)
    n = 600
    a = {"X_seq": rng.normal(size=(n, 168, 7)), "X_fut": rng.normal(size=(n, 24, 7)), "X_ctx": rng.normal(size=(n, 2))}
    B = rng.normal(size=(bl.flatten({**a, "y_z": np.zeros((n, 24))}).shape[1], 24)) * 0.05
    a["y_z"] = bl.flatten({**a, "y_z": np.zeros((n, 24))}) @ B + rng.normal(0, 0.01, (n, 24))
    times = np.arange(n).astype("datetime64[h]")
    r = bl.RidgeDirect().fit(a, times, times + np.timedelta64(23, "h"), {"mean": 0.0, "std": 1.0}, [0.01, 1.0, 1e6], 0.2)
    assert r.alpha != 1e6
    assert np.corrcoef(r.predict(a).ravel(), a["y_z"].ravel())[0, 1] > 0.99
    assert r.holdout["fit_samples"] + 23 <= n - r.holdout["holdout_samples"]  # no fit target in hold-out


# --------------------------------------------------------------------- SARIMA
@pytest.fixture(scope="module")
def sarima(built):
    h, *_ = built
    cfg = dict(p=[1], q=[0], P=[0], Q=[1], d=0, D=1, s=24, weekly_fourier_k=2, maxiter=200)
    y = h["load_kw"]
    return bl.Sarima(cfg).select_and_fit(y.iloc[:24 * 14]), y.iloc[:24 * 30]


def test_sarima_fast_forecast_equals_statsmodels(sarima):
    s, y = sarima
    pos = np.array([24 * 15, 24 * 18 + 5, 24 * 19 + 5, 24 * 19 + 6])  # incl. origins next to a missing hour
    fast = s.forecast(y, pos)
    for i, p in enumerate(pos):
        assert np.max(np.abs(fast[i] - s.statsmodels_forecast(y.iloc[:p]))) < 1e-8


def test_sarima_is_causal(sarima):
    s, y = sarima
    for p in (24 * 15, 24 * 22 + 3):
        base = s.forecast(y, np.array([p]))
        y2 = y.copy()
        y2.iloc[p:] = 7.0
        y2.iloc[p + 2] = np.nan
        assert np.array_equal(base, s.forecast(y2, np.array([p])))


# -------------------------------------------------------------------- metrics
def test_metric_values():
    m = mt.metrics([1.0, 2.0, 4.0], [2.0, 2.0, 2.0])
    assert m["MAE_kW"] == 1.0 and abs(m["RMSE_kW"] - np.sqrt(5 / 3)) < 1e-12
    assert abs(m["ME_kW"] - (-1 / 3)) < 1e-12 and abs(m["MAPE_pct"] - 50.0) < 1e-12
    z = mt.metrics([0.01, 1.0], [0.02, 1.5])
    assert z["MAPE_excluded_hours"] == 1 and abs(z["MAPE_pct"] - 50.0) < 1e-12


def test_metrics_reject_nan():
    with pytest.raises(ValueError):
        mt.metrics([1.0, np.nan], [1.0, 1.0])


# ------------------------------------------------------------------ CLI tests
def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


@pytest.fixture(scope="module")
def cli(tmp_path_factory):
    base = tmp_path_factory.mktemp("bl")
    h = hourly()
    (base / "processed").mkdir()
    csv = base / "processed" / "hourly_load.csv"
    out = h.reset_index()
    out["timestamp"] = out["timestamp"].dt.strftime("%Y-%m-%d %H:%M")
    out.to_csv(csv, index=False, float_format="%.6f", lineterminator="\n")
    Path(str(csv) + ".sha256").write_text(f"{sha(csv)}  hourly_load.csv\n")
    (base / "prep.json").write_text(json.dumps({"output": {"sha256": sha(csv), "rows": len(h)}}))
    dcfg = copy.deepcopy(CFG_DS)
    dcfg["leakage_checks"]["perturbation_samples_per_split"] = 3
    (base / "ds.json").write_text(json.dumps(dcfg))
    r = subprocess.run([sys.executable, str(ROOT / "scripts" / "build_dataset.py"), "--hourly", str(csv),
                        "--prep-results", str(base / "prep.json"), "--config", str(base / "ds.json"),
                        "--out-dir", str(base / "features"), "--report-dir", str(base / "dsrep")],
                       capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    bcfg = copy.deepcopy(CFG_BL)
    bcfg["sarima"].update(fit_window_days=14, p=[1], q=[0, 1], P=[0], Q=[1], maxiter=50)
    bcfg["checks"].update(perturbation_origins_per_model=3, sarima_crosscheck_origins=2, hand_check_origins=5)
    (base / "bl.json").write_text(json.dumps(bcfg))
    r = run_bl(base)
    assert r.returncode == 0, r.stdout + r.stderr
    return base


def run_bl(base):
    return subprocess.run([sys.executable, str(ROOT / "scripts" / "run_baselines.py"),
                           "--config", str(base / "bl.json"), "--dataset-config", str(base / "ds.json"),
                           "--features", str(base / "features"), "--pred-dir", str(base / "predictions"),
                           "--artifact-dir", str(base / "artifacts"), "--report-dir", str(base / "report"),
                           "--observed", str(base / "processed" / "hourly_load.csv")],
                          capture_output=True, text=True)


def recompute(base):
    return subprocess.run([sys.executable, str(ROOT / "scripts" / "recompute_metrics.py"),
                           str(base / "report" / "baselines_results.json")], capture_output=True, text=True, cwd=base)


def test_cli_outputs(cli):
    res = json.loads((cli / "report" / "baselines_results.json").read_text())
    assert all(c["passed"] for c in res["validity_checks"]) and len(res["validity_checks"]) == 7
    assert "converged" in res["fitted"]["sarima"]
    assert {m["model"] for m in res["metrics"]["primary"]} == set(CFG_BL["models"])
    pred = pd.read_csv(cli / "predictions" / "baselines_val_daily.csv")
    assert (pd.to_datetime(pred["issue_time"]).dt.hour == 0).all()
    assert len(pred) == len(CFG_BL["models"]) * res["sets"]["primary"]["issues"] * 24
    test_start = json.loads((cli / "features" / "split_manifest.json").read_text())["splits"]["test"]["start"]
    hourly_pred = pd.read_csv(cli / "predictions" / "baselines_val_hourly.csv.gz")
    assert hourly_pred["target_time"].max() < test_start
    for f in ("sarima_params.json", "ridge.json", "ridge.npz", "hour_of_week_profile.csv", "sarima.pkl"):
        assert (cli / "artifacts" / f).exists()


def test_recompute_reproduces_metrics(cli):
    r = recompute(cli)
    assert r.returncode == 0, r.stdout
    assert "ALL METRICS REPRODUCED" in r.stdout


def test_recompute_detects_tampering(cli, tmp_path):
    import shutil
    base = tmp_path / "t"
    shutil.copytree(cli, base)
    res_p = base / "report" / "baselines_results.json"
    res = json.loads(res_p.read_text())
    res["prediction_files"] = {k: str(base / "predictions" / Path(v).name) for k, v in res["prediction_files"].items()}
    res["observed_load_file"] = str(base / "processed" / "hourly_load.csv")
    res_p.write_text(json.dumps(res))
    f = base / "predictions" / "baselines_val_daily.csv"
    df = pd.read_csv(f)
    df.loc[0, "y_pred"] += 1.0
    df.to_csv(f, index=False, float_format="%.6f", lineterminator="\n")
    assert recompute(base).returncode == 1            # checksum mismatch
    Path(str(f) + ".sha256").write_text(f"{sha(f)}  {f.name}\n")
    r = recompute(base)
    assert r.returncode == 1 and "MISMATCH" in r.stdout  # metric mismatch


def test_deterministic_predictions(cli, tmp_path):
    import shutil
    base = tmp_path / "d"
    shutil.copytree(cli, base, ignore=shutil.ignore_patterns("predictions", "artifacts", "report"))
    assert run_bl(base).returncode == 0
    for name in ("baselines_val_daily.csv", "baselines_val_hourly.csv.gz"):
        assert sha(base / "predictions" / name) == sha(cli / "predictions" / name)


def test_stops_on_changed_features(cli, tmp_path):
    import shutil
    base = tmp_path / "s"
    shutil.copytree(cli, base, ignore=shutil.ignore_patterns("predictions", "artifacts", "report"))
    with (base / "features" / "samples.csv").open("a") as fh:
        fh.write("\n")
    r = run_bl(base)
    assert r.returncode == 1 and not (base / "predictions").exists()
