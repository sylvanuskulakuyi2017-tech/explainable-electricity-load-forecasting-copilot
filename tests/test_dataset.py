"""Tests for Step 3 (src/loadcast/dataset.py and scripts/build_dataset.py) on
SYNTHETIC hourly data in the Step 2 format with known gaps."""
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
from loadcast import dataset as ds  # noqa: E402

CFG = ds.load_config(ROOT / "config" / "dataset.json")
CFG = copy.deepcopy(CFG)
CFG["leakage_checks"]["perturbation_samples_per_split"] = 5
T0 = pd.Timestamp("2007-01-01 00:00")


def hourly(days=100) -> pd.DataFrame:
    idx = pd.date_range(T0, periods=days * 24, freq="h")
    rng = np.random.default_rng(3)
    load = 0.8 + 0.6 * np.sin(2 * np.pi * (idx.hour - 7) / 24) ** 2 + rng.gamma(2, 0.1, len(idx))
    s = pd.Series(load.round(6), index=idx)
    for start, n in [("2007-01-20 05:00", 1), ("2007-01-25 10:00", 2),
                     ("2007-02-05 03:00", 3), ("2007-02-20 00:00", 30)]:
        s[pd.Timestamp(start): pd.Timestamp(start) + pd.Timedelta(hours=n - 1)] = np.nan
    df = pd.DataFrame({"load_kw": s, "missing": s.isna().astype(int)})
    df.index.name = "timestamp"
    return df


@pytest.fixture(scope="module")
def built():
    h = hourly()
    splits = ds.compute_splits(h.index, CFG)
    ft = ds.build_feature_table(h, CFG, splits)
    scaler = ds.fit_scaler(ft, splits)
    samples, info = ds.build_samples(ft, CFG)
    return h, splits, ft, scaler, samples, info


def row_of(ft, ts):
    return ft.index.get_loc(pd.Timestamp(ts))


# ------------------------------------------------------------- splits
def test_whole_day_splits(built):
    _, splits, ft, *_ = built
    assert [splits[k]["days"] for k in ds.SPLITS] == [70, 15, 15]
    assert splits["val"]["start"] == T0 + pd.Timedelta(days=70)
    assert splits["test"]["end"] == ft.index[-1]
    assert (ft["split"] != "").all()


def test_real_period_rounding():
    idx = pd.date_range("2006-12-17 00:00", "2010-11-25 23:00", freq="h")
    s = ds.compute_splits(idx, CFG)
    assert [s[k]["days"] for k in ds.SPLITS] == [1008, 216, 216]
    assert s["val"]["start"] == pd.Timestamp("2009-09-20 00:00")
    assert s["test"]["start"] == pd.Timestamp("2010-04-24 00:00")


# --------------------------------------------------------- causal fill
def test_short_gaps_filled_from_past(built):
    _, _, ft, *_ = built
    r = row_of(ft, "2007-01-25 10:00")
    assert ft["input_filled"].iloc[r] == 1 and ft["input_filled"].iloc[r + 1] == 1
    assert ft["load_input_kw"].iloc[r] == ft["load_kw"].iloc[r - 1] == ft["load_input_kw"].iloc[r + 1]
    assert ft["fill_source_time"].iloc[r + 1] == ft.index[r - 1]


def test_three_hour_gap_third_hour_not_filled(built):
    _, _, ft, *_ = built
    r = row_of(ft, "2007-02-05 03:00")
    assert list(ft["input_filled"].iloc[r:r + 3]) == [1, 1, 0]
    assert np.isnan(ft["load_input_kw"].iloc[r + 2])


# ------------------------------------------------------------ samples
def test_window_rules(built):
    _, _, ft, _, samples, _ = built
    issue = set(samples["issue_time"])
    third = pd.Timestamp("2007-02-05 05:00")          # unfilled 3rd hour of the 3-h gap
    assert not any((t - pd.Timedelta(hours=168) <= third < t) for t in issue)
    two = samples[samples["issue_time"] == pd.Timestamp("2007-01-26 00:00")]
    assert len(two) == 1 and two["n_filled_inputs"].iloc[0] == 3   # 1-h + 2-h gaps inside the window
    gap1 = pd.Timestamp("2007-01-20 05:00")            # missing target hour
    assert not any((t <= gap1 <= t + pd.Timedelta(hours=23)) for t in issue)


def test_samples_targets_in_one_split(built):
    _, splits, _, _, samples, info = built
    for k, s in splits.items():
        sk = samples[samples["split"] == k]
        assert (sk["target_start"] >= s["start"]).all() and (sk["target_end"] <= s["end"]).all()
    assert info["dropped_by_reason_not_exclusive"]["targets_span_two_splits"] == 2 * 23


def test_first_sample_has_full_history(built):
    _, _, ft, _, samples, _ = built
    assert samples["issue_time"].iloc[0] == ft.index[0] + pd.Timedelta(hours=168)


# ------------------------------------------------------------- arrays
def test_shapes_and_inverse(built):
    _, _, ft, scaler, samples, _ = built
    a = ds.arrays_for_split(ft, samples, "train", scaler, CFG)
    n = (samples["split"] == "train").sum()
    assert a["X_seq"].shape == (n, 168, len(ds.SEQ_FEATURES))
    assert a["X_fut"].shape == (n, 24, len(ds.FUT_FEATURES))
    assert a["X_ctx"].shape == (n, len(ds.CTX_FEATURES)) and a["y_z"].shape == (n, 24)
    assert np.allclose(a["y_z"] * scaler["std"] + scaler["mean"], a["y_kw"], atol=1e-5)
    assert not np.isnan(a["X_seq"]).any()


def test_lag_features_are_window_values(built):
    _, _, ft, scaler, samples, _ = built
    a = ds.arrays_for_split(ft, samples, "val", scaler, CFG)
    i24, i168 = ds.FUT_FEATURES.index("lag24_z"), ds.FUT_FEATURES.index("lag168_z")
    for k in (0, 12, 23):
        assert np.array_equal(a["X_fut"][:, k, i24], a["X_seq"][:, 168 + k - 24, 0])
        assert np.array_equal(a["X_fut"][:, k, i168], a["X_seq"][:, k, 0])


def test_daily_issue_filter(built):
    _, _, ft, scaler, samples, _ = built
    a = ds.arrays_for_split(ft, samples, "test", scaler, CFG, daily_only=True)
    assert all(pd.Timestamp(t).hour == 0 for t in a["issue_time"])


# --------------------------------------------------------- no leakage
def test_scaler_uses_train_only(built):
    h, splits, ft, scaler, *_ = built
    h2 = h.copy()
    later = h2.index >= splits["val"]["start"]
    h2.loc[later, "load_kw"] = 50.0
    s2 = ds.fit_scaler(ds.build_feature_table(h2, CFG, splits), splits)
    assert (s2["mean"], s2["std"]) == (scaler["mean"], scaler["std"])
    h2.loc[h2.index[10], "load_kw"] = 50.0
    s3 = ds.fit_scaler(ds.build_feature_table(h2, CFG, splits), splits)
    assert s3["mean"] != scaler["mean"]


def test_future_values_do_not_change_inputs(built):
    h, splits, ft, scaler, samples, _ = built
    r = int(samples["row"].iloc[len(samples) // 2])
    base = ds.build_arrays(ft, np.array([r]), scaler, CFG)
    h2 = h.copy()
    h2.iloc[r:, h2.columns.get_loc("load_kw")] = 9.9
    ft2 = ds.build_feature_table(h2, CFG, splits)
    pert = ds.build_arrays(ft2, np.array([r]), scaler, CFG)
    for x in ("X_seq", "X_fut", "X_ctx"):
        assert np.array_equal(base[x], pert[x])
    assert not np.array_equal(base["y_kw"], pert["y_kw"])


def test_leakage_checks_pass(built):
    _, splits, ft, scaler, samples, _ = built
    res = ds.leakage_checks(ft, samples, scaler, splits, CFG)
    assert all(c["passed"] for c in res), [c for c in res if not c["passed"]]


@pytest.mark.parametrize("plant,check", [("wrong_split", "L2"), ("shuffled", "L3"), ("scaler", "L7")])
def test_leakage_checks_detect_planted_errors(built, plant, check):
    _, splits, ft, scaler, samples, _ = built
    s, sc = samples.copy(), dict(scaler)
    if plant == "wrong_split":
        s.loc[s.index[s["split"] == "val"][0], "split"] = "train"
    elif plant == "shuffled":
        s = s.sample(frac=1, random_state=0)
    else:
        sc["mean"] += 0.01
    res = {c["id"]: c["passed"] for c in ds.leakage_checks(ft, s, sc, splits, CFG)}
    assert res[check] is False


# ----------------------------------------------------------- CLI
def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def write_inputs(base: Path):
    (base / "processed").mkdir(parents=True)
    h = hourly()
    out = h.reset_index()
    out["timestamp"] = out["timestamp"].dt.strftime("%Y-%m-%d %H:%M")
    csv = base / "processed" / "hourly_load.csv"
    out.to_csv(csv, index=False, float_format="%.6f", lineterminator="\n")
    Path(str(csv) + ".sha256").write_text(f"{sha(csv)}  hourly_load.csv\n")
    (base / "prep.json").write_text(json.dumps({"output": {"sha256": sha(csv), "rows": len(h)}}))
    cfg = copy.deepcopy(CFG)
    (base / "cfg.json").write_text(json.dumps(cfg))
    return csv


def run_cli(base: Path):
    return subprocess.run([sys.executable, str(ROOT / "scripts" / "build_dataset.py"),
                           "--hourly", str(base / "processed" / "hourly_load.csv"),
                           "--prep-results", str(base / "prep.json"), "--config", str(base / "cfg.json"),
                           "--out-dir", str(base / "features"), "--report-dir", str(base / "report")],
                          capture_output=True, text=True)


def test_cli_end_to_end_and_deterministic(tmp_path):
    write_inputs(tmp_path)
    r = run_cli(tmp_path)
    assert r.returncode == 0, r.stdout + r.stderr
    for f in ["hourly_features.csv", "samples.csv", "scaler.json", "split_manifest.json", "samples.csv.sha256"]:
        assert (tmp_path / "features" / f).exists()
    res = json.loads((tmp_path / "report" / "dataset_results.json").read_text())
    assert all(c["passed"] for c in res["leakage_checks"]) and len(res["leakage_checks"]) == 10
    first = sha(tmp_path / "features" / "samples.csv"), sha(tmp_path / "features" / "hourly_features.csv")
    assert run_cli(tmp_path).returncode == 0
    assert (sha(tmp_path / "features" / "samples.csv"), sha(tmp_path / "features" / "hourly_features.csv")) == first
    ft, samples, scaler = ds.load_built(tmp_path / "features")
    assert len(ds.arrays_for_split(ft, samples, "train", scaler, CFG)["y_z"]) == res["splits"][0]["samples"]


def test_cli_stops_on_changed_input(tmp_path):
    csv = write_inputs(tmp_path)
    with csv.open("a") as f:
        f.write("\n")
    r = run_cli(tmp_path)
    assert r.returncode == 1 and not (tmp_path / "features").exists()
    assert json.loads((tmp_path / "report" / "dataset_failure.json").read_text())["stage"] == "input integrity"
