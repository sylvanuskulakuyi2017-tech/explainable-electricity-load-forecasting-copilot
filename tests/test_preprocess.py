"""Tests for scripts/preprocess.py.

A small SYNTHETIC file in the exact UCI format is built with known values,
audited with scripts/audit_dataset.py (as in Step 1), then preprocessed with a
test config whose windows fall inside the synthetic period."""
import json
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import preprocess as pp  # noqa: E402

COLS = ["Date", "Time", "Global_active_power", "Global_reactive_power", "Voltage",
        "Global_intensity", "Sub_metering_1", "Sub_metering_2", "Sub_metering_3"]
START = pd.Timestamp("2006-12-16 17:24")
N = int((pd.Timestamp("2006-12-20 21:02") - START) / pd.Timedelta(minutes=1)) + 1
CFG = {
    "version": "test", "decisions_document": "n/a", "missing_tokens": ["?", ""],
    "trim": {"finding": "F12", "start": "2006-12-17 00:00", "end": "2006-12-19 23:59"},
    "set_missing_windows": [{"finding": "F11", "start": "2006-12-18 10:09",
                             "end": "2006-12-18 12:49", "reason": "logger_freeze"}],
    "min_valid_minutes_per_hour": 45, "csv_float_decimals": 6,
    "validation_sample_hours": 40, "random_seed": 1,
}


def minute(ts):
    return int((pd.Timestamp(ts) - START) / pd.Timedelta(minutes=1))


def build_frame() -> pd.DataFrame:
    rng = np.random.default_rng(7)
    idx = pd.date_range(START, periods=N, freq="min")
    p = rng.uniform(0.2, 3.0, N).round(3)
    df = pd.DataFrame({
        "Date": [f"{d.day}/{d.month}/{d.year}" for d in idx], "Time": idx.strftime("%H:%M:%S"),
        "Global_active_power": [f"{x:.3f}" for x in p], "Global_reactive_power": "0.100",
        "Voltage": "240.000", "Global_intensity": [f"{x * 1000 / 240:.1f}" for x in p],
        "Sub_metering_1": "0.000", "Sub_metering_2": "1.000", "Sub_metering_3": "5.000"})

    def blank(a, b):  # missing like the real file: '?' and empty Sub_metering_3
        df.loc[a:b, COLS[2:8]] = "?"
        df.loc[a:b, "Sub_metering_3"] = ""

    blank(minute("2006-12-17 05:00"), minute("2006-12-17 05:14"))   # 45 valid minutes -> valid
    blank(minute("2006-12-17 06:00"), minute("2006-12-17 06:15"))   # 44 valid -> low_coverage
    blank(minute("2006-12-17 09:00"), minute("2006-12-17 11:59"))   # 3 empty hours -> no_data
    blank(minute("2006-12-17 13:30"), minute("2006-12-17 13:30"))   # single missing minute
    df.loc[minute("2006-12-17 15:20"), "Global_active_power"] = "9.500"  # extreme value, kept
    a, b = minute("2006-12-18 10:09"), minute("2006-12-18 12:49")   # frozen logger
    df.loc[a:b, "Global_active_power"] = "0.360"
    return df


def write_zip(df: pd.DataFrame, path: Path) -> None:
    text = df.to_csv(sep=";", index=False, lineterminator="\r\n")
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr("household_power_consumption.txt", text)


def run_audit(zip_path: Path, audit_dir: Path) -> None:
    r = subprocess.run([sys.executable, str(ROOT / "scripts" / "audit_dataset.py"), str(zip_path),
                        "--out", str(audit_dir)], capture_output=True, text=True)
    assert r.returncode == 0, r.stderr


def run_pp(base: Path, cfg=CFG) -> subprocess.CompletedProcess:
    (base / "cfg.json").write_text(json.dumps(cfg))
    return subprocess.run([sys.executable, str(ROOT / "scripts" / "preprocess.py"),
                           "--input", str(base / "raw" / "household_power_consumption.zip"),
                           "--audit-dir", str(base / "audit"), "--config", str(base / "cfg.json"),
                           "--out-csv", str(base / "processed" / "hourly_load.csv"),
                           "--report-dir", str(base / "report")], capture_output=True, text=True)


@pytest.fixture(scope="module")
def built(tmp_path_factory):
    base = tmp_path_factory.mktemp("pp")
    (base / "raw").mkdir()
    zp = base / "raw" / "household_power_consumption.zip"
    write_zip(build_frame(), zp)
    run_audit(zp, base / "audit")
    r = run_pp(base)
    assert r.returncode == 0, r.stdout + r.stderr
    h = pd.read_csv(base / "processed" / "hourly_load.csv", keep_default_na=False, na_values=[""])
    return base, h.set_index("timestamp")


def fresh_copy(built, tmp_path) -> Path:
    base = tmp_path / "copy"
    shutil.copytree(built[0] / "raw", base / "raw")
    shutil.copytree(built[0] / "audit", base / "audit")
    return base


# ------------------------------------------------------------- pipeline
def test_outputs_and_checksum(built):
    base, h = built
    for f in ["processed/hourly_load.csv.sha256", "report/preprocessing_report.md",
              "report/preprocessing_results.json", "report/preprocessing_summary.txt"]:
        assert (base / f).exists(), f
    assert list(h.reset_index().columns) == list(pp.COLUMNS)
    digest = (base / "processed" / "hourly_load.csv.sha256").read_text().split()[0]
    assert digest == pp.sha256_file(base / "processed" / "hourly_load.csv")
    res = json.loads((base / "report" / "preprocessing_results.json").read_text())
    assert all(c["passed"] for c in res["integrity_checks"] + res["validation_checks"])
    assert len(list((base / "report" / "hand_check").glob("*.txt"))) >= 5


def test_trim_and_grid(built):
    _, h = built
    assert h.index[0] == "2006-12-17 00:00" and h.index[-1] == "2006-12-19 23:00"
    assert len(h) == 72


def test_full_hour_is_plain_mean(built):
    _, h = built
    df = build_frame()
    a = minute("2006-12-17 02:00")
    expected = df["Global_active_power"].iloc[a:a + 60].astype(float).mean()
    assert h.at["2006-12-17 02:00", "valid_minutes"] == 60
    assert abs(h.at["2006-12-17 02:00", "load_kw"] - expected) <= 5e-7


def test_missing_minute_not_filled(built):
    _, h = built
    df = build_frame()
    a = minute("2006-12-17 13:00")
    vals = pd.to_numeric(df["Global_active_power"].iloc[a:a + 60], errors="coerce")
    assert h.at["2006-12-17 13:00", "valid_minutes"] == 59
    assert abs(h.at["2006-12-17 13:00", "load_kw"] - vals.mean()) <= 5e-7  # mean of 59, not 60


def test_coverage_threshold_45(built):
    _, h = built
    assert h.at["2006-12-17 05:00", "valid_minutes"] == 45 and h.at["2006-12-17 05:00", "missing"] == 0
    assert h.at["2006-12-17 06:00", "valid_minutes"] == 44 and h.at["2006-12-17 06:00", "missing"] == 1
    assert h.at["2006-12-17 06:00", "missing_reason"] == "low_coverage"
    assert np.isnan(h.at["2006-12-17 06:00", "load_kw"])


def test_no_data_hours(built):
    _, h = built
    for hr in ["2006-12-17 09:00", "2006-12-17 10:00", "2006-12-17 11:00"]:
        assert h.at[hr, "missing_reason"] == "no_data" and np.isnan(h.at[hr, "load_kw"])


def test_logger_freeze_set_missing(built):
    _, h = built
    for hr in ["2006-12-18 10:00", "2006-12-18 11:00", "2006-12-18 12:00"]:
        assert h.at[hr, "missing"] == 1 and h.at[hr, "missing_reason"] == "logger_freeze"
    assert h.at["2006-12-18 10:00", "treated_minutes"] == 51
    assert h.at["2006-12-18 11:00", "treated_minutes"] == 60
    assert h.at["2006-12-18 09:00", "missing"] == 0 and h.at["2006-12-18 13:00", "missing"] == 0


def test_extreme_value_kept(built):
    _, h = built
    df = build_frame()
    a = minute("2006-12-17 15:00")
    expected = df["Global_active_power"].iloc[a:a + 60].astype(float).mean()
    assert abs(h.at["2006-12-17 15:00", "load_kw"] - expected) <= 5e-7


def test_deterministic_output(built, tmp_path):
    base = fresh_copy(built, tmp_path)
    assert run_pp(base).returncode == 0
    assert pp.sha256_file(base / "processed" / "hourly_load.csv") == \
        pp.sha256_file(built[0] / "processed" / "hourly_load.csv")


# ---------------------------------------------------------- stop rules
def test_stops_on_checksum_mismatch(built, tmp_path):
    base = fresh_copy(built, tmp_path)
    df = build_frame()
    df.loc[100, "Voltage"] = "241.000"  # one changed reading
    write_zip(df, base / "raw" / "household_power_consumption.zip")
    r = run_pp(base)
    assert r.returncode == 1
    assert not (base / "processed").exists()
    fail = json.loads((base / "report" / "preprocessing_failure.json").read_text())
    assert {c["id"] for c in fail["checks"] if not c["passed"]} == {"I2", "I3"}


@pytest.mark.parametrize("path,value,check", [
    (("n_rows",), 1, "I4"),
    (("missing", "per_column", "Voltage", "count"), 0, "I11"),
    (("missing", "rows_all_numeric_missing"), 0, "I12"),
])
def test_stops_on_count_mismatch(built, tmp_path, path, value, check):
    base = fresh_copy(built, tmp_path)
    f = base / "audit" / "audit_results.json"
    a = json.loads(f.read_text())
    node = a
    for k in path[:-1]:
        node = node[k]
    node[path[-1]] = value
    f.write_text(json.dumps(a))
    r = run_pp(base)
    assert r.returncode == 1 and not (base / "processed").exists()
    fail = json.loads((base / "report" / "preprocessing_failure.json").read_text())
    assert check in {c["id"] for c in fail["checks"] if not c["passed"]}


def test_stops_without_step1_reference(built, tmp_path):
    base = fresh_copy(built, tmp_path)
    (base / "audit" / "audit_results.json").unlink()
    assert run_pp(base).returncode == 1


def test_order_check_detects_unsorted():
    p = pd.DataFrame({"timestamp": pd.to_datetime(["2006-12-17 00:01", "2006-12-17 00:00"]),
                      **{c: [1.0, 1.0] for c in pp.NUMERIC}})
    fmt = {"header": COLS, "unparseable_timestamps": 0,
           "tokens": {c: {"unparseable_count": 0} for c in pp.NUMERIC}}
    ref = {"n_rows": 2, "header": COLS, "unparseable_values": 0, "absent_minutes": 0,
           "missing_per_column": {c: 0 for c in pp.NUMERIC}, "rows_all_missing": 0,
           "rows_partially_missing": 0}
    res = {c["id"]: c["passed"] for c in pp.content_checks(p, fmt, ref)}
    assert res["I9"] is False


# ------------------------------------------------------- no leakage
def test_later_hour_never_changes_earlier_hour():
    idx = pd.date_range("2006-12-17 00:00", periods=180, freq="min")
    m = pd.DataFrame({c: 1.0 for c in pp.NUMERIC}, index=idx)
    m[pp.TARGET] = np.arange(180, dtype=float)
    m.loc[idx[10:20], pp.TARGET] = np.nan
    m["treated"] = False
    h1 = pp.aggregate(m.copy(), CFG)
    m2 = m.copy()
    m2.loc[idx[60:], pp.TARGET] = 999.0  # change every later reading
    h2 = pp.aggregate(m2, CFG)
    assert h1.iloc[0]["load_kw"] == h2.iloc[0]["load_kw"] == np.nanmean(np.r_[0:10, 20:60])
    assert h1.iloc[0]["valid_minutes"] == 50
