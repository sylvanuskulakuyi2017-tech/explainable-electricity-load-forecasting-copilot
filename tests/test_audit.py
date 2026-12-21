"""Tests for scripts/audit_dataset.py on a small SYNTHETIC file in the UCI format
with known, planted problems. (Synthetic data is used only for testing.)"""
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
COLS = ["Date", "Time", "Global_active_power", "Global_reactive_power", "Voltage",
        "Global_intensity", "Sub_metering_1", "Sub_metering_2", "Sub_metering_3"]


def make_file(path: Path) -> None:
    rng = np.random.default_rng(1)
    idx = pd.date_range("2006-12-16 17:24", periods=3 * 1440, freq="min")
    p = rng.uniform(0.3, 2.0, len(idx)).round(3)
    df = pd.DataFrame({
        "Date": [f"{d.day}/{d.month}/{d.year}" for d in idx], "Time": idx.strftime("%H:%M:%S"),
        "Global_active_power": p.astype(str), "Global_reactive_power": (p * 0.1).round(3).astype(str),
        "Voltage": "240.00", "Global_intensity": (p * 1000 / 240).round(1).astype(str),
        "Sub_metering_1": "0.000", "Sub_metering_2": "1.000", "Sub_metering_3": "5.000"})
    num = COLS[2:]
    df.loc[100:109, num] = "?"                          # 10-minute missing run
    df.loc[2000, num] = "?"                             # 1-minute missing run
    df.loc[500, "Global_active_power"] = "-0.5"         # negative value
    df.loc[600:602, "Global_active_power"] = "0.000"    # 3 zero loads
    df.loc[700, "Global_active_power"] = "0.020"        # near zero
    df.loc[800, "Voltage"] = "abc"                      # unparseable token
    df.loc[1000:1069, "Global_active_power"] = "1.234"  # 70 identical readings
    df.loc[1500, "Global_active_power"] = "60.0"        # sub-meters fine, extreme outlier
    df.loc[1600, "Sub_metering_3"] = "90.000"           # sub-meters exceed total
    df = df.drop(index=range(3000, 3030))               # 30 absent minutes (gap)
    dup_row = df.loc[[50]]                              # exact duplicate row
    conflict = df.loc[[60]].copy()
    conflict["Global_active_power"] = "9.999"           # duplicate timestamp, conflicting
    df = pd.concat([df, dup_row, conflict]).sort_index(kind="stable")
    df.to_csv(path, sep=";", index=False)


def test_audit_detects_planted_issues(tmp_path):
    data = tmp_path / "household_power_consumption.txt"
    make_file(data)
    out = tmp_path / "audit"
    res = subprocess.run([sys.executable, str(ROOT / "scripts" / "audit_dataset.py"), str(data),
                          "--out", str(out)], capture_output=True, text=True)
    assert res.returncode == 0, res.stderr
    r = json.loads((out / "audit_results.json").read_text())

    assert r["n_rows"] == 3 * 1440 - 30 + 2
    assert r["format"]["header"] == COLS
    assert r["format"]["duplicate_rows"] == 1
    assert r["format"]["tokens"]["Voltage"]["unparseable_count"] == 1
    assert r["format"]["tokens"]["Global_active_power"]["missing_token_counts"]["?"] == 11
    t = r["time"]
    assert t["duplicate_timestamps_distinct"] == 2
    assert t["duplicate_timestamps_with_conflicting_values"] == 1
    assert t["gaps_absent_rows"] == {"count": 1, "missing_minutes_total": 30,
                                     "largest": t["gaps_absent_rows"]["largest"]}
    m = r["missing"]
    assert m["rows_all_numeric_missing"] == 11
    assert m["grid_minutes_missing_target"] == 11 + 30
    assert m["missing_runs"]["longest"][0]["minutes"] == 30
    v = r["values"]
    assert v["negative_values"]["Global_active_power"] == 1
    assert v["zero_load_rows"] == 3
    assert v["near_zero_load_rows"]["count"] == 1
    assert r["describe"]["Global_active_power"]["max"] == 60.0
    assert r["physics"]["submeters_exceed_total_energy"]["count"] >= 1
    assert r["physics"]["stuck_load_runs_ge_60min"]["longest"][0]["minutes"] == 70
    ids = {f["id"] for f in r["findings"]}
    assert {"F1", "F2", "F3", "F4", "F6", "F7", "F9", "F11", "F13"} <= ids
    sha = (out / f"{data.name}.sha256").read_text().split()[0]
    assert sha == r["integrity"]["input_sha256"]
    assert (out / "audit_report.md").read_text().startswith("# Dataset audit report")


def test_wrong_expected_sha_fails(tmp_path):
    data = tmp_path / "household_power_consumption.txt"
    make_file(data)
    res = subprocess.run([sys.executable, str(ROOT / "scripts" / "audit_dataset.py"), str(data),
                          "--out", str(tmp_path / "a"), "--expected-sha256", "0" * 64],
                         capture_output=True, text=True)
    assert res.returncode == 2
