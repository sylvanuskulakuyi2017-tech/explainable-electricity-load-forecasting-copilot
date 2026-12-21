"""Step 1: audit the raw UCI Individual Household Electric Power Consumption file.

    python scripts/audit_dataset.py data/raw/household_power_consumption.zip
    python scripts/audit_dataset.py data/raw/household_power_consumption.txt \
        --expected-sha256 <hash> --near-zero-kw 0.05 --out reports/audit

The input file is only read, never modified. Outputs (in --out, default reports/audit/):
    audit_summary.txt     terminal summary (also printed)
    audit_report.md       detailed audit report
    audit_results.json    machine-readable results
    <input file>.sha256   checksum in `sha256sum -c` format

The audit describes the data; it does not change or clean it. The
"Findings requiring a decision" table in the report has an empty decision
column, which is filled in during the Step 1 review.
"""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import platform
import sys
import time
import zipfile
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

SCRIPT_VERSION = "1.0.0"

# Reference values from the UCI dataset page (id 235, DOI 10.24432/C58K54)
DOCUMENTED = {
    "instances": 2_075_259,
    "features": 9,
    "period": "December 2006 to November 2010 (47 months)",
    "missing_rows_pct_approx": 1.25,
    "licence": "CC BY 4.0",
    "doi": "10.24432/C58K54",
    "file": "household_power_consumption.txt",
}
EXPECTED_COLUMNS = ["Date", "Time", "Global_active_power", "Global_reactive_power",
                    "Voltage", "Global_intensity", "Sub_metering_1",
                    "Sub_metering_2", "Sub_metering_3"]
NUMERIC = EXPECTED_COLUMNS[2:]
UNITS = {"Global_active_power": "kW", "Global_reactive_power": "kW", "Voltage": "V",
         "Global_intensity": "A", "Sub_metering_1": "Wh", "Sub_metering_2": "Wh",
         "Sub_metering_3": "Wh"}
MISSING_TOKENS = {"?", ""}
TARGET = "Global_active_power"


# ---------------------------------------------------------------- helpers
def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(chunk), b""):
            h.update(block)
    return h.hexdigest()


def to_py(o):
    """Make numpy / pandas objects JSON-serialisable."""
    if isinstance(o, dict):
        return {str(k): to_py(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [to_py(v) for v in o]
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return None if np.isnan(o) else round(float(o), 6)
    if isinstance(o, float):
        return None if np.isnan(o) else round(o, 6)
    if isinstance(o, (np.bool_,)):
        return bool(o)
    if isinstance(o, (pd.Timestamp, datetime)):
        return o.isoformat()
    if isinstance(o, pd.Timedelta):
        return str(o)
    return o


def ts(t) -> str:
    return pd.Timestamp(t).strftime("%Y-%m-%d %H:%M")


def pct(a: int, b: int) -> float:
    return round(100 * a / b, 4) if b else 0.0


def runs(mask: np.ndarray) -> pd.DataFrame:
    """Start index and length of every run of True values in a boolean array."""
    m = np.concatenate([[False], mask.astype(bool), [False]])
    d = np.diff(m.astype(np.int8))
    starts, ends = np.where(d == 1)[0], np.where(d == -1)[0]
    return pd.DataFrame({"start": starts, "length": ends - starts})


# ---------------------------------------------------------------- loading
def open_input(path: Path) -> tuple[bytes, dict]:
    """Return the raw text bytes and integrity information. A .zip is read in
    memory; nothing is extracted to disk."""
    info = {"input_path": str(path), "input_size_bytes": path.stat().st_size,
            "input_sha256": sha256_file(path)}
    if path.suffix.lower() == ".zip":
        with zipfile.ZipFile(path) as z:
            members = z.namelist()
            txt = [n for n in members if n.lower().endswith(".txt")]
            if len(txt) != 1:
                raise SystemExit(f"expected exactly one .txt in the zip, found {members}")
            raw = z.read(txt[0])
            info.update(zip_members=members, zip_test=z.testzip() or "OK",
                        data_member=txt[0])
    else:
        raw = path.read_bytes()
        info["data_member"] = path.name
    info.update(data_size_bytes=len(raw), data_sha256=sha256_bytes(raw))
    return raw, info


def load(raw: bytes) -> tuple[pd.DataFrame, dict]:
    """Read everything as text first so unexpected tokens can be counted,
    then convert column by column."""
    text_lines = raw.count(b"\n") + (0 if raw.endswith(b"\n") else 1)
    df = pd.read_csv(io.BytesIO(raw), sep=";", dtype=str, na_filter=False,
                     low_memory=False)
    fmt = {"header": list(df.columns), "physical_lines": int(text_lines),
           "encoding_utf8_ok": True, "separator": ";"}
    try:
        raw.decode("utf-8")
    except UnicodeDecodeError:
        fmt["encoding_utf8_ok"] = False
    fmt["line_endings"] = "CRLF" if b"\r\n" in raw[:10000] else "LF"

    parsed = pd.DataFrame(index=df.index)
    tokens = {}
    for c in df.columns:
        if c not in NUMERIC:
            continue
        s = df[c].str.strip()
        is_missing_tok = s.isin(MISSING_TOKENS)
        num = pd.to_numeric(s.where(~is_missing_tok), errors="coerce")
        bad = num.isna() & ~is_missing_tok
        decimals = s[~is_missing_tok & ~bad].str.split(".").str[1].str.len().fillna(0)
        tokens[c] = {
            "missing_token_counts": {t: int((s == t).sum()) for t in MISSING_TOKENS},
            "unparseable_count": int(bad.sum()),
            "unparseable_examples": sorted(s[bad].unique().tolist())[:10],
            "max_decimals": int(decimals.max()) if len(decimals) else 0,
        }
        parsed[c] = num.astype("float64")

    stamp = pd.to_datetime(df["Date"].str.strip() + " " + df["Time"].str.strip(),
                           format="%d/%m/%Y %H:%M:%S", errors="coerce")
    parsed.insert(0, "timestamp", stamp)
    fmt["unparseable_timestamps"] = int(stamp.isna().sum())
    fmt["unparseable_timestamp_examples"] = (
        (df.loc[stamp.isna(), "Date"] + " " + df.loc[stamp.isna(), "Time"]).head(10).tolist())
    fmt["raw_dtypes"] = {c: str(df[c].dtype) for c in df.columns}
    fmt["parsed_dtypes"] = {c: str(parsed[c].dtype) for c in parsed.columns}
    fmt["tokens"] = tokens
    # full-row duplicates on the raw text (before any conversion)
    fmt["duplicate_rows"] = int(df.duplicated().sum())
    return parsed, fmt


# ---------------------------------------------------------------- checks
def check_time(p: pd.DataFrame) -> dict:
    t = p["timestamp"].dropna()
    order_back = int((t.diff() < pd.Timedelta(0)).sum())
    dup_mask = t.duplicated(keep=False)
    dup_ts = t[dup_mask]
    conflicting = 0
    if len(dup_ts):
        g = p.loc[dup_ts.index].groupby("timestamp")[NUMERIC]
        conflicting = int((g.nunique(dropna=False) > 1).any(axis=1).sum())

    u = pd.Series(np.sort(t.unique()))
    step = u.diff().dropna()
    off_grid = int((t.dt.second != 0).sum())
    gaps = step[step > pd.Timedelta(minutes=1)]
    gap_rows = []
    for i, d in gaps.sort_values(ascending=False).head(20).items():
        gap_rows.append({"after": ts(u[i - 1]), "before": ts(u[i]),
                         "missing_minutes": int(d / pd.Timedelta(minutes=1)) - 1})
    expected = int((u.iloc[-1] - u.iloc[0]) / pd.Timedelta(minutes=1)) + 1
    return {
        "first": ts(u.iloc[0]), "last": ts(u.iloc[-1]),
        "span_days": round((u.iloc[-1] - u.iloc[0]) / pd.Timedelta(days=1), 2),
        "expected_minutes_in_span": expected,
        "unique_timestamps": int(len(u)),
        "rows_out_of_order": order_back,
        "is_sorted": order_back == 0,
        "timestamps_not_on_whole_minute": off_grid,
        "duplicate_timestamp_rows": int(dup_mask.sum()),
        "duplicate_timestamps_distinct": int(dup_ts.nunique()),
        "duplicate_timestamps_with_conflicting_values": conflicting,
        "duplicate_timestamp_examples": [ts(x) for x in dup_ts.unique()[:10]],
        "step_distribution": {str(k): int(v) for k, v in step.value_counts().head(10).items()},
        "gaps_absent_rows": {"count": int(len(gaps)),
                             "missing_minutes_total": int(sum(gaps / pd.Timedelta(minutes=1)) - len(gaps)),
                             "largest": gap_rows},
    }


def check_missing(p: pd.DataFrame) -> dict:
    n = len(p)
    na = p[NUMERIC].isna()
    all_missing = na.all(axis=1)
    partial = na.any(axis=1) & ~all_missing
    per_col = {c: {"count": int(na[c].sum()), "pct": pct(int(na[c].sum()), n)} for c in NUMERIC}

    # runs on a complete one-minute grid: a minute is missing if its row is
    # absent OR its target value is NaN
    s = p.dropna(subset=["timestamp"]).drop_duplicates("timestamp").set_index("timestamp")[TARGET]
    grid = s.reindex(pd.date_range(s.index.min(), s.index.max(), freq="min"))
    r = runs(grid.isna().to_numpy())
    bins = [0, 1, 5, 30, 60, 180, 1440, np.inf]
    labels = ["1 min", "2-5 min", "6-30 min", "31-60 min", "61-180 min", "181 min-1 day", "> 1 day"]
    dist = pd.cut(r["length"], bins=bins, labels=labels).value_counts().reindex(labels).fillna(0)
    minutes_in = r.groupby(pd.cut(r["length"], bins=bins, labels=labels), observed=False)["length"].sum()
    longest = [{"start": ts(grid.index[a]), "end": ts(grid.index[a + l - 1]),
                "minutes": int(l), "hours": round(l / 60, 1)}
               for a, l in r.sort_values("length", ascending=False).head(15).itertuples(index=False)]

    by_month = (grid.isna().groupby(grid.index.to_period("M")).mean() * 100).round(2)
    return {
        "rows_all_numeric_missing": int(all_missing.sum()),
        "rows_all_numeric_missing_pct": pct(int(all_missing.sum()), n),
        "rows_partially_missing": int(partial.sum()),
        "per_column": per_col,
        "grid_minutes": int(len(grid)),
        "grid_minutes_missing_target": int(grid.isna().sum()),
        "grid_minutes_missing_target_pct": pct(int(grid.isna().sum()), len(grid)),
        "missing_runs": {"count": int(len(r)),
                         "by_length": {k: int(v) for k, v in dist.items()},
                         "minutes_by_length": {k: int(v) for k, v in minutes_in.items()},
                         "longest": longest},
        "missing_pct_by_month": {str(k): float(v) for k, v in by_month.items()},
    }


def describe(p: pd.DataFrame) -> dict:
    out = {}
    q = [0.001, 0.01, 0.05, 0.25, 0.5, 0.75, 0.95, 0.99, 0.999]
    for c in NUMERIC:
        x = p[c].dropna()
        out[c] = {"unit": UNITS[c], "count": int(len(x)), "mean": x.mean(), "std": x.std(),
                  "min": x.min(), **{f"p{round(k * 100, 1):g}": x.quantile(k) for k in q},
                  "max": x.max(), "skewness": x.skew(), "distinct_values": int(x.nunique())}
    return out


def check_values(p: pd.DataFrame, near_zero_kw: float) -> dict:
    res = {"negative_values": {c: int((p[c] < 0).sum()) for c in NUMERIC}}
    y = p[TARGET]
    res["zero_load_rows"] = int((y == 0).sum())
    res["near_zero_load_rows"] = {"threshold_kw": near_zero_kw,
                                  "count": int(((y > 0) & (y < near_zero_kw)).sum()),
                                  "count_incl_zero": int((y < near_zero_kw).sum())}
    res["min_positive_load_kw"] = y[y > 0].min()

    # statistical outliers (descriptive only: a skewed load is expected to have many)
    out = {}
    for c in NUMERIC:
        x = p[c].dropna()
        q1, q3 = x.quantile([0.25, 0.75])
        iqr = q3 - q1
        med = x.median()
        mad = (x - med).abs().median()
        rz = 0.6745 * (x - med) / mad if mad > 0 else pd.Series(0, index=x.index)
        out[c] = {"iqr_1.5_low": int((x < q1 - 1.5 * iqr).sum()),
                  "iqr_1.5_high": int((x > q3 + 1.5 * iqr).sum()),
                  "iqr_3_high": int((x > q3 + 3 * iqr).sum()),
                  "robust_z_gt_3.5": int((rz.abs() > 3.5).sum()),
                  "fence_high_1.5": q3 + 1.5 * iqr}
    res["statistical_outliers"] = out
    top = p.nlargest(10, TARGET)[["timestamp", TARGET]]
    res["top10_load"] = [{"timestamp": ts(a), "kw": b} for a, b in top.itertuples(index=False)]
    return res


def check_physics(p: pd.DataFrame) -> dict:
    """Physical-plausibility and internal-consistency checks."""
    ok = p[NUMERIC].notna().all(axis=1)
    q = p[ok]
    n = len(q)
    # 1) sub-meters cannot exceed total active energy in the minute (UCI formula)
    active_wh = q[TARGET] * 1000 / 60
    other_wh = active_wh - q[["Sub_metering_1", "Sub_metering_2", "Sub_metering_3"]].sum(axis=1)
    viol_sub = other_wh < -1.0  # 1 Wh tolerance for rounding of the sub-meters
    # 2) apparent power from V*I vs from P and Q (I is rounded to 0.2 A)
    s_vi = q["Voltage"] * q["Global_intensity"] / 1000
    s_pq = np.sqrt(q[TARGET] ** 2 + q["Global_reactive_power"] ** 2)
    big = s_vi > 0.5
    rel = (s_pq[big] - s_vi[big]).abs() / s_vi[big]
    # 3) voltage band: 230 V +/- 10 %
    v_low, v_high = (q["Voltage"] < 207).sum(), (q["Voltage"] > 253).sum()
    # 4) stuck readings: identical consecutive load values
    y = p[TARGET].to_numpy()
    same = np.concatenate([[False], (y[1:] == y[:-1]) & ~np.isnan(y[1:])])
    r = runs(same)
    r["length"] += 1  # a run of k equal steps means k+1 identical readings
    long_r = r[r["length"] >= 60].sort_values("length", ascending=False)
    stuck = [{"start": ts(p["timestamp"].iat[a - 1]), "minutes": int(l), "value_kw": y[a]}
             for a, l in long_r.head(10).itertuples(index=False)]
    return {
        "rows_checked": n,
        "submeters_exceed_total_energy": {"count": int(viol_sub.sum()), "pct": pct(int(viol_sub.sum()), n),
                                          "worst_wh": float(other_wh.min())},
        "unmetered_energy_wh_per_min": {"mean": other_wh.mean(), "min": other_wh.min(), "max": other_wh.max()},
        "apparent_power_mismatch_gt_15pct": {"rows_with_S_over_0.5kVA": int(big.sum()),
                                             "count": int((rel > 0.15).sum()),
                                             "pct": pct(int((rel > 0.15).sum()), int(big.sum())),
                                             "median_rel_diff": rel.median()},
        "voltage_outside_207_253V": {"low": int(v_low), "high": int(v_high)},
        "stuck_load_runs_ge_60min": {"count": int(len(long_r)), "longest": stuck},
    }


def check_calendar_and_hourly(p: pd.DataFrame, near_zero_kw: float) -> dict:
    s = p.dropna(subset=["timestamp"]).drop_duplicates("timestamp").set_index("timestamp")[TARGET]
    valid_per_day = s.notna().groupby(s.index.normalize()).sum()
    all_days = pd.date_range(s.index.min().normalize(), s.index.max().normalize(), freq="D")
    valid_per_day = valid_per_day.reindex(all_days, fill_value=0)
    # preview of the hourly view used in Step 2 (no filling)
    cnt = s.resample("1h").count()
    mean = s.resample("1h").mean()
    hours = len(cnt)
    low_cov = {f"<{k}_valid_minutes": int((cnt < k).sum()) for k in (60, 45, 30, 1)}
    hm = mean[cnt >= 30]
    return {
        "days_in_span": int(len(all_days)),
        "complete_days_1440": int((valid_per_day == 1440).sum()),
        "partial_days": int(((valid_per_day > 0) & (valid_per_day < 1440)).sum()),
        "days_without_valid_data": int((valid_per_day == 0).sum()),
        "first_day_valid_minutes": int(valid_per_day.iloc[0]),
        "last_day_valid_minutes": int(valid_per_day.iloc[-1]),
        "rows_per_year": {str(k): int(v) for k, v in s.groupby(s.index.year).size().items()},
        "hourly_preview": {
            "hours_in_span": int(hours),
            "hours_by_coverage": low_cov,
            "hourly_mean_kw_min": hm.min(), "hourly_mean_kw_max": hm.max(),
            "hours_with_mean_below_near_zero": int((hm < near_zero_kw).sum()),
            "hours_with_mean_below_0.1kw": int((hm < 0.1).sum()),
            "note": "hours with >= 30 valid minutes, no filling; Step 2 defines the final rule",
        },
    }


def documented_comparison(info: dict, fmt: dict, timec: dict, miss: dict, n_rows: int) -> list[dict]:
    return [
        {"item": "rows", "documented": DOCUMENTED["instances"], "observed": n_rows,
         "match": n_rows == DOCUMENTED["instances"]},
        {"item": "columns (incl. Date, Time)", "documented": DOCUMENTED["features"],
         "observed": len(fmt["header"]), "match": len(fmt["header"]) == DOCUMENTED["features"]},
        {"item": "column names", "documented": ", ".join(EXPECTED_COLUMNS),
         "observed": ", ".join(fmt["header"]), "match": fmt["header"] == EXPECTED_COLUMNS},
        {"item": "period", "documented": DOCUMENTED["period"],
         "observed": f"{timec['first']} to {timec['last']}",
         "match": timec["first"].startswith("2006-12") and timec["last"].startswith("2010-11")},
        {"item": "rows with missing values (%)", "documented": f"~{DOCUMENTED['missing_rows_pct_approx']}",
         "observed": miss["rows_all_numeric_missing_pct"],
         "match": abs(miss["rows_all_numeric_missing_pct"] - DOCUMENTED["missing_rows_pct_approx"]) < 0.1},
        {"item": "data file name", "documented": DOCUMENTED["file"],
         "observed": Path(info["data_member"]).name, "match": Path(info["data_member"]).name == DOCUMENTED["file"]},
    ]


def findings(r: dict) -> list[dict]:
    """Issues that need a documented treatment (decision column left empty)."""
    f = []
    t, m, v, ph, cal = r["time"], r["missing"], r["values"], r["physics"], r["calendar"]
    if m["grid_minutes_missing_target"]:
        f.append({"id": "F1", "issue": "Missing load minutes",
                  "evidence": f"{m['grid_minutes_missing_target']} minutes ({m['grid_minutes_missing_target_pct']}%) "
                              f"in {m['missing_runs']['count']} runs; longest {m['missing_runs']['longest'][0]['hours']} h",
                  "affects": "Step 2 coverage and forward-fill limit"})
    if t["gaps_absent_rows"]["count"]:
        f.append({"id": "F2", "issue": "Timestamps absent from the file",
                  "evidence": f"{t['gaps_absent_rows']['count']} gaps, {t['gaps_absent_rows']['missing_minutes_total']} minutes",
                  "affects": "Step 2 (treat like missing minutes?)"})
    if t["duplicate_timestamp_rows"]:
        f.append({"id": "F3", "issue": "Duplicate timestamps",
                  "evidence": f"{t['duplicate_timestamp_rows']} rows, {t['duplicate_timestamps_with_conflicting_values']} with conflicting values",
                  "affects": "Step 2 aggregation"})
    if r["format"]["duplicate_rows"]:
        f.append({"id": "F4", "issue": "Duplicate rows", "evidence": f"{r['format']['duplicate_rows']} rows",
                  "affects": "Step 2"})
    if not t["is_sorted"]:
        f.append({"id": "F5", "issue": "Rows out of time order", "evidence": f"{t['rows_out_of_order']} backward steps",
                  "affects": "Step 2 (sort before use)"})
    if any(v["negative_values"].values()):
        f.append({"id": "F6", "issue": "Negative readings", "evidence": str({k: x for k, x in v["negative_values"].items() if x}),
                  "affects": "Step 2"})
    if v["zero_load_rows"] or v["near_zero_load_rows"]["count"] or cal["hourly_preview"]["hours_with_mean_below_near_zero"]:
        f.append({"id": "F7", "issue": "Zero / near-zero load",
                  "evidence": f"{v['zero_load_rows']} zero minutes, {v['near_zero_load_rows']['count']} minutes in (0, "
                              f"{v['near_zero_load_rows']['threshold_kw']}) kW; {cal['hourly_preview']['hours_with_mean_below_near_zero']} "
                              f"hourly means below {v['near_zero_load_rows']['threshold_kw']} kW",
                  "affects": "Step 4 MAPE exclusion rule"})
    f.append({"id": "F8", "issue": "Statistical outliers in load (high side)",
              "evidence": f"{v['statistical_outliers'][TARGET]['iqr_1.5_high']} minutes above Q3+1.5 IQR "
                          f"({v['statistical_outliers'][TARGET]['fence_high_1.5']:.3f} kW); max {r['describe'][TARGET]['max']} kW",
              "affects": "keep or cap (load is right-skewed)"})
    if ph["submeters_exceed_total_energy"]["count"]:
        f.append({"id": "F9", "issue": "Sub-meters exceed total active energy",
                  "evidence": f"{ph['submeters_exceed_total_energy']['count']} rows (worst {ph['submeters_exceed_total_energy']['worst_wh']:.1f} Wh)",
                  "affects": "use of sub-meter features"})
    if ph["voltage_outside_207_253V"]["low"] or ph["voltage_outside_207_253V"]["high"]:
        f.append({"id": "F10", "issue": "Voltage outside 230 V +/-10 %",
                  "evidence": str(ph["voltage_outside_207_253V"]), "affects": "voltage is not a model input"})
    if ph["stuck_load_runs_ge_60min"]["count"]:
        f.append({"id": "F11", "issue": "Identical consecutive load readings >= 60 min",
                  "evidence": f"{ph['stuck_load_runs_ge_60min']['count']} runs; longest "
                              f"{ph['stuck_load_runs_ge_60min']['longest'][0]['minutes']} min",
                  "affects": "possible sensor freeze"})
    if cal["first_day_valid_minutes"] < 1440 or cal["last_day_valid_minutes"] < 1440:
        f.append({"id": "F12", "issue": "Partial first/last day",
                  "evidence": f"first {cal['first_day_valid_minutes']}, last {cal['last_day_valid_minutes']} valid minutes",
                  "affects": "Step 3 split boundaries"})
    if any(x["unparseable_count"] for x in r["format"]["tokens"].values()) or r["format"]["unparseable_timestamps"]:
        f.append({"id": "F13", "issue": "Unparseable values", "evidence": "see Format section", "affects": "Step 2 parsing"})
    return f


# ---------------------------------------------------------------- output
def md_table(rows: list[dict], cols: list[str] | None = None) -> str:
    if not rows:
        return "_none_\n"
    cols = cols or list(rows[0].keys())
    fmt = lambda x: f"{x:.4g}" if isinstance(x, float) else str(x)
    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    lines += ["| " + " | ".join(fmt(r.get(c, "")) for c in cols) + " |" for r in rows]
    return "\n".join(lines) + "\n"


def summary_text(r: dict) -> str:
    i, t, m, v, ph, cal = r["integrity"], r["time"], r["missing"], r["values"], r["physics"], r["calendar"]
    d = r["describe"][TARGET]
    L = [
        "=" * 70,
        f"DATASET AUDIT  {r['meta']['run_utc']}  (script {SCRIPT_VERSION})",
        "=" * 70,
        f"File              {i['input_path']}  ({i['input_size_bytes']:,} bytes)",
        f"SHA-256 (input)   {i['input_sha256']}",
        f"SHA-256 (data)    {i['data_sha256']}  [{i['data_member']}]",
        f"Expected SHA-256  {i.get('expected_sha256_match', 'not given')}",
        f"Rows              {r['n_rows']:,}   Columns {len(r['format']['header'])}",
        f"Period            {t['first']} .. {t['last']}  ({t['span_days']} days)",
        f"Sorted            {t['is_sorted']}   duplicate timestamps {t['duplicate_timestamp_rows']}   duplicate rows {r['format']['duplicate_rows']}",
        f"Absent minutes    {t['gaps_absent_rows']['missing_minutes_total']:,} in {t['gaps_absent_rows']['count']} gaps",
        f"Missing rows      {m['rows_all_numeric_missing']:,} ({m['rows_all_numeric_missing_pct']}%), partial {m['rows_partially_missing']}",
        f"Missing load      {m['grid_minutes_missing_target']:,} of {m['grid_minutes']:,} grid minutes "
        f"({m['grid_minutes_missing_target_pct']}%), {m['missing_runs']['count']} runs, longest "
        f"{m['missing_runs']['longest'][0]['hours'] if m['missing_runs']['longest'] else 0} h",
        f"Negative values   {sum(v['negative_values'].values())}",
        f"Zero load         {v['zero_load_rows']}   near-zero (<{v['near_zero_load_rows']['threshold_kw']} kW) {v['near_zero_load_rows']['count']}",
        f"Load kW           mean {d['mean']:.3f}  median {d['p50']:.3f}  min {d['min']}  max {d['max']}",
        f"Outliers (load)   {v['statistical_outliers'][TARGET]['iqr_1.5_high']:,} above Q3+1.5 IQR",
        f"Sub-meter > total {ph['submeters_exceed_total_energy']['count']}   voltage out of band "
        f"{ph['voltage_outside_207_253V']['low'] + ph['voltage_outside_207_253V']['high']}   stuck runs >=60 min "
        f"{ph['stuck_load_runs_ge_60min']['count']}",
        f"Complete days     {cal['complete_days_1440']} of {cal['days_in_span']}   hours <30 valid min "
        f"{cal['hourly_preview']['hours_by_coverage']['<30_valid_minutes']}",
        "-" * 70,
        "Documented vs observed:",
    ]
    for c in r["documented_comparison"]:
        if c["item"] != "column names":
            L.append(f"  [{'OK ' if c['match'] else 'DIFF'}] {c['item']}: documented {c['documented']}, observed {c['observed']}")
    L += ["-" * 70, f"Findings requiring a decision: {len(r['findings'])} "
          f"({', '.join(f['id'] for f in r['findings'])})", "=" * 70]
    return "\n".join(L)


def report_md(r: dict, summary: str) -> str:
    i, f, t, m, v, ph, cal = (r[k] for k in ("integrity", "format", "time", "missing", "values", "physics", "calendar"))
    desc_rows = [{"column": c, **{k: x for k, x in d.items() if k in
                  ("unit", "count", "mean", "std", "min", "p1", "p25", "p50", "p75", "p99", "max", "skewness")}}
                 for c, d in r["describe"].items()]
    tok_rows = [{"column": c, "'?'": x["missing_token_counts"]["?"], "empty": x["missing_token_counts"][""],
                 "unparseable": x["unparseable_count"], "examples": x["unparseable_examples"],
                 "max decimals": x["max_decimals"]} for c, x in f["tokens"].items()]
    out_rows = [{"column": c, **x} for c, x in v["statistical_outliers"].items()]
    run_rows = [{"run length": k, "runs": n, "minutes": m["missing_runs"]["minutes_by_length"][k]}
                for k, n in m["missing_runs"]["by_length"].items()]
    month = m["missing_pct_by_month"]
    worst_months = sorted(month.items(), key=lambda kv: -kv[1])[:12]
    S = f"""# Dataset audit report

Generated automatically by `scripts/audit_dataset.py` v{SCRIPT_VERSION} on {r['meta']['run_utc']}
(Python {r['meta']['python']}, pandas {r['meta']['pandas']}, runtime {r['meta']['runtime_s']} s).
The audit only reads the file; it does not change any data.

**Dataset:** G. Hebrail, A. Berard, *Individual Household Electric Power Consumption*,
UCI Machine Learning Repository, 2006, DOI 10.24432/C58K54. Licence: CC BY 4.0.

## Summary
```
{summary}
```

## 1. File integrity
| item | value |
|---|---|
| input file | `{i['input_path']}` |
| input size | {i['input_size_bytes']:,} bytes |
| input SHA-256 | `{i['input_sha256']}` |
| data file | `{i['data_member']}` ({i['data_size_bytes']:,} bytes) |
| data SHA-256 | `{i['data_sha256']}` |
| zip members / test | {i.get('zip_members', '-')} / {i.get('zip_test', '-')} |
| expected SHA-256 | {i.get('expected_sha256_match', 'not given')} |

## 2. Structure and format
- Rows (excluding header): **{r['n_rows']:,}**; physical lines: {f['physical_lines']:,}
- Columns ({len(f['header'])}): {', '.join(f['header'])}
- Separator `{f['separator']}`, line endings {f['line_endings']}, UTF-8 decodable: {f['encoding_utf8_ok']}
- Unparseable timestamps: {f['unparseable_timestamps']} {f['unparseable_timestamp_examples'] or ''}

### Data types
| column | raw dtype (read as text) | parsed dtype |
|---|---|---|
""" + "".join(f"| {c} | {f['raw_dtypes'].get(c, '-')} | {f['parsed_dtypes'].get(c, f['parsed_dtypes'].get('timestamp') if c in ('Date', 'Time') else '-')} |\n"
               for c in f["header"]) + f"""
### Missing-value tokens and unparseable values
{md_table(tok_rows)}
## 3. Documented vs observed (UCI dataset page)
{md_table(r['documented_comparison'])}
## 4. Time axis
| item | value |
|---|---|
| first / last timestamp | {t['first']} / {t['last']} |
| span | {t['span_days']} days, {t['expected_minutes_in_span']:,} minutes |
| unique timestamps | {t['unique_timestamps']:,} |
| sorted | {t['is_sorted']} ({t['rows_out_of_order']} backward steps) |
| not on a whole minute | {t['timestamps_not_on_whole_minute']} |
| duplicate timestamp rows | {t['duplicate_timestamp_rows']} ({t['duplicate_timestamps_distinct']} distinct, {t['duplicate_timestamps_with_conflicting_values']} conflicting) |
| duplicate rows (all columns) | {f['duplicate_rows']} |
| gaps (absent rows) | {t['gaps_absent_rows']['count']} gaps, {t['gaps_absent_rows']['missing_minutes_total']:,} minutes |

Step sizes between consecutive timestamps: {t['step_distribution']}

Largest gaps (absent rows):
{md_table(t['gaps_absent_rows']['largest'])}
## 5. Missing values
- Rows with all measurements missing: **{m['rows_all_numeric_missing']:,}** ({m['rows_all_numeric_missing_pct']}%)
- Rows with some but not all measurements missing: {m['rows_partially_missing']}
- On a complete 1-minute grid, minutes without a load value (row absent or missing):
  **{m['grid_minutes_missing_target']:,} of {m['grid_minutes']:,}** ({m['grid_minutes_missing_target_pct']}%)

Per column:
{md_table([{'column': c, **x} for c, x in m['per_column'].items()])}
Missing runs by length (this decides the forward-fill limit in Step 2):
{md_table(run_rows)}
Longest missing runs:
{md_table(m['missing_runs']['longest'])}
Months with the highest share of missing minutes (%):
{md_table([{'month': k, 'missing %': x} for k, x in worst_months])}
## 6. Descriptive statistics
{md_table(desc_rows)}
## 7. Value checks
- Negative values: {v['negative_values']}
- Zero load (Global_active_power = 0): **{v['zero_load_rows']}** minutes
- Near-zero load (0 < load < {v['near_zero_load_rows']['threshold_kw']} kW): **{v['near_zero_load_rows']['count']}** minutes
- Smallest positive load: {v['min_positive_load_kw']} kW

### Statistical outliers (descriptive; load is right-skewed, so these are not errors by themselves)
{md_table(out_rows)}
Ten highest load minutes:
{md_table(v['top10_load'])}
## 8. Physical plausibility and consistency
| check | result |
|---|---|
| sub-meters > total active energy (1 Wh tolerance) | {ph['submeters_exceed_total_energy']['count']} rows ({ph['submeters_exceed_total_energy']['pct']}%), worst {ph['submeters_exceed_total_energy']['worst_wh']:.2f} Wh |
| unmetered energy (Wh/min): mean / min / max | {ph['unmetered_energy_wh_per_min']['mean']:.2f} / {ph['unmetered_energy_wh_per_min']['min']:.2f} / {ph['unmetered_energy_wh_per_min']['max']:.2f} |
| sqrt(P^2+Q^2) vs V*I differ > 15 % (rows with V*I > 0.5 kVA) | {ph['apparent_power_mismatch_gt_15pct']['count']} of {ph['apparent_power_mismatch_gt_15pct']['rows_with_S_over_0.5kVA']:,} ({ph['apparent_power_mismatch_gt_15pct']['pct']}%), median rel. diff {ph['apparent_power_mismatch_gt_15pct']['median_rel_diff']:.4f} |
| voltage < 207 V / > 253 V | {ph['voltage_outside_207_253V']['low']} / {ph['voltage_outside_207_253V']['high']} |
| identical consecutive load readings >= 60 min | {ph['stuck_load_runs_ge_60min']['count']} runs |

Longest runs of identical load readings:
{md_table(ph['stuck_load_runs_ge_60min']['longest'])}
## 9. Calendar coverage and hourly preview
- Days in span: {cal['days_in_span']}; complete days (1440 valid minutes): {cal['complete_days_1440']};
  partial days: {cal['partial_days']}; days without data: {cal['days_without_valid_data']}
- First day valid minutes: {cal['first_day_valid_minutes']}; last day: {cal['last_day_valid_minutes']}
- Rows per year: {cal['rows_per_year']}
- Hourly preview ({cal['hourly_preview']['note']}): {cal['hourly_preview']['hours_in_span']:,} hours;
  hours with fewer valid minutes than: {cal['hourly_preview']['hours_by_coverage']};
  hourly mean range {cal['hourly_preview']['hourly_mean_kw_min']:.3f}-{cal['hourly_preview']['hourly_mean_kw_max']:.3f} kW;
  hourly means below {r['config']['near_zero_kw']} kW: {cal['hourly_preview']['hours_with_mean_below_near_zero']};
  below 0.1 kW: {cal['hourly_preview']['hours_with_mean_below_0.1kw']}

## 10. Findings requiring a decision
The decision and justification columns are filled in during the Step 1 review.

| id | issue | evidence | affects | decision | justification |
|---|---|---|---|---|---|
""" + "".join(f"| {x['id']} | {x['issue']} | {x['evidence']} | {x['affects']} |  |  |\n" for x in r["findings"]) + f"""
## 11. Configuration
`{json.dumps(r['config'])}`
"""
    return S


# ---------------------------------------------------------------- main
def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("path", type=Path, help="household_power_consumption.zip or .txt")
    ap.add_argument("--out", type=Path, default=Path("reports/audit"))
    ap.add_argument("--near-zero-kw", type=float, default=0.05)
    ap.add_argument("--expected-sha256", default=None,
                    help="fail (exit 2) if the input file's SHA-256 differs")
    a = ap.parse_args()
    t0 = time.time()

    raw, integrity = open_input(a.path)
    if a.expected_sha256:
        integrity["expected_sha256_match"] = integrity["input_sha256"] == a.expected_sha256.lower()
    p, fmt = load(raw)
    del raw

    r = {"meta": {"script_version": SCRIPT_VERSION,
                  "run_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                  "python": platform.python_version(), "pandas": pd.__version__,
                  "numpy": np.__version__, "platform": platform.platform()},
         "config": {"near_zero_kw": a.near_zero_kw, "missing_tokens": sorted(MISSING_TOKENS),
                    "voltage_band_v": [207, 253], "submeter_tolerance_wh": 1.0,
                    "apparent_power_tolerance": 0.15, "stuck_run_min_minutes": 60},
         "documented": DOCUMENTED, "integrity": integrity, "n_rows": len(p), "format": fmt}
    r["time"] = check_time(p)
    r["missing"] = check_missing(p)
    r["describe"] = describe(p)
    r["values"] = check_values(p, a.near_zero_kw)
    r["physics"] = check_physics(p)
    r["calendar"] = check_calendar_and_hourly(p, a.near_zero_kw)
    r["documented_comparison"] = documented_comparison(integrity, fmt, r["time"], r["missing"], len(p))
    r["findings"] = findings(r)
    r["meta"]["runtime_s"] = round(time.time() - t0, 1)
    r = to_py(r)

    a.out.mkdir(parents=True, exist_ok=True)
    summary = summary_text(r)
    print(summary)
    (a.out / "audit_summary.txt").write_text(summary + "\n")
    (a.out / "audit_report.md").write_text(report_md(r, summary))
    (a.out / "audit_results.json").write_text(json.dumps(r, indent=2))
    (a.out / f"{a.path.name}.sha256").write_text(f"{integrity['input_sha256']}  {a.path.name}\n")
    print(f"\nWritten to {a.out}/: audit_summary.txt, audit_report.md, audit_results.json, {a.path.name}.sha256")
    if a.expected_sha256 and not integrity["expected_sha256_match"]:
        print("ERROR: SHA-256 does not match --expected-sha256", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
