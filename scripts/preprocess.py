"""Step 2: build the hourly load dataset from the raw UCI file.

    python scripts/preprocess.py
    python scripts/preprocess.py --input data/raw/household_power_consumption.zip \
        --audit-dir reports/audit --config config/preprocessing.json

Stages
  1. Input integrity: the input must match the Step 1 audit (SHA-256, rows,
     columns, chronological order, missing-value counts). Any failure stops
     the run (exit code 1) before anything is written to data/processed/.
  2. Treatments: the Step 1 decisions in config/preprocessing.json
     (F12 trim, F11 set to missing; F1 no filling; F8/F9/F10 keep values).
  3. Hourly aggregation: arithmetic mean of the valid minutes in each clock
     hour [h, h+1); an hour with fewer than 45 valid minutes is missing.
     Nothing is filled or interpolated, so no later reading reaches an
     earlier hour.
  4. Validation: grid, flags, energy balance, unchanged values, an
     independent recomputation from the raw text lines, and a CSV round-trip.
     Any failure gives exit code 2.

Outputs
  data/processed/hourly_load.csv (+ .sha256)
  reports/preprocessing/preprocessing_report.md
  reports/preprocessing/preprocessing_results.json
  reports/preprocessing/preprocessing_summary.txt
  reports/preprocessing/hand_check/*.txt   (raw source lines of selected hours)

Timestamp convention: `timestamp` is the START of the hour. The value for
hour h is known only at h + 1 h. Step 3 must respect this.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import platform
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from audit_dataset import NUMERIC, open_input, load, sha256_file, to_py  # noqa: E402

SCRIPT_VERSION = "1.0.0"
TARGET = "Global_active_power"
SUB = ["Sub_metering_1", "Sub_metering_2", "Sub_metering_3"]
COLUMNS = {
    "timestamp": "start of the clock hour, YYYY-MM-DD HH:MM, naive local clock without summer-time shift (O2)",
    "load_kw": "mean Global_active_power of the valid minutes in the hour (kW); empty if missing",
    "valid_minutes": "number of minutes in the hour with a valid load reading (0-60)",
    "treated_minutes": "number of minutes set to missing by a Step 1 treatment (F11)",
    "missing": "1 if the hour has fewer than the required valid minutes, else 0",
    "missing_reason": "empty if valid; no_data (0 valid minutes), low_coverage (1 to threshold-1), logger_freeze (hour touched by F11)",
    "sub_metering_1_wh": "mean Sub_metering_1 per minute over the valid minutes (Wh/min); empty if missing",
    "sub_metering_2_wh": "same for Sub_metering_2",
    "sub_metering_3_wh": "same for Sub_metering_3",
}


class StepFailure(Exception):
    def __init__(self, code: int, checks: list[dict]):
        self.code, self.checks = code, checks


# ----------------------------------------------------------------- utilities
def chk(cid: str, name: str, expected, observed, passed: bool | None = None) -> dict:
    ok = (expected == observed) if passed is None else bool(passed)
    return {"id": cid, "check": name, "expected": expected, "observed": observed, "passed": ok}


def stats(s: pd.Series) -> dict:
    x = s.dropna()
    return {"count": int(len(x)), "missing": int(s.isna().sum()), "mean": x.mean(), "std": x.std(),
            "min": x.min(), "p25": x.quantile(.25), "p50": x.median(), "p75": x.quantile(.75),
            "p99": x.quantile(.99), "max": x.max()}


def md_table(rows: list[dict], cols: list[str] | None = None) -> str:
    if not rows:
        return "_none_\n"
    cols = cols or list(rows[0].keys())
    f = lambda v: f"{v:.4f}" if isinstance(v, float) else ("" if v is None else str(v))
    return "\n".join(["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)] +
                     ["| " + " | ".join(f(r.get(c)) for c in cols) + " |" for r in rows]) + "\n"


def windows(cfg: dict):
    for w in cfg["set_missing_windows"]:
        yield pd.Timestamp(w["start"]), pd.Timestamp(w["end"]), w


# ------------------------------------------------------------ 1. integrity
def load_reference(audit_dir: Path, input_name: str) -> dict:
    res_file = audit_dir / "audit_results.json"
    sha_file = audit_dir / f"{input_name}.sha256"
    missing = [str(p) for p in (res_file, sha_file) if not p.exists()]
    if missing:
        raise StepFailure(1, [chk("I0", "Step 1 reference files present", "present", f"missing: {missing}", False)])
    a = json.loads(res_file.read_text())
    return {
        "source": {"audit_results": str(res_file), "sha256_file": str(sha_file),
                   "audit_run_utc": a["meta"]["run_utc"]},
        "sha256_file": sha_file.read_text().split()[0].lower(),
        "input_sha256": a["integrity"]["input_sha256"],
        "data_sha256": a["integrity"]["data_sha256"],
        "n_rows": a["n_rows"],
        "header": a["format"]["header"],
        "missing_per_column": {c: v["count"] for c, v in a["missing"]["per_column"].items()},
        "rows_all_missing": a["missing"]["rows_all_numeric_missing"],
        "rows_partially_missing": a["missing"]["rows_partially_missing"],
        "absent_minutes": a["time"]["gaps_absent_rows"]["missing_minutes_total"],
        "unparseable_values": sum(v["unparseable_count"] for v in a["format"]["tokens"].values()),
    }


def checksum_checks(info: dict, ref: dict) -> list[dict]:
    return [
        chk("I1", "Step 1 checksum file agrees with audit_results.json", ref["input_sha256"], ref["sha256_file"]),
        chk("I2", "input file SHA-256 equals Step 1", ref["sha256_file"], info["input_sha256"]),
        chk("I3", "data file SHA-256 equals Step 1", ref["data_sha256"], info["data_sha256"]),
    ]


def content_checks(p: pd.DataFrame, fmt: dict, ref: dict) -> list[dict]:
    t = p["timestamp"]
    step = t.diff().dropna()
    na = p[NUMERIC].isna()
    return [
        chk("I4", "row count", ref["n_rows"], len(p)),
        chk("I5", "column count", len(ref["header"]), len(fmt["header"])),
        chk("I6", "column names", ref["header"], fmt["header"]),
        chk("I7", "unparseable timestamps", 0, fmt["unparseable_timestamps"]),
        chk("I8", "unparseable values", ref["unparseable_values"],
            sum(v["unparseable_count"] for v in fmt["tokens"].values())),
        chk("I9", "chronological order (strictly increasing)", True,
            bool(t.is_monotonic_increasing and t.is_unique)),
        chk("I10", "absent minutes (non-1-minute steps)", ref["absent_minutes"],
            int((step / pd.Timedelta(minutes=1) - 1).clip(lower=0).sum())),
        chk("I11", "missing values per column", ref["missing_per_column"],
            {c: int(na[c].sum()) for c in NUMERIC}),
        chk("I12", "rows with all values missing", ref["rows_all_missing"], int(na.all(axis=1).sum())),
        chk("I13", "rows partially missing", ref["rows_partially_missing"],
            int((na.any(axis=1) & ~na.all(axis=1)).sum())),
    ]


# ----------------------------------------------------------- 2. treatments
def apply_treatments(p: pd.DataFrame, cfg: dict) -> tuple[pd.DataFrame, list[dict]]:
    log = []
    m = p.set_index("timestamp")[NUMERIC].copy()
    m["treated"] = False

    # F12 trim to whole days
    s, e = pd.Timestamp(cfg["trim"]["start"]), pd.Timestamp(cfg["trim"]["end"])
    before = m.index < s
    after = m.index > e
    log.append({"finding": "F12", "action": f"trim to {s:%Y-%m-%d %H:%M} .. {e:%Y-%m-%d %H:%M}",
                "rows_removed_start": int(before.sum()), "rows_removed_end": int(after.sum()),
                "valid_load_minutes_removed": int(m.loc[before | after, TARGET].notna().sum())})
    m = m.loc[(m.index >= s) & (m.index <= e)].copy()

    # F11 (and any further windows) set to missing
    for ws, we, w in windows(cfg):
        sel = (m.index >= ws) & (m.index <= we)
        vals = m.loc[sel, NUMERIC]
        log.append({"finding": w["finding"], "action": f"set to missing ({w['reason']}) {ws:%Y-%m-%d %H:%M} .. {we:%Y-%m-%d %H:%M}",
                    "minutes_in_window": int(sel.sum()),
                    "valid_minutes_set_missing": int(vals[TARGET].notna().sum()),
                    "distinct_values_before": {c: int(vals[c].nunique()) for c in NUMERIC}})
        m.loc[sel, NUMERIC] = np.nan
        m.loc[sel, "treated"] = True

    # Decisions that keep the data: record counts only (values are not changed)
    other = m[TARGET] * 1000 / 60 - m[SUB].sum(axis=1, min_count=3)
    log += [
        {"finding": "F1", "action": "no minute-level filling; missing minutes stay missing",
         "missing_load_minutes_after_trim_and_F11": int(m[TARGET].isna().sum())},
        {"finding": "F8", "action": "keep high load values (no capping)",
         "minutes_above_3.358_kw": int((m[TARGET] > 3.358).sum()), "max_kw": m[TARGET].max()},
        {"finding": "F9", "action": "keep sub-meter values; negative unmetered energy is clipped only when shares are computed (Step 7)",
         "rows_submeters_exceed_total_by_1wh": int((other < -1).sum())},
        {"finding": "F10", "action": "keep voltage values", "minutes_above_253_v": int((m["Voltage"] > 253).sum())},
    ]
    return m, log


# ---------------------------------------------------------- 3. aggregation
def aggregate(m: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    thr = cfg["min_valid_minutes_per_hour"]
    hour = m.index.floor("h")
    g = m.groupby(hour)
    h = pd.DataFrame({
        "source_minutes": g.size(),
        "valid_minutes": g[TARGET].count(),
        "treated_minutes": g["treated"].sum().astype(int),
        "load_kw": g[TARGET].mean(),
        **{f"sub_metering_{i}_wh": g[c].mean() for i, c in enumerate(SUB, 1)},
    })
    h.index.name = "timestamp"
    miss = h["valid_minutes"] < thr
    h.loc[miss, ["load_kw", "sub_metering_1_wh", "sub_metering_2_wh", "sub_metering_3_wh"]] = np.nan
    h["missing"] = miss.astype(int)
    reason = np.where(~miss, "", np.where(h["treated_minutes"] > 0, "logger_freeze",
                                          np.where(h["valid_minutes"] == 0, "no_data", "low_coverage")))
    h["missing_reason"] = reason
    return h


def to_csv_frame(h: pd.DataFrame) -> pd.DataFrame:
    out = h.reset_index()
    out["timestamp"] = out["timestamp"].dt.strftime("%Y-%m-%d %H:%M")
    return out[list(COLUMNS)]


# ----------------------------------------------------------- 4. validation
def independent_hour(lines: list[str], t0: pd.Timestamp, hour: pd.Timestamp, cfg: dict) -> dict:
    """Recompute one hour from the raw text lines with plain Python (no pandas
    grouping), applying the same treatments."""
    first = int((hour - t0) / pd.Timedelta(minutes=1))
    vals, stamps_ok = [], True
    for k in range(60):
        line = lines[1 + first + k]
        f = line.split(";")
        stamp = pd.Timestamp(datetime.strptime(f[0] + " " + f[1], "%d/%m/%Y %H:%M:%S"))
        stamps_ok &= stamp == hour + pd.Timedelta(minutes=k)
        if f[2].strip() in cfg["missing_tokens"]:
            continue
        if any(ws <= stamp <= we for ws, we, _ in windows(cfg)):
            continue
        vals.append(float(f[2]))
    thr = cfg["min_valid_minutes_per_hour"]
    return {"valid": len(vals), "mean": (sum(vals) / len(vals)) if len(vals) >= thr else None,
            "stamps_ok": bool(stamps_ok), "first_line": 1 + first + 1}  # 1-based line number in the file


def validate(h: pd.DataFrame, m: pd.DataFrame, p: pd.DataFrame, lines: list[str],
             csv_path: Path, cfg: dict) -> tuple[list[dict], list[dict]]:
    thr = cfg["min_valid_minutes_per_hour"]
    dec = cfg["csv_float_decimals"]
    s, e = pd.Timestamp(cfg["trim"]["start"]), pd.Timestamp(cfg["trim"]["end"])
    grid = pd.date_range(s, e.floor("h"), freq="h")
    v = [
        chk("V1", "hourly timestamps unique", True, bool(h.index.is_unique)),
        chk("V2", "hourly timestamps sorted", True, bool(h.index.is_monotonic_increasing)),
        chk("V3", "continuous hourly grid over trimmed period", True, bool(h.index.equals(grid))),
        chk("V4", "number of hours", len(grid), len(h)),
        chk("V5", "every hour built from 60 source minutes", True, bool((h["source_minutes"] == 60).all())),
        chk("V6", "missing flag <=> load empty <=> valid_minutes < threshold", True,
            bool(((h["missing"] == 1) == h["load_kw"].isna()).all()
                 and ((h["missing"] == 1) == (h["valid_minutes"] < thr)).all())),
    ]
    # V7: values outside treatment windows identical to the parsed source
    src = p.set_index("timestamp").loc[m.index, NUMERIC]
    keep = ~m["treated"]
    same = src[keep].equals(m.loc[keep, NUMERIC])
    v.append(chk("V7", "minute values unchanged outside treatment windows", True, bool(same)))
    exp_treated = sum(int(((m.index >= ws) & (m.index <= we)).sum()) for ws, we, _ in windows(cfg))
    v.append(chk("V8", "treated minutes are missing and match the window sizes", exp_treated,
                  int(m["treated"].sum()), int(m["treated"].sum()) == exp_treated
                  and bool(m.loc[m["treated"], NUMERIC].isna().all().all())))
    # V9: energy balance between minute data and hourly means (valid hours)
    valid_h = h.index[h["missing"] == 0]
    mm = m[m.index.floor("h").isin(valid_h)]
    e_min = float(mm[TARGET].sum())
    e_hour = float((h.loc[valid_h, "load_kw"] * h.loc[valid_h, "valid_minutes"]).sum())
    v.append(chk("V9", "energy balance: sum of valid minutes = sum(hourly mean x valid minutes)",
                 round(e_min, 3), round(e_hour, 3), abs(e_min - e_hour) <= 1e-6 * max(1.0, e_min)))
    vh = h.loc[valid_h, "load_kw"]
    v.append(chk("V10", "hourly values inside the minute range, none negative", True,
                 bool(vh.min() >= m[TARGET].min() and vh.max() <= m[TARGET].max() and vh.min() >= 0)))
    v.append(chk("V11", "timestamps are whole hours", True,
                 bool((h.index.minute == 0).all() and (h.index.second == 0).all())))

    # V12: independent recomputation from raw text
    rng = np.random.default_rng(cfg["random_seed"])
    n = min(cfg["validation_sample_hours"], len(h))
    sample = list(h.index[np.sort(rng.choice(len(h), n, replace=False))])
    sample += [x for x in select_hand_check(h, cfg).values() if x not in sample]
    t0 = p["timestamp"].iloc[0]
    diffs, flag_err, stamp_err, rows = [], 0, 0, []
    tol = 0.5 * 10 ** -dec + 1e-12
    for hr in sample:
        r = independent_hour(lines, t0, hr, cfg)
        mine = h.at[hr, "load_kw"]
        stamp_err += not r["stamps_ok"]
        flag_err += (r["valid"] != h.at[hr, "valid_minutes"]) or ((r["mean"] is None) != pd.isna(mine))
        if r["mean"] is not None and not pd.isna(mine):
            diffs.append(abs(round(r["mean"], dec) - round(mine, dec)))
        rows.append({"hour": hr, **r, "pipeline_mean": None if pd.isna(mine) else round(mine, dec)})
    v.append(chk("V12", f"independent recomputation of {len(sample)} hours from raw text lines",
                 "0 mismatches", f"{flag_err + stamp_err + sum(d > tol for d in diffs)} mismatches; "
                 f"max abs diff {max(diffs) if diffs else 0:.2e} kW",
                 flag_err == 0 and stamp_err == 0 and all(d <= tol for d in diffs)))

    # V13: CSV round trip
    back = pd.read_csv(csv_path, keep_default_na=False, na_values=[""])
    ref = to_csv_frame(h)
    same_shape = back.shape == ref.shape and list(back.columns) == list(ref.columns)
    max_d = float(np.nanmax(np.abs(back["load_kw"].to_numpy() - ref["load_kw"].to_numpy()))) if same_shape else np.inf
    same_na = same_shape and bool((back["load_kw"].isna() == ref["load_kw"].isna()).all())
    v.append(chk("V13", "CSV round trip (shape, columns, missing cells, values to rounding)", True,
                 bool(same_shape and same_na and max_d <= tol)))
    return v, rows


# ------------------------------------------------------------- reporting
def select_hand_check(h: pd.DataFrame, cfg: dict) -> dict:
    thr = cfg["min_valid_minutes_per_hour"]
    sel = {"first hour": h.index[0]}
    part = h.index[(h["valid_minutes"] >= thr) & (h["valid_minutes"] < 60)]
    if len(part):
        sel["valid hour with some minutes missing"] = part[0]
    low = h.index[h["missing_reason"] == "low_coverage"]
    if len(low):
        sel["hour below the coverage threshold"] = low[0]
    for ws, we, w in windows(cfg):
        mid = (ws + (we - ws) / 2).floor("h")
        if mid in h.index:
            sel[f"{w['finding']} {w['reason']} hour"] = mid
    sel["highest hourly load"] = h["load_kw"].idxmax()
    full = h.index[h["valid_minutes"] == 60]
    sel["random complete hour (seeded)"] = full[np.random.default_rng(cfg["random_seed"]).integers(len(full))]
    unique = {}
    for label, hr in sel.items():  # one case per hour
        if hr not in unique.values():
            unique[label] = hr
    return unique


def write_hand_check(h: pd.DataFrame, lines: list[str], t0, cfg: dict, out: Path) -> list[dict]:
    out.mkdir(parents=True, exist_ok=True)
    for f in out.glob("*.txt"):
        f.unlink()
    rows = []
    for label, hr in select_hand_check(h, cfg).items():
        r = independent_hour(lines, t0, hr, cfg)
        first = int((hr - t0) / pd.Timedelta(minutes=1))
        name = f"{hr:%Y%m%d_%H00}.txt"
        val = h.at[hr, "load_kw"]
        body = [f"# Hand check: {label}",
                f"# hour {hr:%Y-%m-%d %H:%M} .. {hr + pd.Timedelta(minutes=59):%H:%M}",
                f"# source: household_power_consumption.txt, lines {first + 2}-{first + 61} (line 1 = header)",
                f"# rule: mean of valid Global_active_power (3rd field) if >= {cfg['min_valid_minutes_per_hour']} valid minutes;",
                "#       '?' or empty = missing; minutes inside a set-missing window (F11) are excluded",
                f"# pipeline: load_kw = {'' if pd.isna(val) else f'{val:.6f}'}  valid_minutes = {h.at[hr, 'valid_minutes']}"
                f"  missing_reason = {h.at[hr, 'missing_reason'] or '-'}",
                "#"] + [lines[1 + first + k].rstrip("\r") for k in range(60)]
        (out / name).write_text("\n".join(body) + "\n")
        rows.append({"case": label, "hour": f"{hr:%Y-%m-%d %H:%M}", "file": f"hand_check/{name}",
                     "valid_minutes": int(h.at[hr, "valid_minutes"]),
                     "load_kw": None if pd.isna(val) else round(float(val), 6),
                     "independent": None if r["mean"] is None else round(r["mean"], 6),
                     "missing_reason": h.at[hr, "missing_reason"] or "-"})
    return rows


def coverage(h: pd.DataFrame, cfg: dict) -> dict:
    thr = cfg["min_valid_minutes_per_hour"]
    vm = h["valid_minutes"]
    bins = {"60": int((vm == 60).sum()), f"{thr}-59": int(((vm >= thr) & (vm < 60)).sum()),
            f"1-{thr - 1}": int(((vm >= 1) & (vm < thr)).sum()), "0": int((vm == 0).sum())}
    miss = h["missing"].to_numpy().astype(bool)
    pad = np.concatenate([[False], miss, [False]])
    d = np.diff(pad.astype(np.int8))
    starts, ends = np.where(d == 1)[0], np.where(d == -1)[0]
    lengths = ends - starts
    edges = [(1, 1), (2, 2), (3, 6), (7, 24), (25, 168), (169, 10 ** 9)]
    labels = ["1 h", "2 h", "3-6 h", "7-24 h", "25-168 h", "> 168 h"]
    run_dist = {lab: {"runs": int(((lengths >= a) & (lengths <= b)).sum()),
                      "hours": int(lengths[(lengths >= a) & (lengths <= b)].sum())}
                for lab, (a, b) in zip(labels, edges)}
    longest = [{"start": f"{h.index[a]:%Y-%m-%d %H:%M}", "end": f"{h.index[b - 1]:%Y-%m-%d %H:%M}",
                "hours": int(b - a), "reason": ", ".join(sorted(set(h["missing_reason"].iloc[a:b])))}
               for a, b in sorted(zip(starts, ends), key=lambda x: x[0] - x[1])[:10]]
    by_month = h.groupby(h.index.to_period("M"))["missing"].sum()
    return {
        "hours_total": int(len(h)), "hours_valid": int((h["missing"] == 0).sum()),
        "hours_missing": int(h["missing"].sum()),
        "hours_missing_pct": round(100 * h["missing"].mean(), 4),
        "missing_by_reason": {k: int(v) for k, v in h.loc[h["missing"] == 1, "missing_reason"].value_counts().items()},
        "hours_by_valid_minutes": bins,
        "missing_runs": {"count": int(len(lengths)), "by_length": run_dist, "longest": longest,
                         "runs_fillable_in_input_window_le_2h": int((lengths <= 2).sum())},
        "missing_hours_by_month": {str(k): int(x) for k, x in by_month[by_month > 0].items()},
        "missing_hours_by_year": {str(k): int(x) for k, x in h.groupby(h.index.year)["missing"].sum().items()},
    }


def summary_text(r: dict) -> str:
    c, o = r["coverage"], r["output"]
    t = {x["finding"]: x for x in r["treatments"]}
    L = ["=" * 72, f"PREPROCESSING  {r['meta']['run_utc']}  (script {SCRIPT_VERSION}, config {r['config']['version']})", "=" * 72,
         f"Input integrity   {sum(x['passed'] for x in r['integrity_checks'])}/{len(r['integrity_checks'])} checks passed",
         f"F12 trim          removed {t['F12']['rows_removed_start']} + {t['F12']['rows_removed_end']} rows",
         f"F11 freeze        {t['F11']['valid_minutes_set_missing']} minutes set to missing" if "F11" in t else "",
         f"Minutes kept      {r['minute_rows_after_treatment']:,}  (missing load {t['F1']['missing_load_minutes_after_trim_and_F11']:,})",
         f"Hours             {c['hours_total']:,}  valid {c['hours_valid']:,}  missing {c['hours_missing']} ({c['hours_missing_pct']}%)",
         f"Missing reasons   {c['missing_by_reason']}",
         f"Missing runs      {c['missing_runs']['count']}  (<= 2 h: {c['missing_runs']['runs_fillable_in_input_window_le_2h']}); longest "
         f"{c['missing_runs']['longest'][0]['hours'] if c['missing_runs']['longest'] else 0} h",
         f"Hourly load kW    mean {r['statistics']['hourly_after']['mean']:.3f}  min {r['statistics']['hourly_after']['min']:.3f}  "
         f"max {r['statistics']['hourly_after']['max']:.3f}",
         f"Validation        {sum(x['passed'] for x in r['validation_checks'])}/{len(r['validation_checks'])} checks passed",
         f"Output            {o['csv']}  ({o['rows']:,} rows, {o['bytes']:,} bytes)",
         f"SHA-256           {o['sha256']}", "=" * 72]
    return "\n".join(x for x in L if x)


def report_md(r: dict, summary: str) -> str:
    st = r["statistics"]
    stat_rows = [{"stage": k, **v} for k, v in st.items()]
    c = r["coverage"]
    S = f"""# Preprocessing report (Step 2)

Generated by `scripts/preprocess.py` v{SCRIPT_VERSION} with `config/preprocessing.json` v{r['config']['version']}
on {r['meta']['run_utc']} (Python {r['meta']['python']}, pandas {r['meta']['pandas']}, numpy {r['meta']['numpy']},
runtime {r['meta']['runtime_s']} s). Decisions: `{r['config']['decisions_document']}`.

## Summary
```
{summary}
```

## 1. Input integrity (against Step 1)
Step 1 reference: `{r['reference']['source']['audit_results']}` (audit run {r['reference']['source']['audit_run_utc']}).
The run stops at the first failed group: checksums are checked before the file is parsed.

{md_table(r['integrity_checks'])}
## 2. Applied treatment decisions
{md_table([{'finding': x['finding'], 'action': x['action'], 'details': {k: v for k, v in x.items() if k not in ('finding', 'action')}} for x in r['treatments']])}
Hourly rule: arithmetic mean of the valid `Global_active_power` minutes in each clock hour [h, h+1).
An hour with fewer than **{r['config']['min_valid_minutes_per_hour']}** valid minutes is missing (empty `load_kw`).
No value is filled, interpolated or back-filled; filling for model inputs (max 2 h, forward only)
happens in Step 3 and never changes this file.

## 3. Before-and-after statistics (Global_active_power, kW)
{md_table(stat_rows)}
- *minute_raw*: the complete source file. *minute_after*: after trimming (F12) and F11.
- *hourly_after*: valid hours of `hourly_load.csv`. Hourly means are smoother, so their std, min and max are narrower.

## 4. Missing-data coverage
- Hours: **{c['hours_total']:,}**; valid **{c['hours_valid']:,}**; missing **{c['hours_missing']}** ({c['hours_missing_pct']}%)
- Missing by reason: {c['missing_by_reason']}
- Hours by number of valid minutes: {c['hours_by_valid_minutes']}

Missing-hour runs (decides how often the 2-hour input fill of Step 3 applies):
{md_table([{'run length': k, **v} for k, v in c['missing_runs']['by_length'].items()])}
Longest missing runs:
{md_table(c['missing_runs']['longest'])}
Missing hours by month: {c['missing_hours_by_month']}

Missing hours by year: {c['missing_hours_by_year']}

## 5. Validation evidence
{md_table(r['validation_checks'])}
### Hand-check hours
Each file in `hand_check/` contains the exact 60 source lines of one hour. To check by hand,
average the third field of the valid lines and compare with `load_kw`.
{md_table(r['hand_check'])}
## 6. Output
| item | value |
|---|---|
| file | `{r['output']['csv']}` |
| rows x columns | {r['output']['rows']:,} x {len(COLUMNS)} |
| size | {r['output']['bytes']:,} bytes |
| SHA-256 | `{r['output']['sha256']}` |
| period | {r['output']['first']} .. {r['output']['last']} |
| float format | {r['config']['csv_float_decimals']} decimals, LF line endings, empty cell = missing |

### Data dictionary
{md_table([{'column': k, 'description': v} for k, v in COLUMNS.items()])}
**Timestamp convention:** `timestamp` is the start of the hour; the value for hour *h* is known
only at *h* + 1 h. A forecast issued at time *t* may use hours with `timestamp` <= *t* - 1 h.

## 7. Reproducibility
```
python scripts/preprocess.py
sha256sum -c data/processed/hourly_load.csv.sha256
```
Same input, config and script version produce a byte-identical CSV (tested in
`tests/test_preprocess.py`).
"""
    return S


# ------------------------------------------------------------------- main
def run(args) -> int:
    t_start = time.time()
    cfg = json.loads(args.config.read_text())
    args.report_dir.mkdir(parents=True, exist_ok=True)
    meta = {"script_version": SCRIPT_VERSION, "run_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "python": platform.python_version(), "pandas": pd.__version__, "numpy": np.__version__,
            "platform": platform.platform(), "input": str(args.input), "config_file": str(args.config),
            "config_sha256": sha256_file(args.config)}
    checks: list[dict] = []
    try:
        ref = load_reference(args.audit_dir, args.input.name)
        raw, info = open_input(args.input)
        checks += checksum_checks(info, ref)
        if not all(c["passed"] for c in checks):
            raise StepFailure(1, checks)
        p, fmt = load(raw)
        lines = raw.decode("utf-8").splitlines()
        del raw
        checks += content_checks(p, fmt, ref)
        if not all(c["passed"] for c in checks):
            raise StepFailure(1, checks)

        m, tlog = apply_treatments(p, cfg)
        h = aggregate(m, cfg)
        args.out_csv.parent.mkdir(parents=True, exist_ok=True)
        tmp = args.out_csv.with_suffix(".csv.tmp")
        to_csv_frame(h).to_csv(tmp, index=False, float_format=f"%.{cfg['csv_float_decimals']}f", lineterminator="\n")
        vchecks, _ = validate(h, m, p, lines, tmp, cfg)
        if not all(c["passed"] for c in vchecks):
            tmp.unlink()
            raise StepFailure(2, checks + vchecks)
        tmp.replace(args.out_csv)
        digest = sha256_file(args.out_csv)
        Path(str(args.out_csv) + ".sha256").write_text(f"{digest}  {args.out_csv.name}\n")

        hand = write_hand_check(h, lines, p["timestamp"].iloc[0], cfg, args.report_dir / "hand_check")
        valid = h["missing"] == 0
        r = {"meta": meta, "config": cfg, "reference": ref, "input_integrity": info,
             "integrity_checks": checks, "treatments": tlog,
             "minute_rows_after_treatment": int(len(m)),
             "statistics": {"minute_raw": stats(p[TARGET]), "minute_after": stats(m[TARGET]),
                            "hourly_after": stats(h.loc[valid, "load_kw"])},
             "coverage": coverage(h, cfg), "validation_checks": vchecks, "hand_check": hand,
             "columns": COLUMNS,
             "output": {"csv": str(args.out_csv), "rows": int(len(h)), "bytes": args.out_csv.stat().st_size,
                        "sha256": digest, "first": f"{h.index[0]:%Y-%m-%d %H:%M}", "last": f"{h.index[-1]:%Y-%m-%d %H:%M}"}}
        meta["runtime_s"] = round(time.time() - t_start, 1)
        r = to_py(r)
        summary = summary_text(r)
        print(summary)
        (args.report_dir / "preprocessing_summary.txt").write_text(summary + "\n")
        (args.report_dir / "preprocessing_results.json").write_text(json.dumps(r, indent=2))
        (args.report_dir / "preprocessing_report.md").write_text(report_md(r, summary))
        print(f"\nWritten: {args.out_csv} (+ .sha256), {args.report_dir}/preprocessing_report.md, "
              "preprocessing_results.json, preprocessing_summary.txt, hand_check/")
        return 0
    except StepFailure as f:
        fail = to_py({"meta": meta, "status": "FAILED", "exit_code": f.code,
                      "stage": "input integrity" if f.code == 1 else "validation", "checks": f.checks})
        (args.report_dir / "preprocessing_failure.json").write_text(json.dumps(fail, indent=2))
        print(f"PREPROCESSING STOPPED ({fail['stage']} failed). Nothing was written to {args.out_csv.parent}/.",
              file=sys.stderr)
        for c in f.checks:
            if not c["passed"]:
                print(f"  [FAIL] {c['id']} {c['check']}: expected {c['expected']}, observed {c['observed']}", file=sys.stderr)
        return f.code


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--input", type=Path, default=Path("data/raw/household_power_consumption.zip"))
    ap.add_argument("--audit-dir", type=Path, default=Path("reports/audit"))
    ap.add_argument("--config", type=Path, default=Path("config/preprocessing.json"))
    ap.add_argument("--out-csv", type=Path, default=Path("data/processed/hourly_load.csv"))
    ap.add_argument("--report-dir", type=Path, default=Path("reports/preprocessing"))
    return run(ap.parse_args())


if __name__ == "__main__":
    sys.exit(main())
