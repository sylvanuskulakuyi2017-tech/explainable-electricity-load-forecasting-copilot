"""Step 3: chronological split, features, sample windows, scaler and leakage tests.

    python scripts/build_dataset.py
    python scripts/build_dataset.py --save-arrays     # also cache arrays in data/interim/

Input: data/processed/hourly_load.csv from Step 2. Its SHA-256 must match the
Step 2 checksum file and preprocessing_results.json, otherwise the run stops
(exit 1). A failed leakage check also stops the run (exit 2), and in both
cases nothing is written to data/features/.

Outputs
  data/features/hourly_features.csv   per hour: split, load, causal input fill, calendar features
  data/features/samples.csv           one row per usable forecast issue time (sample index)
  data/features/scaler.json           z-score parameters (train split only)
  data/features/split_manifest.json   exact split boundaries, counts and checksums
  data/features/*.sha256
  reports/dataset/dataset_report.md, dataset_results.json, dataset_summary.txt
Model arrays are rebuilt from these files with loadcast.dataset.arrays_for_split()
(Step 5), so the large arrays do not need to be committed.
"""
from __future__ import annotations

import argparse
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

SCRIPT_VERSION = "1.0.0"


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def jsonable(o):
    if isinstance(o, dict):
        return {str(k): jsonable(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [jsonable(v) for v in o]
    if isinstance(o, (pd.Timestamp, datetime)):
        return o.strftime("%Y-%m-%d %H:%M")
    if isinstance(o, np.integer):
        return int(o)
    if isinstance(o, (np.floating, float)):
        return None if np.isnan(o) else round(float(o), 6)
    if isinstance(o, np.bool_):
        return bool(o)
    return o


def md_table(rows: list[dict]) -> str:
    if not rows:
        return "_none_\n"
    cols = list(rows[0])
    f = lambda v: f"{v:.4f}" if isinstance(v, float) else str(v)
    return "\n".join(["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)] +
                     ["| " + " | ".join(f(r[c]) for c in cols) + " |" for r in rows]) + "\n"


class Stop(Exception):
    def __init__(self, code, checks):
        self.code, self.checks = code, checks


# ------------------------------------------------------------- integrity
def integrity(hourly_path: Path, prep_results: Path) -> tuple[list[dict], pd.DataFrame]:
    c = []
    sha_file = Path(str(hourly_path) + ".sha256")
    for p in (hourly_path, sha_file, prep_results):
        if not p.exists():
            raise Stop(1, [{"id": "D0", "check": f"{p} exists", "passed": False, "detail": "missing"}])
    actual = sha256(hourly_path)
    expected = sha_file.read_text().split()[0]
    prep = json.loads(prep_results.read_text())
    c.append({"id": "D1", "check": "hourly_load.csv SHA-256 equals its Step 2 .sha256 file",
              "passed": actual == expected, "detail": actual})
    c.append({"id": "D2", "check": "SHA-256 equals preprocessing_results.json",
              "passed": actual == prep["output"]["sha256"], "detail": prep["output"]["sha256"]})
    if not all(x["passed"] for x in c):
        raise Stop(1, c)
    h = ds.read_hourly(hourly_path)
    grid = pd.date_range(h.index[0], h.index[-1], freq="h")
    c += [
        {"id": "D3", "check": "row count equals Step 2", "passed": len(h) == prep["output"]["rows"],
         "detail": f"{len(h)} rows"},
        {"id": "D4", "check": "required columns present", "passed": {"load_kw", "missing"} <= set(h.columns),
         "detail": list(h.columns)},
        {"id": "D5", "check": "continuous hourly grid, sorted, unique", "passed": bool(h.index.equals(grid)),
         "detail": f"{h.index[0]} .. {h.index[-1]}"},
        {"id": "D6", "check": "missing flag consistent with empty load_kw",
         "passed": bool(((h["missing"] == 1) == h["load_kw"].isna()).all()),
         "detail": f"{int(h['missing'].sum())} missing hours"},
    ]
    if not all(x["passed"] for x in c):
        raise Stop(1, c)
    return c, h


# --------------------------------------------------------------- summaries
def split_stats(ft: pd.DataFrame, samples: pd.DataFrame, splits: dict, arrays: dict) -> list[dict]:
    rows = []
    for k, s in splits.items():
        part = ft[ft["split"] == k]
        x = part["load_kw"].dropna()
        sk = samples[samples["split"] == k]
        rows.append({
            "split": k, "start": s["start"].strftime("%Y-%m-%d %H:%M"), "end": s["end"].strftime("%Y-%m-%d %H:%M"),
            "days": s["days"], "hours": s["hours"], "missing_hours": int(part["missing"].sum()),
            "filled_hours": int(part["input_filled"].sum()),
            "load_mean_kw": float(x.mean()), "load_std_kw": float(x.std()),
            "load_min_kw": float(x.min()), "load_max_kw": float(x.max()),
            "samples": int(len(sk)), "daily_00h_samples": int(sk["daily_issue"].sum()),
            "samples_with_filled_inputs": int((sk["n_filled_inputs"] > 0).sum()),
            "X_seq_shape": str(arrays[k]["X_seq"].shape), "X_fut_shape": str(arrays[k]["X_fut"].shape),
            "X_ctx_shape": str(arrays[k]["X_ctx"].shape), "y_shape": str(arrays[k]["y_z"].shape),
        })
    return rows


def months_by_split(ft: pd.DataFrame) -> dict:
    out = {}
    for k in ds.SPLITS:
        p = ft[ft["split"] == k]
        m = p.index.month.value_counts().sort_index()
        out[k] = {int(a): int(b // 24) for a, b in m.items()}  # days per calendar month
    return out


def summary_text(r: dict) -> str:
    L = ["=" * 74, f"DATASET BUILD  {r['meta']['run_utc']}  (script {SCRIPT_VERSION}, config {r['config']['version']})",
         "=" * 74,
         f"Input             {r['input']['file']}  SHA-256 {r['input']['sha256'][:16]}..  ({sum(c['passed'] for c in r['integrity_checks'])}/{len(r['integrity_checks'])} checks)",
         f"Window            {r['config']['window']['input_hours']} h input -> {r['config']['window']['horizon_hours']} h direct multi-output, stride {r['config']['window']['issue_stride_hours']} h"]
    for s in r["splits"]:
        L.append(f"{s['split']:<6} {s['start'][:10]} .. {s['end'][:10]}  {s['days']:>4} d  missing {s['missing_hours']:>3} h  "
                 f"samples {s['samples']:>6,}  (00:00 issues {s['daily_00h_samples']})  mean {s['load_mean_kw']:.3f} kW")
    sc = r["scaler"]
    L += [f"Scaler            mean {sc['mean']:.6f}  std {sc['std']:.6f}  ({sc['n_hours']:,} train hours, fit end {sc['fit_end']})",
          f"Dropped issues    {r['sample_info']['dropped']:,} of {r['sample_info']['candidate_issue_times']:,}  {r['sample_info']['dropped_by_reason_not_exclusive']}",
          f"Leakage checks    {sum(c['passed'] for c in r['leakage_checks'])}/{len(r['leakage_checks'])} passed",
          "=" * 74]
    return "\n".join(L)


def report_md(r: dict, summary: str) -> str:
    feat = [{"feature": k, "definition": v} for k, v in ds.FEATURE_DEFINITIONS.items()]
    lk = [{"id": c["id"], "check": c["check"], "passed": c["passed"], "detail": c["detail"]} for c in r["leakage_checks"]]
    month_rows = [{"split": k, **{f"m{m:02d}": v.get(str(m), 0) for m in range(1, 13)}} for k, v in r["days_per_month"].items()]
    return f"""# Dataset report (Step 3)

Generated by `scripts/build_dataset.py` v{SCRIPT_VERSION} with `config/dataset.json` v{r['config']['version']}
on {r['meta']['run_utc']} (Python {r['meta']['python']}, pandas {r['meta']['pandas']}, numpy {r['meta']['numpy']}, runtime {r['meta']['runtime_s']} s).

## Summary
```
{summary}
```

## 1. Configuration
| parameter | value |
|---|---|
| target | `{r['config']['target']}` (kW, hourly mean) |
| sampling frequency | {r['config']['frequency']} |
| split | {r['config']['split']['method']}; train/val/test = {r['config']['split']['fractions']}; shuffle = {r['config']['split']['shuffle']} |
| sample assignment | {r['config']['split']['sample_assignment']} |
| input window | {r['config']['window']['input_hours']} h (t-168 h .. t-1 h) |
| horizon | {r['config']['window']['horizon_hours']} h (t .. t+23 h), {r['config']['window']['strategy']} |
| issue times | every {r['config']['window']['issue_stride_hours']} h; daily 00:00 issues flagged for evaluation |
| missing inputs | {r['config']['missing']['input_fill_method']}, gaps up to {r['config']['missing']['max_input_fill_hours']} h; longer gap = window skipped |
| missing targets | imputation {r['config']['missing']['target_imputation']}; any missing target hour = window skipped |
| normalisation | {r['config']['normalization']['method']}, fitted on {r['config']['normalization']['fit_on']} |

## 2. Input integrity (against Step 2)
{md_table(r['integrity_checks'])}
## 3. Split manifest
{md_table([{k: s[k] for k in ('split', 'start', 'end', 'days', 'hours', 'missing_hours', 'filled_hours')} for s in r['splits']])}
Inputs of the first validation and test samples come from the end of the previous split. These are
past observations available at issue time; only target hours are restricted to one split.

### Calendar coverage (days per month in each split)
{md_table(month_rows)}
The test split covers late April to November only (no winter), while training covers every month.
This seasonal difference must be considered when interpreting test errors.

## 4. Samples
Candidate issue times: {r['sample_info']['candidate_issue_times']:,}; kept {r['sample_info']['kept']:,};
dropped {r['sample_info']['dropped']:,}. Drop reasons (a sample can have several):
{r['sample_info']['dropped_by_reason_not_exclusive']}

{md_table([{k: s[k] for k in ('split', 'samples', 'daily_00h_samples', 'samples_with_filled_inputs', 'X_seq_shape', 'X_fut_shape', 'X_ctx_shape', 'y_shape')} for s in r['splits']])}
## 5. Target statistics by split (observed hours, kW)
{md_table([{k: s[k] for k in ('split', 'load_mean_kw', 'load_std_kw', 'load_min_kw', 'load_max_kw')} for s in r['splits']])}
## 6. Fitted preprocessing parameters
```json
{json.dumps(r['scaler'], indent=2)}
```

## 7. Feature definitions
Model inputs per sample: `X_seq` {ds.SEQ_FEATURES}, `X_fut` {ds.FUT_FEATURES}, `X_ctx` {ds.CTX_FEATURES}.
{md_table(feat)}
## 8. Leakage tests
{md_table(lk)}
## 9. Outputs
{md_table([{'file': k, 'sha256': v} for k, v in r['outputs'].items()])}
Rebuild the model arrays (Steps 5-7 do exactly this):
```python
from loadcast import dataset as ds
cfg = ds.load_config("config/dataset.json")
ft, samples, scaler = ds.load_built("data/features")
train = ds.arrays_for_split(ft, samples, "train", scaler, cfg)          # all hourly issue times
val_daily = ds.arrays_for_split(ft, samples, "val", scaler, cfg, daily_only=True)  # 00:00 issues
```
"""


# -------------------------------------------------------------------- main
def run(a) -> int:
    t0 = time.time()
    cfg = ds.load_config(a.config)
    a.report_dir.mkdir(parents=True, exist_ok=True)
    meta = {"script_version": SCRIPT_VERSION, "run_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "python": platform.python_version(), "pandas": pd.__version__, "numpy": np.__version__,
            "config_sha256": sha256(a.config)}
    try:
        checks, hourly = integrity(a.hourly, a.prep_results)
        splits = ds.compute_splits(hourly.index, cfg)
        ft = ds.build_feature_table(hourly, cfg, splits)
        scaler = ds.fit_scaler(ft, splits)
        samples, info = ds.build_samples(ft, cfg)
        lk = ds.leakage_checks(ft, samples, scaler, splits, cfg)
        if not all(c["passed"] for c in lk):
            raise Stop(2, checks + lk)
        mem = {k: ds.arrays_for_split(ft, samples, k, scaler, cfg) for k in ds.SPLITS}

        out = a.out_dir.parent / f".{a.out_dir.name}.tmp"   # moved into place only after all checks pass
        if out.exists():
            shutil.rmtree(out)
        out.mkdir(parents=True)
        dec = cfg["csv_float_decimals"]
        f_csv = ft.copy()
        f_csv["fill_source_time"] = pd.to_datetime(f_csv["fill_source_time"]).dt.strftime("%Y-%m-%d %H:%M")
        f_csv.index = f_csv.index.strftime("%Y-%m-%d %H:%M")
        f_csv.index.name = "timestamp"
        f_csv.to_csv(out / "hourly_features.csv", float_format=f"%.{dec}f", lineterminator="\n")
        s_csv = samples.copy()
        for c in ("issue_time", "input_start", "input_end", "target_start", "target_end"):
            s_csv[c] = s_csv[c].dt.strftime("%Y-%m-%d %H:%M")
        s_csv.to_csv(out / "samples.csv", index=False, lineterminator="\n")
        (out / "scaler.json").write_text(json.dumps(scaler, indent=2) + "\n")
        outputs = {}
        for name in ("hourly_features.csv", "samples.csv", "scaler.json"):
            outputs[f"data/features/{name}"] = sha256(out / name)
            (out / f"{name}.sha256").write_text(f"{outputs[f'data/features/{name}']}  {name}\n")
        stats = split_stats(ft, samples, splits, mem)
        manifest = {"script_version": SCRIPT_VERSION, "config_version": cfg["version"],
                    "config_sha256": meta["config_sha256"],
                    "input": {"file": str(a.hourly), "sha256": checks[0]["detail"]},
                    "splits": {k: {"start": s["start"], "end": s["end"], "days": s["days"], "hours": s["hours"]}
                               for k, s in splits.items()},
                    "samples": {s["split"]: {"all": s["samples"], "daily_00h": s["daily_00h_samples"]} for s in stats},
                    "window": cfg["window"], "outputs": outputs}
        (out / "split_manifest.json").write_text(json.dumps(jsonable(manifest), indent=2) + "\n")
        outputs["data/features/split_manifest.json"] = sha256(out / "split_manifest.json")

        # the committed CSV files must give the same arrays as the in-memory build
        ft_r, samples_r, scaler_r = ds.load_built(out)
        arrays = {k: ds.arrays_for_split(ft_r, samples_r, k, scaler_r, cfg) for k in ds.SPLITS}
        diff = max(float(np.max(np.abs(arrays[k][x] - mem[k][x]))) for k in ds.SPLITS
                   for x in ("X_seq", "X_fut", "X_ctx", "y_z") if len(mem[k][x]))
        lk.append({"id": "L10", "check": "arrays rebuilt from the written CSV files equal the in-memory arrays (CSV rounding)",
                   "passed": diff <= 1e-5 and samples_r["row"].equals(samples["row"]), "detail": f"max abs diff {diff:.2e}"})
        if not lk[-1]["passed"]:
            shutil.rmtree(out)
            raise Stop(2, checks + lk)

        if a.out_dir.exists():
            shutil.rmtree(a.out_dir)
        out.rename(a.out_dir)
        out = a.out_dir

        if a.save_arrays:
            inter = ROOT / "data" / "interim" if a.out_dir == Path("data/features") else a.out_dir / "interim"
            inter.mkdir(parents=True, exist_ok=True)
            for k, arr in arrays.items():
                np.savez_compressed(inter / f"arrays_{k}.npz", **{x: v for x, v in arr.items() if x != "issue_time"},
                                    issue_time=arr["issue_time"].astype("datetime64[m]").astype(str))

        meta["runtime_s"] = round(time.time() - t0, 1)
        r = jsonable({"meta": meta, "config": cfg, "input": manifest["input"], "integrity_checks": checks,
                      "splits": stats, "days_per_month": months_by_split(ft), "scaler": scaler,
                      "sample_info": info, "leakage_checks": lk, "feature_definitions": ds.FEATURE_DEFINITIONS,
                      "features": {"X_seq": ds.SEQ_FEATURES, "X_fut": ds.FUT_FEATURES, "X_ctx": ds.CTX_FEATURES},
                      "outputs": outputs})
        summary = summary_text(r)
        print(summary)
        (a.report_dir / "dataset_summary.txt").write_text(summary + "\n")
        (a.report_dir / "dataset_results.json").write_text(json.dumps(r, indent=2))
        (a.report_dir / "dataset_report.md").write_text(report_md(r, summary))
        print(f"\nWritten: {out}/ (hourly_features.csv, samples.csv, scaler.json, split_manifest.json, .sha256), "
              f"{a.report_dir}/dataset_report.md, dataset_results.json, dataset_summary.txt")
        return 0
    except Stop as s:
        fail = jsonable({"meta": meta, "status": "FAILED", "exit_code": s.code,
                         "stage": "input integrity" if s.code == 1 else "leakage checks", "checks": s.checks})
        (a.report_dir / "dataset_failure.json").write_text(json.dumps(fail, indent=2, default=str))
        print(f"DATASET BUILD STOPPED ({fail['stage']} failed). Nothing was written to {a.out_dir}/.", file=sys.stderr)
        for c in s.checks:
            if not c["passed"]:
                print(f"  [FAIL] {c['id']} {c['check']}: {c.get('detail', '')}", file=sys.stderr)
        return s.code


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--hourly", type=Path, default=Path("data/processed/hourly_load.csv"))
    ap.add_argument("--prep-results", type=Path, default=Path("reports/preprocessing/preprocessing_results.json"))
    ap.add_argument("--config", type=Path, default=Path("config/dataset.json"))
    ap.add_argument("--out-dir", type=Path, default=Path("data/features"))
    ap.add_argument("--report-dir", type=Path, default=Path("reports/dataset"))
    ap.add_argument("--save-arrays", action="store_true", help="cache model arrays as data/interim/arrays_<split>.npz")
    return run(ap.parse_args())


if __name__ == "__main__":
    sys.exit(main())
