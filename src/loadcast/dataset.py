"""Chronological split, causal features, sample windows, scaler and leakage checks.

Used by scripts/build_dataset.py (Step 3) and later by training (Step 5),
evaluation (Step 6) and the evidence builder (Step 7), so that every step
builds model inputs in exactly the same way.

Time convention (from Step 2): the row with timestamp h holds the mean load of
[h, h+1) and is known only at h+1. A forecast ISSUED at time t predicts the
hours t .. t+23 and may use rows with timestamp <= t-1 h only.

Model inputs per sample (all built from rows t-168 h .. t-1 h):
  X_seq (168, 7)  per input hour:  load_z, input_filled, hour_sin, hour_cos,
                                   dow_sin, dow_cos, is_weekend
  X_fut (24, 7)   per target hour: hour_sin, hour_cos, dow_sin, dow_cos,
                                   is_weekend (calendar, known in advance),
                                   lag24_z, lag168_z (load 24 h and 168 h
                                   before that target hour, both inside the
                                   input window)
  X_ctx (2,)      trailing_mean_24h_z, trailing_mean_168h_z
  y (24,)         target load (z-score; y_kw in kW)
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

SPLITS = ("train", "val", "test")
CAL = ["hour_sin", "hour_cos", "dow_sin", "dow_cos", "is_weekend"]
SEQ_FEATURES = ["load_z", "input_filled", *CAL]
FUT_FEATURES = [*CAL, "lag24_z", "lag168_z"]
CTX_FEATURES = ["trailing_mean_24h_z", "trailing_mean_168h_z"]

FEATURE_DEFINITIONS = {
    "load_z": "(load_input_kw - scaler.mean) / scaler.std for each input hour",
    "input_filled": "1 if the input hour was missing and filled with the last observed hour (gap <= 2 h so far), else 0",
    "hour_sin / hour_cos": "sin/cos(2*pi*hour/24) of the hour's timestamp",
    "dow_sin / dow_cos": "sin/cos(2*pi*weekday/7), Monday = 0",
    "is_weekend": "1 on Saturday and Sunday",
    "lag24_z": "load_z of the hour 24 h before the target hour (inside the input window for all 24 targets)",
    "lag168_z": "load_z of the hour 168 h before the target hour (inside the input window for all 24 targets)",
    "trailing_mean_24h_z": "mean load_z of the last 24 input hours",
    "trailing_mean_168h_z": "mean load_z of all 168 input hours",
    "y_z / y_kw": "target load of hours t .. t+23 (z-score / kW); never filled",
}


def load_config(path: Path) -> dict:
    return json.loads(Path(path).read_text())


# ------------------------------------------------------------------ input
def read_hourly(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path, keep_default_na=False, na_values=[""])
    df["timestamp"] = pd.to_datetime(df["timestamp"], format="%Y-%m-%d %H:%M")
    return df.set_index("timestamp")


# ----------------------------------------------------------------- splits
def compute_splits(index: pd.DatetimeIndex, cfg: dict) -> dict:
    """Whole-day chronological split. Days are rounded per split and the test
    split takes the remainder, so all days are used exactly once."""
    first, last = index[0], index[-1]
    if first != first.normalize() or last.hour != 23:
        raise ValueError("hourly data must start at 00:00 and end at 23:00")
    days = (last.normalize() - first).days + 1
    fr = cfg["split"]["fractions"]
    n_train = round(fr["train"] * days)
    n_val = round(fr["val"] * days)
    n_test = days - n_train - n_val
    out, start = {}, first
    for name, n in zip(SPLITS, (n_train, n_val, n_test)):
        end = start + pd.Timedelta(days=n) - pd.Timedelta(hours=1)
        out[name] = {"start": start, "end": end, "days": int(n), "hours": int(n * 24)}
        start = end + pd.Timedelta(hours=1)
    return out


def split_labels(index: pd.DatetimeIndex, splits: dict) -> np.ndarray:
    lab = np.full(len(index), "", dtype=object)
    for name, s in splits.items():
        lab[(index >= s["start"]) & (index <= s["end"])] = name
    return lab


# ---------------------------------------------------------------- features
def calendar(index: pd.DatetimeIndex) -> pd.DataFrame:
    h = index.hour.to_numpy()
    d = index.dayofweek.to_numpy()
    return pd.DataFrame({
        "hour": h, "dow": d,
        "hour_sin": np.sin(2 * np.pi * h / 24), "hour_cos": np.cos(2 * np.pi * h / 24),
        "dow_sin": np.sin(2 * np.pi * d / 7), "dow_cos": np.cos(2 * np.pi * d / 7),
        "is_weekend": (d >= 5).astype(float),
    }, index=index)


def causal_fill(load: pd.Series, max_fill: int) -> pd.DataFrame:
    """Input values with short gaps filled from the past only.

    run_len_so_far[i] = number of consecutive missing hours ending at i,
    counted backwards (uses only hours <= i). A missing hour is filled with
    the last observed value before it when run_len_so_far <= max_fill;
    otherwise it stays NaN and any window containing it is skipped."""
    miss = load.isna().to_numpy()
    grp = np.cumsum(~miss)
    run = pd.Series(miss.astype(int)).groupby(grp).cumsum().to_numpy()
    last_val = load.ffill()
    obs_time = pd.Series(load.index.where(~miss), index=load.index).ffill()
    fill = miss & (run <= max_fill) & last_val.notna().to_numpy()
    inp = np.where(~miss, load.to_numpy(), np.where(fill, last_val.to_numpy(), np.nan))
    return pd.DataFrame({
        "load_input_kw": inp, "input_filled": fill.astype(int), "run_len_so_far": run,
        "fill_source_time": obs_time.where(fill),
    }, index=load.index)


def build_feature_table(hourly: pd.DataFrame, cfg: dict, splits: dict) -> pd.DataFrame:
    target = cfg["target"]
    ft = pd.DataFrame(index=hourly.index)
    ft["split"] = split_labels(hourly.index, splits)
    ft["load_kw"] = hourly[target]
    ft["missing"] = hourly[target].isna().astype(int)
    ft = ft.join(causal_fill(hourly[target], cfg["missing"]["max_input_fill_hours"]))
    return ft.join(calendar(hourly.index))


# ------------------------------------------------------------------ scaler
def fit_scaler(ft: pd.DataFrame, splits: dict) -> dict:
    s = splits["train"]
    rows = ft[(ft.index >= s["start"]) & (ft.index <= s["end"]) & (ft["missing"] == 0)]
    x = rows["load_kw"].to_numpy()
    return {"method": "zscore", "variable": "load_kw", "unit": "kW",
            "mean": float(x.mean()), "std": float(x.std(ddof=0)), "n_hours": int(len(x)),
            "fit_start": rows.index[0].strftime("%Y-%m-%d %H:%M"),
            "fit_end": rows.index[-1].strftime("%Y-%m-%d %H:%M"),
            "fit_rows": "train split, observed hours only (filled and missing hours excluded)"}


# ----------------------------------------------------------------- samples
def build_samples(ft: pd.DataFrame, cfg: dict) -> tuple[pd.DataFrame, dict]:
    I, H = cfg["window"]["input_hours"], cfg["window"]["horizon_hours"]
    stride = cfg["window"]["issue_stride_hours"]
    n = len(ft)
    idx = ft.index
    pos = np.arange(I, n - H + 1, stride)

    def window_count(bad: np.ndarray, start: np.ndarray, length: int) -> np.ndarray:
        c = np.concatenate([[0], np.cumsum(bad.astype(int))])
        return c[start + length] - c[start]

    inp_nan = window_count(np.isnan(ft["load_input_kw"].to_numpy()), pos - I, I)
    tgt_miss = window_count(ft["missing"].to_numpy() == 1, pos, H)
    lab = ft["split"].to_numpy()
    same = lab[pos] == lab[pos + H - 1]
    reasons = {
        "targets_span_two_splits": int((~same).sum()),
        "target_hour_missing": int((tgt_miss > 0).sum()),
        "input_gap_longer_than_fill_limit": int((inp_nan > 0).sum()),
    }
    keep = same & (tgt_miss == 0) & (inp_nan == 0)
    p = pos[keep]
    filled = window_count(ft["input_filled"].to_numpy() == 1, p - I, I)
    samples = pd.DataFrame({
        "split": lab[p],
        "issue_time": idx[p], "input_start": idx[p - I], "input_end": idx[p - 1],
        "target_start": idx[p], "target_end": idx[p + H - 1],
        "row": p, "n_filled_inputs": filled,
        "daily_issue": (idx[p].hour == cfg["window"]["daily_issue_hour"]).astype(int),
    })
    samples.insert(0, "sample_id", np.arange(len(samples)))
    info = {"candidate_issue_times": int(len(pos)), "kept": int(keep.sum()),
            "dropped": int((~keep).sum()), "dropped_by_reason_not_exclusive": reasons}
    return samples, info


# ------------------------------------------------------------------ arrays
def build_arrays(ft: pd.DataFrame, rows: np.ndarray, scaler: dict, cfg: dict) -> dict:
    """Model arrays for issue rows `rows` (positions in ft). Only ft rows
    < row are read for inputs; rows >= row are read only for the targets."""
    I, H = cfg["window"]["input_hours"], cfg["window"]["horizon_hours"]
    rows = np.asarray(rows)
    z = ((ft["load_input_kw"].to_numpy() - scaler["mean"]) / scaler["std"])
    cal = ft[CAL].to_numpy()
    seq_idx = rows[:, None] + np.arange(-I, 0)
    fut_idx = rows[:, None] + np.arange(H)
    x_seq = np.concatenate([z[seq_idx][..., None], ft["input_filled"].to_numpy()[seq_idx][..., None],
                            cal[seq_idx]], axis=-1)
    x_fut = np.concatenate([cal[fut_idx], z[fut_idx - 24][..., None], z[fut_idx - 168][..., None]], axis=-1)
    x_ctx = np.stack([z[seq_idx[:, -24:]].mean(axis=1), z[seq_idx].mean(axis=1)], axis=-1)
    y_kw = ft["load_kw"].to_numpy()[fut_idx]
    return {"X_seq": x_seq.astype(np.float32), "X_fut": x_fut.astype(np.float32),
            "X_ctx": x_ctx.astype(np.float32),
            "y_z": ((y_kw - scaler["mean"]) / scaler["std"]).astype(np.float32),
            "y_kw": y_kw.astype(np.float32), "rows": rows}


def arrays_for_split(ft: pd.DataFrame, samples: pd.DataFrame, split: str, scaler: dict, cfg: dict,
                     daily_only: bool = False) -> dict:
    s = samples[samples["split"] == split]
    if daily_only:
        s = s[s["daily_issue"] == 1]
    a = build_arrays(ft, s["row"].to_numpy(), scaler, cfg)
    a["issue_time"] = s["issue_time"].to_numpy()
    return a


def holdout_split(issue_time: np.ndarray, target_end: np.ndarray, fraction: float):
    """Hold-out block at the END of the training split (used by Ridge in Step 4 and
    by LSTM early stopping in Step 5). Hold-out = the last `fraction` of issue
    times; fit = samples whose 24 targets all end before the hold-out starts,
    so no fit target lies inside the hold-out block."""
    issue_time, target_end = np.asarray(issue_time), np.asarray(target_end)
    order = np.argsort(issue_time)
    cutoff = issue_time[order[int(len(order) * (1 - fraction))]]
    return cutoff, target_end < cutoff, issue_time >= cutoff


def load_built(features_dir: Path = Path("data/features"), nrows: int | None = None
               ) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """Load the committed Step 3 outputs. Steps 5-7 build their arrays from
    these files, so every step uses exactly the same inputs. `nrows` limits the
    hourly rows read (e.g. to stop at the end of validation before Step 6)."""
    d = Path(features_dir)
    ft = pd.read_csv(d / "hourly_features.csv", keep_default_na=False, na_values=[""], index_col="timestamp",
                     nrows=nrows)
    ft.index = pd.to_datetime(ft.index, format="%Y-%m-%d %H:%M")
    samples = pd.read_csv(d / "samples.csv")
    for c in ("issue_time", "input_start", "input_end", "target_start", "target_end"):
        samples[c] = pd.to_datetime(samples[c], format="%Y-%m-%d %H:%M")
    scaler = json.loads((d / "scaler.json").read_text())
    return ft, samples, scaler


# ---------------------------------------------------------- leakage checks
def _res(cid, name, passed, detail=""):
    return {"id": cid, "check": name, "passed": bool(passed), "detail": detail}


def leakage_checks(ft: pd.DataFrame, samples: pd.DataFrame, scaler: dict, splits: dict,
                   cfg: dict) -> list[dict]:
    I, H = cfg["window"]["input_hours"], cfg["window"]["horizon_hours"]
    hr = pd.Timedelta(hours=1)
    out = []

    # L1 splits: contiguous, whole days, cover all hours once, configured fractions
    cover = sum(s["hours"] for s in splits.values()) == len(ft) and (ft["split"] != "").all()
    contig = all(splits[a]["end"] + hr == splits[b]["start"] for a, b in zip(SPLITS, SPLITS[1:]))
    whole = all(s["start"].hour == 0 and s["end"].hour == 23 for s in splits.values())
    out.append(_res("L1", "splits contiguous, whole days, every hour in exactly one split",
                    cover and contig and whole, {k: s["days"] for k, s in splits.items()}))

    # L2 targets of every sample inside its own split; no target hour shared between splits
    inside = True
    for k, s in splits.items():
        sk = samples[samples["split"] == k]
        inside &= bool(((sk["target_start"] >= s["start"]) & (sk["target_end"] <= s["end"])).all())
    sets = {k: set((samples.loc[samples["split"] == k, "row"].to_numpy()[:, None] + np.arange(H)).ravel())
            for k in SPLITS}
    overlap = {f"{a}-{b}": len(sets[a] & sets[b]) for a, b in [("train", "val"), ("train", "test"), ("val", "test")]}
    out.append(_res("L2", "target hours inside the sample's split; no overlap between splits",
                    inside and not any(overlap.values()), overlap))

    # L3 chronology, no shuffling
    order = samples["issue_time"].is_monotonic_increasing
    ends = [samples.loc[samples["split"] == k, "target_end"].max() for k in SPLITS]
    starts = [samples.loc[samples["split"] == k, "target_start"].min() for k in SPLITS]
    chrono = all(ends[i] < starts[i + 1] for i in range(2))
    out.append(_res("L3", "chronological order: train targets < val targets < test targets; shuffle disabled",
                    order and chrono and cfg["split"]["shuffle"] is False))

    # L4 every input strictly before the issue time; lag features inside the window
    in_ok = ((samples["input_end"] == samples["issue_time"] - hr) &
             (samples["input_start"] == samples["issue_time"] - I * hr) &
             (samples["target_start"] == samples["issue_time"])).all()
    k = np.arange(H)
    lag_ok = bool(((k - 24) >= -I).all() and ((k - 24) <= -1).all() and ((k - 168) >= -I).all() and ((k - 168) <= -1).all())
    out.append(_res("L4", "all inputs (incl. lag features of the last target hour) end at issue_time - 1 h",
                    in_ok and lag_ok, "lag24 of target t+23 = t-1 h; lag168 of target t = t-168 h"))

    # L5 targets never filled
    tgt_rows = (samples["row"].to_numpy()[:, None] + np.arange(H)).ravel()
    out.append(_res("L5", "no target hour is missing or filled",
                    (ft["missing"].to_numpy()[tgt_rows] == 0).all()))

    # L6 filled inputs come from an earlier observation, within the fill limit
    f = ft[ft["input_filled"] == 1]
    gap = (f.index - pd.to_datetime(f["fill_source_time"])) / hr
    out.append(_res("L6", "each filled input copies an earlier observed hour, at most "
                    f"{cfg['missing']['max_input_fill_hours']} h before",
                    bool(((gap >= 1) & (gap <= cfg["missing"]["max_input_fill_hours"])).all()),
                    f"{len(f)} filled hours"))

    # L7 scaler fitted on train only
    ref = fit_scaler(ft, splits)
    same = abs(ref["mean"] - scaler["mean"]) < 1e-12 and abs(ref["std"] - scaler["std"]) < 1e-12
    within = pd.Timestamp(scaler["fit_end"]) <= splits["train"]["end"]
    out.append(_res("L7", "scaler refits identically from train-split observed hours; fit ends before validation",
                    same and within, {"mean": scaler["mean"], "std": scaler["std"], "fit_end": scaler["fit_end"]}))

    # L8 perturbation: changing every value from the issue time on leaves the inputs unchanged
    rng = np.random.default_rng(cfg["random_seed"])
    n_per = cfg["leakage_checks"]["perturbation_samples_per_split"]
    changed, tested = 0, 0
    for split in SPLITS:
        s = samples[samples["split"] == split]
        pick = s["row"].to_numpy()[rng.choice(len(s), min(n_per, len(s)), replace=False)] if len(s) else []
        for r in pick:
            base = build_arrays(ft, np.array([r]), scaler, cfg)
            load = ft["load_kw"].copy()
            future = load.index >= load.index[r]
            load[future] = rng.uniform(0.1, 8.0, future.sum())
            load[future & (rng.random(len(load)) < 0.1)] = np.nan  # also change missingness
            ft2 = ft.copy()
            ft2["load_kw"] = load
            ft2[["load_input_kw", "input_filled", "run_len_so_far", "fill_source_time"]] = \
                causal_fill(load, cfg["missing"]["max_input_fill_hours"])
            pert = build_arrays(ft2, np.array([r]), scaler, cfg)
            changed += not all(np.array_equal(base[x], pert[x], equal_nan=True) for x in ("X_seq", "X_fut", "X_ctx"))
            tested += 1
    out.append(_res("L8", "perturbing all values at and after the issue time leaves X_seq, X_fut, X_ctx unchanged",
                    changed == 0, f"{tested} samples tested, {changed} changed"))

    # L9 normalisation is invertible and applied consistently
    rows = samples["row"].to_numpy()[:: max(1, len(samples) // 500)]
    a = build_arrays(ft, rows, scaler, cfg)
    inv = a["y_z"] * scaler["std"] + scaler["mean"]
    out.append(_res("L9", "y_z * std + mean reproduces y_kw (float32 tolerance)",
                    bool(np.allclose(inv, a["y_kw"], atol=1e-5)) and not np.isnan(a["X_seq"]).any()
                    and not np.isnan(a["y_kw"]).any(), f"{len(rows)} samples checked"))
    return out
