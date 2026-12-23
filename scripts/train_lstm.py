"""Step 5: train the LSTM configurations, select one, build the 3-seed ensemble, freeze it.

    python scripts/train_lstm.py                 # GPU required (GTX 1060)
    python scripts/train_lstm.py --allow-cpu     # only for tests / machines without a GPU

Procedure (config/lstm.json, fixed before training)
  1. Input and environment checks against Steps 3-4 (stop with exit 1 on failure).
  2. Train configurations A, B, C with seeds 17, 29, 43 (9 runs). Early stopping and
     the learning-rate scheduler use the training-tail hold-out (the same block as
     Ridge); validation data are never seen during training.
  3. Select the configuration with the lowest mean primary validation MAE.
  4. Final model = equal-weight mean of its three seed models (ensemble).
  5. Compare with the Step 4 baselines on exactly the same forecasts, including a
     paired day-level bootstrap.
  6. Reload the frozen checkpoints and reproduce the saved forecasts (tolerance 1e-5 kW).
  7. Write artifacts/lstm/frozen.json (checkpoint hashes) for Step 6.

Outputs
  artifacts/lstm/lstm_<cfg>_seed<s>.pt, logs/*.csv, frozen.json (+ .sha256)
  predictions/lstm_val_daily.csv, predictions/lstm_val_hourly.csv.gz (+ .sha256)
  reports/lstm/lstm_report.md, lstm_results.json, lstm_summary.txt, tables and figures
Check:  python scripts/recompute_metrics.py reports/lstm/lstm_results.json
"""
from __future__ import annotations

import argparse
import hashlib
import json
import platform
import random
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from loadcast import dataset as ds  # noqa: E402
from loadcast import metrics as mt  # noqa: E402
from loadcast import model as lm  # noqa: E402

SCRIPT_VERSION = "1.0.0"
DEC = 6


class Stop(Exception):
    def __init__(self, code, checks):
        self.code, self.checks = code, checks


def sha256(p) -> str:
    h = hashlib.sha256()
    with Path(p).open("rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def chk(cid, name, passed, detail=""):
    return {"id": cid, "check": name, "passed": bool(passed), "detail": detail}


def jsonable(o):
    if isinstance(o, dict):
        return {str(k): jsonable(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [jsonable(v) for v in o]
    if isinstance(o, (pd.Timestamp, datetime, np.datetime64)):
        return pd.Timestamp(o).strftime("%Y-%m-%d %H:%M")
    if isinstance(o, np.integer):
        return int(o)
    if isinstance(o, (np.floating, float)):
        return None if np.isnan(o) else float(o)
    if isinstance(o, np.bool_):
        return bool(o)
    return o


def md_table(rows, fmt="{:.4f}") -> str:
    if not rows:
        return "_none_\n"
    cols = list(rows[0])
    f = lambda v: fmt.format(v) if isinstance(v, float) else ("" if v is None else str(v))
    return "\n".join(["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)] +
                     ["| " + " | ".join(f(r[c]) for c in cols) + " |" for r in rows]) + "\n"


# ------------------------------------------------------------------- checks
def input_checks(a, cfg, cfg_ds) -> tuple[list[dict], dict]:
    c = []
    man = json.loads((a.features / "split_manifest.json").read_text())
    for name in ("hourly_features.csv", "samples.csv", "scaler.json"):
        p = a.features / name
        c.append(chk(f"E{len(c) + 1}", f"{name} matches its Step 3 checksum",
                     p.exists() and sha256(p) == Path(str(p) + ".sha256").read_text().split()[0]))
    c.append(chk(f"E{len(c) + 1}", "config/dataset.json unchanged since Step 3", sha256(a.dataset_config) == man["config_sha256"]))
    bres = json.loads(a.baselines_results.read_text())
    c.append(chk(f"E{len(c) + 1}", "config/baselines.json (selection rule) unchanged since Step 4",
                 sha256(a.baselines_config) == bres["meta"]["config_sha256"]))
    if not all(x["passed"] for x in c):
        raise Stop(1, c)
    return c, {"manifest": man, "baselines": bres}


def content_checks(cfg, samples, scaler, arrays, cfg_ds) -> list[dict]:
    e = cfg["expected"]
    tr, va = (samples["split"] == "train").sum(), (samples["split"] == "val").sum()
    prim = int(samples.loc[samples["split"] == "val", "daily_issue"].sum())
    c = [
        chk("E6", "training samples", tr == e["train_samples"], f"{tr} (expected {e['train_samples']})"),
        chk("E7", "validation samples", va == e["val_samples"], f"{va} (expected {e['val_samples']})"),
        chk("E8", "primary validation issues (00:00)", prim == e["primary_val_issues"], f"{prim} (expected {e['primary_val_issues']})"),
        chk("E9", "input window / horizon", cfg_ds["window"]["input_hours"] == e["input_hours"]
            and cfg_ds["window"]["horizon_hours"] == e["horizon_hours"],
            f"{cfg_ds['window']['input_hours']} h / {cfg_ds['window']['horizon_hours']} h"),
        chk("E10", "scaler mean / std (training split)", abs(scaler["mean"] - e["scaler_mean"]) < 1e-6
            and abs(scaler["std"] - e["scaler_std"]) < 1e-6, f"{scaler['mean']:.6f} / {scaler['std']:.6f}"),
        chk("E11", "predictions per model: primary / secondary",
            prim * 24 == e["primary_predictions_per_model"] and va * 24 == e["secondary_predictions_per_model"],
            f"{prim * 24} / {va * 24}"),
        chk("E12", "feature shapes X_seq / X_fut / X_ctx",
            arrays["train"]["X_seq"].shape[1:] == (168, 7) and arrays["train"]["X_fut"].shape[1:] == (24, 7)
            and arrays["train"]["X_ctx"].shape[1:] == (2,),
            f"{arrays['train']['X_seq'].shape[1:]} / {arrays['train']['X_fut'].shape[1:]} / {arrays['train']['X_ctx'].shape[1:]}"),
        chk("E13", "no test-split sample loaded", set(arrays) == {"train", "val"}),
    ]
    return c


def device_check(allow_cpu: bool) -> tuple[dict, torch.device]:
    if torch.cuda.is_available():
        cap = torch.cuda.get_device_capability(0)
        arch = f"sm_{cap[0]}{cap[1]}"
        ok = any(kernel.startswith("sm_") and kernel[3:].isdigit() and int(kernel[3:]) // 10 == cap[0] and int(kernel[3:]) % 10 <= cap[1] for kernel in torch.cuda.get_arch_list())
        return chk("E14", "CUDA GPU with kernels for this card", ok,
                   f"{torch.cuda.get_device_name(0)}, {arch}, torch {torch.__version__}"), torch.device("cuda")
    return chk("E14", "CUDA GPU with kernels for this card", allow_cpu,
               f"no GPU; CPU {'allowed (--allow-cpu)' if allow_cpu else 'not allowed'}"), torch.device("cpu")


# ----------------------------------------------------------------- training
def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def train_run(name, hp, seed, T_fit, T_hold, tc, scaler, device, log_dir: Path):
    set_seed(seed)
    model = lm.LSTMForecaster(**{k: hp[k] for k in ("lstm_layers", "hidden", "dense", "lstm_dropout", "head_dropout")}).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=tc["learning_rate"], weight_decay=tc["weight_decay"])
    sch = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode="min", factor=tc["scheduler"]["factor"],
                                                     patience=tc["scheduler"]["patience"])
    loss_fn = nn.L1Loss()
    es = tc["early_stopping"]
    g = torch.Generator().manual_seed(seed)
    n = len(T_fit[0])
    best, best_state, best_epoch, wait, rows = np.inf, None, 0, 0, []
    t_run = time.time()
    for epoch in range(1, tc["max_epochs"] + 1):
        t0 = time.time()
        model.train()
        perm = torch.randperm(n, generator=g).to(device) if tc["shuffle_training_batches"] else torch.arange(n, device=device)
        tot = 0.0
        for i in range(0, n, tc["batch_size"]):
            b = perm[i:i + tc["batch_size"]]
            opt.zero_grad(set_to_none=True)
            loss = loss_fn(model(T_fit[0][b], T_fit[1][b], T_fit[2][b]), T_fit[3][b])
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), tc["gradient_clip_norm"])
            opt.step()
            tot += loss.item() * len(b)
        hold_mae = float(np.mean(np.abs(lm.predict_z(model, *T_hold[:3]) - T_hold[3].cpu().numpy())) * scaler["std"])
        lr = opt.param_groups[0]["lr"]
        sch.step(hold_mae)
        improved = hold_mae < best - es["min_delta_kw"]
        if improved:
            best, best_epoch, wait = hold_mae, epoch, 0
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        else:
            wait += 1
        rows.append({"epoch": epoch, "train_MAE_kW": tot / n * scaler["std"], "holdout_MAE_kW": hold_mae,
                     "lr": lr, "seconds": round(time.time() - t0, 2), "best": improved})
        print(f"  {name} epoch {epoch:>2}  train {rows[-1]['train_MAE_kW']:.4f}  hold-out {hold_mae:.4f} kW"
              f"  lr {lr:.1e}{'  *' if improved else ''}", flush=True)
        if wait >= es["patience"]:
            break
    model.load_state_dict(best_state)
    log = pd.DataFrame(rows)
    log_dir.mkdir(parents=True, exist_ok=True)
    log.to_csv(log_dir / f"{name}.csv", index=False, float_format="%.6f")
    return model, {"best_epoch": best_epoch, "epochs_run": len(rows), "holdout_MAE_kW": best,
                   "train_seconds": round(time.time() - t_run, 1), "n_params": lm.n_params(model)}


# ------------------------------------------------------------- evaluation
def long_format(model, sub, y_true, y_pred):
    n = len(sub)
    issue = np.repeat(sub["issue_time"].to_numpy(), 24)
    hz = np.tile(np.arange(1, 25), n)
    return pd.DataFrame({"model": model, "issue_time": issue,
                         "target_time": issue + (hz - 1) * np.timedelta64(1, "h"), "horizon": hz,
                         "daily_issue": np.repeat(sub["daily_issue"].to_numpy(), 24),
                         "y_true": np.round(y_true.ravel().astype(float), DEC),
                         "y_pred": np.round(y_pred.ravel().astype(float), DEC)})


def read_baseline_predictions(bres: dict) -> dict:
    out = {}
    for k, p in bres["prediction_files"].items():
        df = pd.read_csv(p)
        for c in ("issue_time", "target_time"):
            df[c] = pd.to_datetime(df[c], format="%Y-%m-%d %H:%M")
        out[k] = df
    return out


def figures(logs: dict, cfg, hz: pd.DataFrame, hod: pd.DataFrame, out: Path) -> list[str]:
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return []
    made = []
    names = list(cfg["configs"])
    fig, axes = plt.subplots(1, len(names), figsize=(4 * len(names), 3.3), dpi=150, sharey=True)
    axes = np.atleast_1d(axes)
    for ax, c in zip(axes, names):
        for s in cfg["seeds"]:
            lg = logs[f"lstm_{c}_s{s}"]
            ax.plot(lg["epoch"], lg["holdout_MAE_kW"], lw=1.3, label=f"seed {s} hold-out")
            ax.plot(lg["epoch"], lg["train_MAE_kW"], lw=0.9, ls="--", alpha=0.6)
        ax.set_title(f"LSTM-{c} ({cfg['configs'][c]['size']})", fontsize=9)
        ax.set_xlabel("epoch")
        ax.grid(alpha=0.3)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].set_ylabel("MAE (kW)")
    axes[0].legend(fontsize=7, frameon=False)
    fig.suptitle("Training curves: hold-out MAE (solid), training MAE (dashed)", fontsize=9)
    fig.tight_layout()
    fig.savefig(out / "training_curves.png")
    plt.close(fig)
    made.append("training_curves.png")
    for tab, fname, xl, title in ((hz, "horizon_mae_primary.png", "Forecast horizon (hours after issue)",
                                   "Validation MAE by horizon, 00:00 issues"),
                                  (hod, "hour_of_day_mae_secondary.png", "Target hour of day",
                                   "Validation MAE by hour of day, all hourly issues")):
        fig, ax = plt.subplots(figsize=(9, 4), dpi=150)
        for m in tab.columns:
            ax.plot(tab.index, tab[m], marker="o", ms=2.5, lw=2.0 if "ensemble" in m else 1.2, label=m)
        ax.set_xlabel(xl)
        ax.set_ylabel("MAE (kW)")
        ax.set_title(title, fontsize=10)
        ax.grid(alpha=0.3)
        ax.spines[["top", "right"]].set_visible(False)
        ax.legend(fontsize=7.5, frameon=False, loc="upper left", bbox_to_anchor=(1.01, 1.0))
        fig.tight_layout()
        fig.savefig(out / fname)
        plt.close(fig)
        made.append(fname)
    return made


def summary_text(r) -> str:
    sel = r["selection"]["selected_config"]
    L = ["=" * 80, f"LSTM  {r['meta']['run_utc']}  (script {SCRIPT_VERSION}, config {r['config']['version']}, device {r['meta']['device']})",
         "=" * 80,
         f"Input checks      {sum(c['passed'] for c in r['input_checks'])}/{len(r['input_checks'])} passed",
         f"Early stopping    training-tail hold-out from {r['holdout']['cutoff']} ({r['holdout']['fit_samples']:,} fit / "
         f"{r['holdout']['holdout_samples']:,} hold-out samples)", "-" * 80,
         f"{'run':<16}{'params':>8}{'best ep':>8}{'hold-out':>10}{'val MAE':>10}{'val MAPE':>10}{'min':>7}"]
    for x in r["runs"]:
        L.append(f"{x['run']:<16}{x['n_params']:>8,}{x['best_epoch']:>8}{x['holdout_MAE_kW']:>10.4f}"
                 f"{x['val_primary_MAE_kW']:>10.4f}{x['val_primary_MAPE_pct']:>10.2f}{x['train_seconds'] / 60:>7.1f}")
    L.append("-" * 80)
    for c, v in r["selection"]["by_config"].items():
        L.append(f"LSTM-{c}  mean val MAE {v['mean_MAE_kW']:.4f} ± {v['std_MAE_kW']:.4f} kW   ensemble {v['ensemble_MAE_kW']:.4f}"
                 f"{'   <- SELECTED' if c == sel else ''}")
    e = r["comparison_primary"]
    L += ["-" * 80, "Primary validation (00:00 issues), same forecasts:"]
    for m in e[:6]:
        L.append(f"  {m['model']:<22} MAE {m['MAE_kW']:.4f}  RMSE {m['RMSE_kW']:.4f}  MAPE {m['MAPE_pct']:.2f}%  skill {m['MAE_skill_vs_ref']:+.3f}")
    for b in r["bootstrap"]:
        L.append(f"  vs {b['model_b']:<20} diff {b['mean_MAE_diff_kW']:+.4f} kW  95% CI [{b['ci95_low_kW']:+.4f}, {b['ci95_high_kW']:+.4f}]"
                 f"  {'significant' if b['significant'] else 'not significant'}")
    L += ["-" * 80, r["statement"],
          f"Validity checks   {sum(c['passed'] for c in r['validity_checks'])}/{len(r['validity_checks'])} passed",
          f"Frozen            artifacts/lstm/frozen.json  sha256 {r['frozen_sha256'][:16]}..", "=" * 80]
    return "\n".join(L)


def report_md(r, summary) -> str:
    cfg = r["config"]
    hp = [{"config": c, **{k: v for k, v in h.items()}, "params": r["param_counts"][c]} for c, h in cfg["configs"].items()]
    tc = cfg["training"]
    sel = r["selection"]["selected_config"]
    return f"""# LSTM training and selection report (Step 5)

Generated by `scripts/train_lstm.py` v{SCRIPT_VERSION} with `config/lstm.json` v{cfg['version']} (decided {cfg['decided']})
on {r['meta']['run_utc']}: device {r['meta']['device']}, torch {r['meta']['torch']}, Python {r['meta']['python']};
total runtime {r['meta']['runtime_min']} min.

## Summary
```
{summary}
```

## 1. Input and environment checks
{md_table(r['input_checks'])}
## 2. Configurations
{md_table(hp)}
Architecture: LSTM over X_seq (168 x 7) -> last hidden state, concatenated with flattened X_fut (24 x 7) and
X_ctx (2) -> Dense -> ReLU -> Dropout -> Linear(24). Outputs are z-scores of load_kw.

Common settings: {tc['optimizer']}, learning rate {tc['learning_rate']}, weight decay {tc['weight_decay']}, loss {tc['loss']},
batch {tc['batch_size']} (shuffled each epoch with a seeded generator), max {tc['max_epochs']} epochs, gradient clip {tc['gradient_clip_norm']},
{tc['scheduler']['name']} (patience {tc['scheduler']['patience']}, factor {tc['scheduler']['factor']}), {tc['precision']}, seeds {cfg['seeds']}.

**Early stopping:** {tc['early_stopping']['monitor']}; patience {tc['early_stopping']['patience']}, minimum improvement
{tc['early_stopping']['min_delta_kw']} kW, best weights restored. Hold-out starts {r['holdout']['cutoff']}
({r['holdout']['fit_samples']:,} fit / {r['holdout']['holdout_samples']:,} hold-out samples); no fit target lies in the hold-out.
**Validation data were not used for training, early stopping or learning-rate scheduling.**

## 3. Runs
{md_table(r['runs'])}
Training logs: `artifacts/lstm/logs/*.csv`. {'Figure: `reports/lstm/training_curves.png`.' if 'training_curves.png' in r['figures'] else ''}

## 4. Selection (rule fixed before training)
> {cfg['selection']['rule']}

{md_table([{'config': c, **v} for c, v in r['selection']['by_config'].items()])}
**Selected: LSTM-{sel}.**

> {cfg['selection']['final_model']}

## 5. Comparison with the baselines (same forecasts)
### Primary validation set (00:00 issues, {r['sets']['primary_issues']} days)
{md_table(r['comparison_primary'])}
### Secondary validation set (all hourly issues, {r['sets']['secondary_issues']:,})
{md_table(r['comparison_secondary'])}
### Paired day-level bootstrap (primary set, {cfg['evaluation']['bootstrap']['resamples']:,} resamples)
Difference = daily MAE(ensemble) - daily MAE(baseline); negative = ensemble better.
{md_table(r['bootstrap'])}
**{r['statement']}**

### MAE by horizon (primary) and by hour of day (secondary)
{md_table([{'horizon': int(h), **{m: float(v) for m, v in row.items()}} for h, row in r['horizon_mae'].items() if int(h) in (1, 2, 3, 6, 8, 12, 18, 20, 24)])}
{md_table([{'hour': int(h), **{m: float(v) for m, v in row.items()}} for h, row in r['hour_of_day_mae'].items() if int(h) in (0, 3, 6, 7, 9, 12, 15, 18, 19, 20, 21, 23)])}
Full tables: `reports/lstm/horizon_mae_primary.csv`, `reports/lstm/hour_of_day_mae_secondary.csv`.

## 6. Validity and reload checks
{md_table(r['validity_checks'])}
## 7. Frozen model (input to Step 6)
`artifacts/lstm/frozen.json` (SHA-256 `{r['frozen_sha256']}`):
```json
{json.dumps(r['frozen'], indent=2)}
```

## 8. Outputs
{md_table([{'file': k, 'sha256': v} for k, v in r['outputs'].items()])}
Recalculate all LSTM metrics from the saved predictions and observed loads:
```
python scripts/recompute_metrics.py reports/lstm/lstm_results.json
```
"""


# --------------------------------------------------------------------- main
def run(a) -> int:
    t_start = time.time()
    cfg = json.loads(a.config.read_text())
    cfg_ds = ds.load_config(a.dataset_config)
    a.report_dir.mkdir(parents=True, exist_ok=True)
    meta = {"script_version": SCRIPT_VERSION, "run_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "python": platform.python_version(), "torch": torch.__version__, "numpy": np.__version__,
            "pandas": pd.__version__, "config_sha256": sha256(a.config)}
    try:
        checks, ctx = input_checks(a, cfg, cfg_ds)
        ft, samples, scaler = ds.load_built(a.features)
        arrays = {k: ds.arrays_for_split(ft, samples, k, scaler, cfg_ds) for k in ("train", "val")}
        checks += content_checks(cfg, samples, scaler, arrays, cfg_ds)
        dchk, device = device_check(a.allow_cpu)
        checks.append(dchk)
        meta["device"] = str(device) + (f" ({torch.cuda.get_device_name(0)})" if device.type == "cuda" else "")
        tr = samples[samples["split"] == "train"].reset_index(drop=True)
        cutoff, fit_m, hold_m = ds.holdout_split(tr["issue_time"].to_numpy(), tr["target_end"].to_numpy(),
                                                 cfg["training"]["early_stopping"]["holdout_fraction"])
        ridge_cut = ctx["baselines"]["fitted"]["ridge"]["holdout"]["cutoff"]
        checks.append(chk("E15", "early-stopping hold-out identical to the Ridge hold-out (Step 4)",
                          pd.Timestamp(cutoff).strftime("%Y-%m-%d %H:%M") == ridge_cut,
                          f"cutoff {pd.Timestamp(cutoff):%Y-%m-%d %H:%M}"))
        if not all(c["passed"] for c in checks):
            raise Stop(1, checks)

        T_all = lm.to_tensors(arrays["train"], device)
        idx_f = torch.as_tensor(np.where(fit_m)[0], device=device)
        idx_h = torch.as_tensor(np.where(hold_m)[0], device=device)
        T_fit = tuple(t[idx_f] for t in T_all)
        T_hold = tuple(t[idx_h] for t in T_all)
        del T_all
        T_val = lm.to_tensors(arrays["val"], device)
        val = samples[samples["split"] == "val"].reset_index(drop=True)
        prim_mask = np.repeat(val["daily_issue"].to_numpy() == 1, 24)

        # ---------------------------------------------- 9 training runs
        runs, logs, preds, models, ck_sha, params = [], {}, {}, {}, {}, {}
        for c, hp in cfg["configs"].items():
            for s in cfg["seeds"]:
                name = f"lstm_{c}_s{s}"
                print(f"== {name} ({hp['size']})", flush=True)
                model, info = train_run(name, hp, s, T_fit, T_hold, cfg["training"], scaler, device, a.artifact_dir / "logs")
                logs[name] = pd.read_csv(a.artifact_dir / "logs" / f"{name}.csv")
                preds[name] = lm.predict_z(model, *T_val[:3]) * scaler["std"] + scaler["mean"]
                ck_sha[name] = lm.save_checkpoint(a.artifact_dir / f"{name}.pt", model, {
                    "config": c, "seed": s, "best_epoch": info["best_epoch"], "holdout_MAE_kW": info["holdout_MAE_kW"],
                    "scaler": scaler, "features": {"X_seq": ds.SEQ_FEATURES, "X_fut": ds.FUT_FEATURES, "X_ctx": ds.CTX_FEATURES},
                    "torch": torch.__version__, "trained_utc": datetime.now(timezone.utc).isoformat(timespec="seconds")})
                models[name] = model
                params[c] = info["n_params"]
                y_true = arrays["val"]["y_kw"].astype(float).ravel()
                p_prim = np.round(preds[name].ravel(), DEC)[prim_mask]
                runs.append({"run": name, "config": c, "seed": s, **info,
                             "val_primary_MAE_kW": mt.metrics(np.round(y_true, DEC)[prim_mask], p_prim)["MAE_kW"],
                             "val_primary_MAPE_pct": mt.metrics(np.round(y_true, DEC)[prim_mask], p_prim)["MAPE_pct"]})

        # ---------------------------------------------- selection + ensembles
        by_cfg, ens = {}, {}
        for c in cfg["configs"]:
            v = [r["val_primary_MAE_kW"] for r in runs if r["config"] == c]
            ens[c] = np.mean([preds[f"lstm_{c}_s{s}"] for s in cfg["seeds"]], axis=0)
            y_true = arrays["val"]["y_kw"].astype(float).ravel()
            by_cfg[c] = {"mean_MAE_kW": float(np.mean(v)), "std_MAE_kW": float(np.std(v, ddof=1)) if len(v) > 1 else 0.0,
                         "seed_MAEs_kW": [round(x, 6) for x in v],
                         "ensemble_MAE_kW": mt.metrics(np.round(y_true, DEC)[prim_mask],
                                                       np.round(ens[c].ravel(), DEC)[prim_mask])["MAE_kW"]}
        sel = min(by_cfg, key=lambda c: by_cfg[c]["mean_MAE_kW"])
        ens_name = f"lstm_{sel}_ensemble"

        y_kw = arrays["val"]["y_kw"]
        frames = [long_format(n, val, y_kw, p) for n, p in preds.items()]
        frames += [long_format(f"lstm_{c}_ensemble", val, y_kw, ens[c]) for c in cfg["configs"]]
        long = pd.concat(frames, ignore_index=True)
        prim = long[long["daily_issue"] == 1].drop(columns="daily_issue")
        sec = long.drop(columns="daily_issue")
        ev = cfg["evaluation"]
        m_prim = mt.table(prim, ev["near_zero_kw"])
        m_sec = mt.table(sec, ev["near_zero_kw"])

        # ---------------------------------------------- comparison with baselines
        bp = read_baseline_predictions(ctx["baselines"])
        sel_models = [ens_name] + [f"lstm_{sel}_s{s}" for s in cfg["seeds"]]
        cmp_p = pd.concat([prim[prim["model"].isin(sel_models)], bp["primary"]], ignore_index=True)
        cmp_s = pd.concat([sec[sec["model"].isin(sel_models)], bp["secondary"]], ignore_index=True)
        vchecks = []
        for nm, mine, base in (("primary", prim, bp["primary"]), ("secondary", sec, bp["secondary"])):
            k1 = mine[mine["model"] == ens_name][["issue_time", "horizon", "y_true"]].sort_values(["issue_time", "horizon"]).reset_index(drop=True)
            b0 = base["model"].iloc[0]
            k2 = base[base["model"] == b0][["issue_time", "horizon", "y_true"]].sort_values(["issue_time", "horizon"]).reset_index(drop=True)
            same = len(k1) == len(k2) and (k1["issue_time"].values == k2["issue_time"].values).all() and \
                (k1["horizon"].values == k2["horizon"].values).all() and np.allclose(k1["y_true"], k2["y_true"], atol=1e-9)
            vchecks.append(chk(f"V{len(vchecks) + 1}", f"LSTM and baselines forecast exactly the same {nm} hours (same y_true)",
                               same, f"{len(k1):,} predictions per model"))
        table_p = mt.table(cmp_p, ev["near_zero_kw"], ev["reference_model"])
        table_s = mt.table(cmp_s, ev["near_zero_kw"], ev["reference_model"])
        boot = [mt.paired_day_bootstrap(cmp_p, ens_name, b, ev["bootstrap"]["resamples"], ev["bootstrap"]["seed"])
                for b in ev["bootstrap"]["compare_with"]]
        best_base = table_p[~table_p["model"].str.startswith("lstm_")].iloc[0]
        ens_mae = float(table_p.loc[table_p["model"] == ens_name, "MAE_kW"].iloc[0])
        bb = next(b for b in boot if b["model_b"] == best_base["model"]) if best_base["model"] in ev["bootstrap"]["compare_with"] else None
        if ens_mae < best_base["MAE_kW"]:
            statement = (f"The LSTM-{sel} ensemble ({ens_mae:.4f} kW) beats the strongest baseline, {best_base['model']} "
                         f"({best_base['MAE_kW']:.4f} kW), on the primary validation set"
                         + (f"; the difference is {'statistically significant' if bb['significant'] else 'NOT statistically significant'} "
                            f"(95% CI [{bb['ci95_low_kW']:+.4f}, {bb['ci95_high_kW']:+.4f}] kW)." if bb else "."))
        else:
            statement = (f"STRONGER BASELINE RECORDED: {best_base['model']} ({best_base['MAE_kW']:.4f} kW) beats the LSTM-{sel} "
                         f"ensemble ({ens_mae:.4f} kW) on the primary validation set. The LSTM remains the project model as required.")
        hz = mt.by_horizon(cmp_p[cmp_p["model"].isin([ens_name, "ridge", "sarima", "seasonal_naive_168h"])])
        hod = mt.by_hour_of_day(cmp_s[cmp_s["model"].isin([ens_name, "ridge", "sarima", "seasonal_naive_168h"])])

        # ---------------------------------------------- reload check (exit criterion)
        reloaded = [lm.load_checkpoint(a.artifact_dir / f"lstm_{sel}_s{s}.pt", device)[0] for s in cfg["seeds"]]
        rel = lm.ensemble_predict_kw(reloaded, T_val, scaler)
        diff = float(np.max(np.abs(rel - ens[sel])))
        vchecks.append(chk(f"V{len(vchecks) + 1}", "reloaded frozen checkpoints reproduce the saved ensemble forecasts",
                           diff <= cfg["reload_tolerance_kw"], f"max diff {diff:.2e} kW (tolerance {cfg['reload_tolerance_kw']} kW)"))
        for nm in [f"lstm_{sel}_s{s}" for s in cfg["seeds"]]:
            m2, meta2 = lm.load_checkpoint(a.artifact_dir / f"{nm}.pt", device)
            d2 = float(np.max(np.abs(lm.predict_z(m2, *T_val[:3]) * scaler["std"] + scaler["mean"] - preds[nm])))
            vchecks.append(chk(f"V{len(vchecks) + 1}", f"{nm} reloads and reproduces its forecasts",
                               d2 <= cfg["reload_tolerance_kw"] and meta2["scaler"]["mean"] == scaler["mean"], f"max diff {d2:.2e} kW"))
        vchecks.append(chk(f"V{len(vchecks) + 1}", "validation never used during training (hold-out inside training split)",
                           pd.Timestamp(cutoff) < samples.loc[samples["split"] == "val", "issue_time"].min()
                           and tr["target_end"].max() < samples.loc[samples["split"] == "val", "target_start"].min()))
        if not all(c["passed"] for c in vchecks):
            raise Stop(2, checks + vchecks)

        # ---------------------------------------------- write predictions (atomic)
        a.pred_dir.mkdir(parents=True, exist_ok=True)
        f_p, f_s = a.pred_dir / "lstm_val_daily.csv", a.pred_dir / "lstm_val_hourly.csv.gz"
        for df, path, comp in ((prim, f_p, None), (sec, f_s, {"method": "gzip", "mtime": 0})):
            out = df.copy()
            for c in ("issue_time", "target_time"):
                out[c] = pd.to_datetime(out[c]).dt.strftime("%Y-%m-%d %H:%M")
            tmp = Path(str(path) + ".tmp")
            out.to_csv(tmp, index=False, float_format=f"%.{DEC}f", lineterminator="\n", compression=comp)
            tmp.replace(path)
        outputs = {}
        for p in (f_p, f_s):
            outputs[str(p)] = sha256(p)
            Path(str(p) + ".sha256").write_text(f"{outputs[str(p)]}  {p.name}\n")

        # ---------------------------------------------- freeze
        frozen = {
            "frozen_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "selected_config": sel, "hyperparameters": cfg["configs"][sel], "seeds": cfg["seeds"],
            "final_model": cfg["selection"]["final_model"], "ensemble_weights": [1 / len(cfg["seeds"])] * len(cfg["seeds"]),
            "checkpoints": {f"lstm_{sel}_s{s}.pt": ck_sha[f"lstm_{sel}_s{s}"] for s in cfg["seeds"]},
            "inputs": {"scaler.json": sha256(a.features / "scaler.json"), "hourly_features.csv": sha256(a.features / "hourly_features.csv"),
                       "samples.csv": sha256(a.features / "samples.csv"), "config/dataset.json": sha256(a.dataset_config),
                       "config/lstm.json": meta["config_sha256"], "config/baselines.json": sha256(a.baselines_config)},
            "evaluation_settings": {"near_zero_kw": ev["near_zero_kw"], "reference_model": ev["reference_model"],
                                    "metrics": ["MAE_kW", "RMSE_kW", "MAPE_pct", "ME_kW"], "test_issue_hour": cfg_ds["window"]["daily_issue_hour"]},
            "validation_primary_MAE_kW": {"ensemble": ens_mae, **{f"seed_{s}": by_cfg[sel]["seed_MAEs_kW"][i] for i, s in enumerate(cfg["seeds"])}},
            "rule": "Step 6 must verify these hashes before reading the test split; any change to the model or settings after this point invalidates the test result.",
        }
        fz = a.artifact_dir / "frozen.json"
        fz.write_text(json.dumps(jsonable(frozen), indent=2) + "\n")
        frozen_sha = sha256(fz)
        Path(str(fz) + ".sha256").write_text(f"{frozen_sha}  frozen.json\n")
        for p in sorted(a.artifact_dir.glob("*.pt")) + [fz]:
            outputs[str(p)] = sha256(p)

        # ---------------------------------------------- tables, figures, report
        m_prim.to_csv(a.report_dir / "metrics_primary_all_runs.csv", index=False, float_format="%.6f")
        table_p.to_csv(a.report_dir / "comparison_primary.csv", index=False, float_format="%.6f")
        table_s.to_csv(a.report_dir / "comparison_secondary.csv", index=False, float_format="%.6f")
        hz.to_csv(a.report_dir / "horizon_mae_primary.csv", float_format="%.6f")
        hod.to_csv(a.report_dir / "hour_of_day_mae_secondary.csv", float_format="%.6f")
        pd.DataFrame(boot).to_csv(a.report_dir / "bootstrap_primary.csv", index=False, float_format="%.6f")
        figs = figures(logs, cfg, hz, hod, a.report_dir)
        meta["runtime_min"] = round((time.time() - t_start) / 60, 1)
        r = jsonable({
            "meta": meta, "config": cfg, "input_checks": checks,
            "holdout": {"cutoff": cutoff, "fit_samples": int(fit_m.sum()), "holdout_samples": int(hold_m.sum())},
            "param_counts": params, "runs": runs,
            "selection": {"selected_config": sel, "ensemble_model": ens_name, "by_config": by_cfg},
            "sets": {"primary_issues": int(prim["issue_time"].nunique()), "secondary_issues": int(sec["issue_time"].nunique())},
            "prediction_files": {"primary": str(f_p), "secondary": str(f_s)},
            "observed_load_file": str(a.observed), "near_zero_kw": ev["near_zero_kw"],
            "metrics": {"primary": m_prim.to_dict("records"), "secondary": m_sec.to_dict("records")},
            "comparison_primary": table_p.to_dict("records"), "comparison_secondary": table_s.to_dict("records"),
            "bootstrap": boot, "statement": statement,
            "horizon_mae": {int(h): row.to_dict() for h, row in hz.round(6).iterrows()},
            "hour_of_day_mae": {int(h): row.to_dict() for h, row in hod.round(6).iterrows()},
            "validity_checks": vchecks, "frozen": frozen, "frozen_sha256": frozen_sha,
            "figures": figs, "outputs": outputs})
        summary = summary_text(r)
        print(summary)
        (a.report_dir / "lstm_summary.txt").write_text(summary + "\n")
        (a.report_dir / "lstm_results.json").write_text(json.dumps(r, indent=2))
        (a.report_dir / "lstm_report.md").write_text(report_md(r, summary))
        print(f"\nWritten: {a.artifact_dir}/ ({len(runs)} checkpoints, logs, frozen.json), {f_p}, {f_s}, {a.report_dir}/")
        return 0
    except Stop as s:
        fail = jsonable({"meta": meta, "status": "FAILED", "exit_code": s.code,
                         "stage": "input checks" if s.code == 1 else "validity checks", "checks": s.checks})
        (a.report_dir / "lstm_failure.json").write_text(json.dumps(fail, indent=2, default=str))
        print(f"STEP 5 STOPPED ({fail['stage']} failed). No predictions or frozen.json were written.", file=sys.stderr)
        for c in s.checks:
            if not c["passed"]:
                print(f"  [FAIL] {c['id']} {c['check']}: {c.get('detail', '')}", file=sys.stderr)
        return s.code


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", type=Path, default=Path("config/lstm.json"))
    ap.add_argument("--dataset-config", type=Path, default=Path("config/dataset.json"))
    ap.add_argument("--baselines-config", type=Path, default=Path("config/baselines.json"))
    ap.add_argument("--baselines-results", type=Path, default=Path("reports/baselines/baselines_results.json"))
    ap.add_argument("--features", type=Path, default=Path("data/features"))
    ap.add_argument("--pred-dir", type=Path, default=Path("predictions"))
    ap.add_argument("--artifact-dir", type=Path, default=Path("artifacts/lstm"))
    ap.add_argument("--report-dir", type=Path, default=Path("reports/lstm"))
    ap.add_argument("--observed", type=Path, default=Path("data/processed/hourly_load.csv"))
    ap.add_argument("--allow-cpu", action="store_true", help="run without a GPU (tests only)")
    return run(ap.parse_args())


if __name__ == "__main__":
    sys.exit(main())
