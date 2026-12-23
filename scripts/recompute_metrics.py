"""Recalculate reported metrics from saved predictions and the observed loads.

    python scripts/recompute_metrics.py reports/baselines/baselines_results.json

Independent of src/loadcast/metrics.py on purpose: the formulas are written out
again here. For every prediction set listed in the results file it
  1. checks the prediction file against its .sha256,
  2. replaces y_true by the observed load_kw read from hourly_load.csv at
     target_time (and checks they agree),
  3. recomputes n, MAE, RMSE, bias and MAPE (same near-zero rule) per model,
  4. compares them with the reported values.
Exit code 0 if everything agrees within 1e-6, otherwise 1.
Works for any later results file with the same "prediction_files"/"metrics" layout (Steps 5-6).
"""
import hashlib
import json
import math
import sys
from pathlib import Path

import pandas as pd

TOL = 1e-6


def sha256(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def recompute(df: pd.DataFrame, near_zero: float) -> dict:
    out = {}
    for model, g in df.groupby("model", sort=False):
        e = (g["y_pred"] - g["y_true"]).tolist()
        y = g["y_true"].tolist()
        n = len(e)
        ape = [abs(err / yt) for err, yt in zip(e, y) if abs(yt) >= near_zero]
        out[model] = {"n": n, "MAE_kW": sum(abs(x) for x in e) / n,
                      "RMSE_kW": math.sqrt(sum(x * x for x in e) / n), "ME_kW": sum(e) / n,
                      "MAPE_pct": 100 * sum(ape) / len(ape) if ape else None,
                      "MAPE_excluded_hours": n - len(ape),
                      "WAPE_pct": 100 * sum(abs(x) for x in e) / sum(abs(v) for v in y)}
    return out


def main() -> int:
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    res = json.loads(Path(sys.argv[1]).read_text())
    cfg = res["config"]
    near_zero = res.get("near_zero_kw", cfg.get("near_zero_kw", cfg.get("evaluation", {}).get("near_zero_kw")))
    if near_zero is None:
        sys.exit("near_zero_kw not found in the results file")
    obs = pd.read_csv(res.get("observed_load_file", "data/processed/hourly_load.csv"),
                      keep_default_na=False, na_values=[""], usecols=["timestamp", "load_kw"])
    obs = obs.set_index("timestamp")["load_kw"]
    ok = True
    for name, path in res["prediction_files"].items():
        sha_file = Path(str(path) + ".sha256")
        sha_ok = sha_file.exists() and sha256(path) == sha_file.read_text().split()[0]
        df = pd.read_csv(path)
        y_obs = obs.reindex(df["target_time"]).to_numpy()
        y_diff = float(abs(pd.Series(y_obs) - df["y_true"]).max())
        df["y_true"] = y_obs
        missing = int(pd.isna(y_obs).sum())
        mine = recompute(df, near_zero)
        print(f"== {name}: {path}  (checksum {'OK' if sha_ok else 'MISMATCH'}, "
              f"max |y_true - observed| {y_diff:.1e} kW, missing observed {missing})")
        ok &= sha_ok and y_diff <= TOL and missing == 0
        print(f"{'model':<22}{'MAE rep':>10}{'MAE new':>10}{'RMSE new':>10}{'MAPE new':>10}{'n':>8}  result")
        for rep in res["metrics"][name]:
            m = mine.get(rep["model"])
            if m is None:
                print(f"{rep['model']:<22} missing from predictions"); ok = False; continue
            agree = m["n"] == rep["n"] and m["MAPE_excluded_hours"] == rep["MAPE_excluded_hours"] and all(
                abs(m[k] - rep[k]) <= TOL for k in ("MAE_kW", "RMSE_kW", "ME_kW", "MAPE_pct", "WAPE_pct")
                if rep.get(k) is not None)
            ok &= agree
            print(f"{rep['model']:<22}{rep['MAE_kW']:>10.6f}{m['MAE_kW']:>10.6f}{m['RMSE_kW']:>10.6f}"
                  f"{m['MAPE_pct']:>10.4f}{m['n']:>8}  {'OK' if agree else 'MISMATCH'}")
    print("\nALL METRICS REPRODUCED" if ok else "\nMISMATCH FOUND")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
