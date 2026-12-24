"""Tests for Step 7 (src/loadcast/evidence.py, scripts/build_evidence.py) on the SYNTHETIC
end-to-end project built by tests/test_evaluate.py (dataset -> ... -> one-time test scoring)."""
import copy
import json
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "tests"))
from loadcast import dataset as ds  # noqa: E402
from loadcast import evidence as evm  # noqa: E402
from loadcast import trees as tr  # noqa: E402
from test_evaluate import evaluated, project  # noqa: E402,F401  (reuse the module-scoped pipeline)

CFG = json.loads((ROOT / "config" / "evidence.json").read_text())


def build(b, cfg_path, extra=()):
    return subprocess.run([sys.executable, str(ROOT / "scripts" / "build_evidence.py"), "--config", str(cfg_path),
                           "--project-config", str(b / "config/project.json"), "--features", str(b / "features"),
                           "--observed", str(b / "processed/hourly_load.csv"), "--tree-dir", str(b / "artifacts/trees"),
                           "--trees-results", str(b / "reports/trees/trees_results.json"), "--test-lock", str(b / "artifacts/test_lock.json"),
                           "--pred-dir", str(b / "predictions"), "--out-dir", str(b / "evidence"), "--report-dir", str(b / "reports/evidence"),
                           *extra], capture_output=True, text=True)


@pytest.fixture(scope="module")
def built(evaluated):
    b, _ = evaluated
    ft, samples, _ = ds.load_built(b / "features")
    cfg = copy.deepcopy(CFG)
    cfg["expected_days"] = len(tr.issue_days(samples, "test"))
    cfg["checks"]["perturbation_days"] = 3
    (b / "config/evidence.json").write_text(json.dumps(cfg))
    r = build(b, b / "config/evidence.json")
    assert r.returncode == 0, r.stdout[-3000:] + r.stderr[-3000:]
    res = json.loads((b / "reports/evidence/evidence_results.json").read_text())
    recs = {p.stem: json.loads(p.read_text()) for p in sorted((b / "evidence/test").glob("*.json"))}
    return b, cfg, res, recs


def test_all_checks_and_one_record_per_day(built):
    b, cfg, res, recs = built
    assert all(c["passed"] for c in res["integrity_checks"] + res["validity_checks"])
    assert len(recs) == cfg["expected_days"] == len(pd.read_csv(b / "evidence/index.csv"))
    assert (b / "evidence/actuals_test.csv").exists()


def test_records_hold_no_actuals_of_the_day(built):
    _, _, _, recs = built
    txt = json.dumps(recs)
    assert "actual" not in txt.replace("actual minus predicted", "").replace("actual load", "")
    for rec in recs.values():
        assert rec["information_cutoff"] < rec["issue_time"]
        assert rec["recent_load"]["window_end"] == rec["information_cutoff"]


def test_shap_identity_and_structure(built):
    _, _, _, recs = built
    for rec in recs.values():
        s = rec["shap"]
        assert len(s["daily_mean_contributions"]) == 23 and len(s["top_features"]) == 5 and len(s["groups"]) == 5
        total = s["base_value_kw"] + sum(c["contribution_kw"] for c in s["daily_mean_contributions"])
        assert abs(total - rec["forecast"]["mean_kw"]) <= 0.013          # rounding of 24 values to 3 decimals
        detail = np.array(s["detail"]["hourly_contributions_kw"]).sum(axis=1) + np.array(s["detail"]["hourly_base_kw"])
        assert np.allclose(detail, [h["load_kw"] for h in rec["forecast"]["hourly"]], atol=6e-4)


def test_forecast_band_and_residual_windows(built):
    _, cfg, _, recs = built
    for rec in recs.values():
        hrs = rec["forecast"]["hourly"]
        assert len(hrs) == 24 and all(h["band_p10_kw"] <= h["band_p90_kw"] for h in hrs)
        assert all(h["band_p10_kw"] >= 0 for h in hrs)                                   # clipped at 0 kW (v1.1)
        assert bool(rec["forecast"]["band_clipped_hours"]) == ("BAND_CLIPPED_AT_ZERO" in rec["flags"])
        assert "BAND_BELOW_ZERO" not in rec["flags"]
        assert rec["forecast"]["peak_kw"] == max(h["load_kw"] for h in hrs)
        for w in cfg["residual_windows_days"]:
            blk = rec["historical_residuals"][f"last_{w}_days"]
            assert blk["days_available"] <= w
            if blk["days_available"] < w:
                assert f"RESIDUAL_WINDOW_{w}D_INCOMPLETE" in rec["flags"]


def test_sensitivity_matches_manual_recompute(built):
    b, cfg, _, recs = built
    import catboost
    fz = json.loads((b / "artifacts/trees/frozen.json").read_text())
    models = []
    for f in fz["members"]:
        m = catboost.CatBoostRegressor()
        m.load_model(str(b / "artifacts/trees" / f))
        models.append(m)
    ft, _, _ = ds.load_built(b / "features")
    day = pd.Timestamp(sorted(recs)[-1])
    x = ft["load_input_kw"]
    h = x.loc[day - pd.Timedelta(hours=168): day - pd.Timedelta(hours=1)].to_numpy()
    h2 = h.copy()
    h2[-24:] = x.loc[day - pd.Timedelta(hours=192): day - pd.Timedelta(hours=169)].to_numpy()
    f1 = np.mean([tr.predict(m, tr.day_features(h, day)) for m in models], axis=0)
    f2 = np.mean([tr.predict(m, tr.day_features(h2, day)) for m in models], axis=0)
    s = recs[f"{day:%Y-%m-%d}"]["sensitivity_test"]
    assert abs(s["mean_change_kw"] - round(f2.mean() - f1.mean(), 3)) <= 1e-9


def test_error_band_from_validation_only(built):
    b, cfg, _, recs = built
    val = pd.read_csv(b / "predictions/trees_val_daily.csv")
    val = val[val["model"] == "catboost_ensemble"]
    band = evm.error_band(val, cfg["error_band"]["quantiles"])
    rec = recs[sorted(recs)[0]]
    h0 = rec["forecast"]["hourly"][0]
    raw_lo = h0["load_kw"] + round(band.loc[0, 0.1], 3)
    assert abs(h0["band_p10_kw"] - max(raw_lo, 0.0)) <= 0.0015


def test_stops_if_committed_test_forecasts_changed(built, tmp_path):
    b, cfg, _, _ = built
    c = tmp_path / "c"
    shutil.copytree(b, c, ignore=shutil.ignore_patterns("evidence", "reports"))
    (c / "reports/trees").mkdir(parents=True)
    shutil.copy(b / "reports/trees/trees_results.json", c / "reports/trees/trees_results.json")
    p = c / "predictions/test_daily.csv"
    p.write_text(p.read_text().replace("catboost_ensemble", "catboost_ensemblX", 1))
    lock = json.loads((c / "artifacts/test_lock.json").read_text())
    lock["outputs"] = {str(c / "predictions" / Path(k).name): v for k, v in lock["outputs"].items()}
    (c / "artifacts/test_lock.json").write_text(json.dumps(lock))
    r = build(c, c / "config/evidence.json")
    assert r.returncode == 1 and not (c / "evidence").exists()


def test_band_clipping_is_applied_and_flagged(built):
    b, cfg, _, recs = built
    import catboost
    fz = json.loads((b / "artifacts/trees/frozen.json").read_text())
    models = []
    for f in fz["members"]:
        m = catboost.CatBoostRegressor()
        m.load_model(str(b / "artifacts/trees" / f))
        models.append(m)
    ft, samples, _ = ds.load_built(b / "features")
    day = tr.issue_days(samples, "test")[0]
    band = pd.DataFrame({0.1: [-50.0] * 24, 0.9: [0.5] * 24}, index=range(24))   # forces a negative lower edge
    past = pd.DataFrame(columns=["issue_time", "target_time", "y_true", "y_pred"])
    meta = {"model": {}, "caveats": [], "sources": {}}
    rec, _, _ = evm.build_record(day, ft["load_input_kw"], ft["input_filled"], models, past, band, cfg, meta)
    assert all(h["band_p10_kw"] == 0.0 for h in rec["forecast"]["hourly"])
    assert len(rec["forecast"]["band_clipped_hours"]) == 24 and "BAND_CLIPPED_AT_ZERO" in rec["flags"]
    assert rec["forecast"]["hours_outside_own_band"] == []        # judged on the unclipped band
