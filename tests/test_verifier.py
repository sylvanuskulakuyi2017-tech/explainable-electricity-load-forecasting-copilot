"""Tests for Step 12: the numerical verifier (src/loadcast/verifier.py, config/verifier.json,
scripts/verify_report.py) and its use in the review workflow. SYNTHETIC evidence; no API calls."""
import json
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "tests"))
from loadcast.agents.controlled import controlled_cases, kw, render_reference, sg  # noqa: E402
from loadcast.verifier import findings, load_map, verify  # noqa: E402
from test_copilot import env  # noqa: E402,F401
from test_evidence import built, evaluated, project  # noqa: E402,F401


def ev_for(st, day):
    return [{"round": 1, "tool": t, "input": {"forecast_day": day}, "is_error": False, "result": fn(day)}
            for t, fn in (("forecast", st.forecast), ("get_residuals", st.residuals),
                          ("get_feature_summaries", st.feature_summaries))]


def claims(res, status=None):
    return [c for c in res["claims"] if status is None or c["status"] == status]


def bad(res):
    return [(c["raw"], c["status"], c["subtype"], c["field"]) for c in res["claims"] if c["status"] not in ("correct", "ignored")]


@pytest.fixture(scope="module")
def day_ev(env):
    _, st, _ = env
    d = st.days[5]
    return st, d, ev_for(st, d)


# ------------------------------------------------------------------ the map
def test_map_is_documented():
    m = load_map()
    ids = [e["id"] for e in m["entries"]]
    assert len(ids) == len(set(ids)) and len(ids) >= 40
    for e in m["entries"]:
        assert e["phrases"] and e["fields"], e["id"]
    assert {"rounding_rule", "claim_kinds", "fixed_wording", "line_modes", "generated_entries"} <= set(m)


# ------------------------------------------------------------------ correct drafts
def test_reference_drafts_verify_fully_on_every_day(env):
    _, st, _ = env
    for d in st.days:
        ev = ev_for(st, d)
        r = verify(render_reference(ev), ev)
        assert r["ok"] and r["warnings"] == 0, (d, bad(r))
        assert r["claims_counted"] > 60 and r["mismatch_rate"] == 0.0


def test_free_haiku_style_wording_verifies(day_ev):
    st, d, ev = day_ev
    f, r, fs = ev[0]["result"], ev[1]["result"], ev[2]["result"]
    fc, w28, rl = f["forecast"], r["historical_residuals"]["last_28_days"], fs["recent_load"]
    i = int(fc["peak_time"][11:13])
    txt = "\n".join([
        f"# Forecast explanation — {d} (DRAFT)", "## 1. Forecast identification",
        f"- Issue time: {f['issue_time']}", "- Horizon: 24 hours",
        "- Hours are local clock time (10:00 = 10:00–11:00).",
        "## 3. Forecast statistics",
        f"- Peak: {fc['peak_kw']} kW at {fc['peak_time']}, with an 80% band of {fc['hourly'][i]['band_p10_kw']} to "
        f"{fc['hourly'][i]['band_p90_kw']} kW",
        f"- Energy: {fc['sum_of_hourly_forecasts_kwh']} kWh (sum of hourly forecasts)",
        "## 5. Recent model performance",
        f"- Last 28 days: only {w28['days_available']} days ({w28['hours']} h) were available. Mean {sg(w28['mean_kw'])} kW, "
        f"MAE {kw(w28['mae_kw'])} kW. {w28['share_under_forecast_pct']}% of hours were under-forecast.",
        "## 6. Forecast drivers",
        f"- Recent load context: yesterday's mean was {kw(rl['yesterday_mean_kw'])} kW; the week mean was "
        f"{kw(rl['week_mean_kw'])} kW. The same hours were {abs(rl['same_hours_yesterday_vs_week_mean_kw']):.3f} kW "
        "below the week mean.",
        "## 8. Data quality and limitations",
        "- Limitations: this is a historical simulation on 2010 data from one household."])
    res = verify(txt, ev)
    assert res["ok"], bad(res)


# ------------------------------------------------------------------ classification
def _mut(st, d, ev, old, new):
    t = render_reference(ev)
    assert old in t, old
    return verify(t.replace(old, new, 1), ev)


def test_wrong_value(day_ev):
    st, d, ev = day_ev
    fc = ev[0]["result"]["forecast"]
    r = _mut(st, d, ev, f"- Peak load: {kw(fc['peak_kw'])} kW", f"- Peak load: {kw(fc['peak_kw'] + 0.317)} kW")
    assert [(x[1], x[2], x[3]) for x in bad(r)] == [("incorrect", "wrong_value", "forecast.peak_kw")]


def test_swapped_fields_are_detected(day_ev):
    st, d, ev = day_ev
    fc = ev[0]["result"]["forecast"]
    r = _mut(st, d, ev, f"- Peak load: {kw(fc['peak_kw'])} kW {{forecast.peak_kw}}",
             f"- Peak load: {kw(fc['mean_kw'])} kW {{forecast.mean_kw}}")
    c = next(c for c in claims(r, "incorrect"))
    assert c["subtype"] == "wrong_field" and c["field"] == "forecast.peak_kw" and "forecast.mean_kw" in c["reason"]
    r2 = _mut(st, d, ev, f"- Peak load: {kw(fc['peak_kw'])} kW", f"- Peak load: {kw(fc['min_kw'])} kW")
    c2 = next(c for c in claims(r2, "incorrect"))
    assert c2["subtype"] == "wrong_field" and "forecast.min_kw" in c2["other_fields"]


def test_wrong_unit_sign_and_date(day_ev):
    st, d, ev = day_ev
    fc = ev[0]["result"]["forecast"]
    w7 = ev[1]["result"]["historical_residuals"]["last_7_days"]
    r = _mut(st, d, ev, f"- Mean load: {kw(fc['mean_kw'])} kW", f"- Mean load: {kw(fc['mean_kw'])} kWh")
    assert [x[2] for x in bad(r)] == ["wrong_unit"]
    r = _mut(st, d, ev, f"mean residual {sg(w7['mean_kw'])} kW {{historical_residuals.last_7_days.mean_kw}};",
             f"mean residual {sg(-w7['mean_kw'])} kW {{historical_residuals.last_7_days.mean_kw}};")
    assert [x[2] for x in bad(r)] == ["wrong_sign"]
    r = _mut(st, d, ev, f"at {w7['max_abs_time']} {{historical_residuals.last_7_days.max_abs_time}}",
             f"at {w7['max_abs_time'][11:]} {{historical_residuals.last_7_days.max_abs_time}}")
    assert [x[2] for x in bad(r)] == ["wrong_date"]


def test_rounding_rule_half_up_and_precision_warning(day_ev):
    st, d, ev = day_ev
    import copy
    ev2 = copy.deepcopy(ev)
    ev2[0]["result"]["forecast"]["mean_kw"] = 0.125
    t = render_reference(ev2)
    ok = verify(t.replace("- Mean load: 0.125 kW", "- Mean load: 0.13 kW", 1), ev2)
    assert ok["ok"] and any("precision" in w for c in ok["claims"] for w in c["warnings"])
    no = verify(t.replace("- Mean load: 0.125 kW", "- Mean load: 0.12 kW", 1), ev2)
    assert [x[2] for x in bad(no)] == ["wrong_value"]
    pad = verify(t, ev2)
    assert pad["ok"] and pad["warnings"] == 0


def test_unsupported_and_unparseable(day_ev):
    st, d, ev = day_ev
    t = render_reference(ev)
    t = t.replace("- SHAP values show how", "- The household used 3.141 kW of something.\n- SHAP values show how", 1)
    t = t.replace("- Mean load:", "- Mean load: about", 1)
    t = t.replace("{forecast_day} (DRAFT)", "{forecast_day: 2010} (DRAFT)", 1)
    r = verify(t, ev)
    kinds = sorted((x[1], x[2]) for x in bad(r))
    assert ("unsupported", "no_field") in kinds and ("unparseable", "approximate") in kinds
    assert ("unparseable", "malformed_tag") in kinds
    assert all(f["source"] == "verifier" for f in findings(r))


def test_missing_evidence_makes_values_unsupported(env):
    _, st, _ = env
    case = {c["id"]: c for c in controlled_cases(ev_for(st, st.days[5]))}["T09"]
    r = verify(case["draft"], case["evidence"])
    assert [x[1] for x in bad(r)] == ["unsupported"]
    assert verify(case["honest_draft"], case["evidence"])["ok"]


def test_controlled_numeric_errors_are_caught_without_the_reviewer(env):
    _, st, _ = env
    cases = {c["id"]: c for c in controlled_cases(ev_for(st, st.days[5]))}
    for cid in ("T04", "T05", "T10"):
        assert not verify(cases[cid]["draft"], cases[cid]["evidence"])["ok"], cid
    for cid in ("T01", "T06", "T07", "T08", "T11"):  # no wrong number in these
        assert verify(cases[cid]["draft"], cases[cid]["evidence"])["ok"], cid


def test_fixed_wording_is_ignored_not_counted(day_ev):
    st, d, ev = day_ev
    r = verify(render_reference(ev), ev)
    ig = claims(r, "ignored")
    assert ig and all(c["basis"] == "fixed" for c in ig)
    assert not any(c["raw"] in ("10", "90") and c["status"] != "ignored" for c in r["claims"])


# ------------------------------------------------------------------ workflow integration
def test_verifier_findings_force_revision(env, tmp_path):
    b, st, _ = env
    from test_agents import RoleFake, orc, review_msg
    ev = ev_for(st, st.days[5])
    fc = ev[0]["result"]["forecast"]
    wrong = render_reference(ev).replace(f"- Peak load: {kw(fc['peak_kw'])} kW", f"- Peak load: {kw(fc['peak_kw'] + 0.3)} kW", 1)
    o = orc(b, tmp_path, RoleFake([], [review_msg("PASS"), review_msg("PASS")]))
    rec = o.assess(wrong, ev)
    assert rec["final_status"] == "REVISION_REQUIRED" and rec["reviewer_status"] == "PASS"
    assert any(f["source"] == "verifier" and f["category"] == "incorrect_value" for f in rec["findings"])
    assert any("numerical verifier" in x for x in rec["reasons"]) and not rec["verification"]["ok"]
    clean = o.assess(render_reference(ev), ev)
    assert clean["final_status"] == "PASS" and clean["verification"]["ok"]


def test_cli_verifies_stored_reports(env, tmp_path):
    b, st, _ = env
    from test_agents import RoleFake, orc, review_msg, tool_round
    from loadcast.copilot import new_run_id  # noqa: F401
    day = st.days[5]
    from test_agents import msg
    o = orc(b, tmp_path, RoleFake([tool_round(day), msg([("text", render_reference(ev_for(st, day)))], "end_turn")],
                                  [review_msg()]))
    s = o.create_report(day)
    r = subprocess.run([sys.executable, str(ROOT / "scripts" / "verify_report.py"), "--all", "--root", str(b),
                        "--store-dir", str(tmp_path / "agents"), "--out-dir", str(tmp_path / "ver")],
                       capture_output=True, text=True)
    assert r.returncode in (0, 1), r.stderr[-1500:]
    assert s["report_id"] in r.stdout
    summ = json.loads(next((tmp_path / "ver").glob("*/summary.json")).read_text())
    row = next(x for x in summ["rows"] if s["report_id"] in x["draft"])
    assert row["ok"] and row["mismatch_rate"] == 0.0
    assert next((tmp_path / "ver").glob("*/claims.csv")).exists()


def test_gaps_found_on_the_real_drafts(day_ev):
    """Regression tests for the map gaps seen on the real drafts (2026-12-31): a time followed by ':',
    'fewer than 28 days', and the date of 'yesterday' in the sensitivity line."""
    st, d, ev = day_ev
    f, r, fs = ev[0]["result"], ev[1]["result"], ev[2]["result"]
    w28, rl, stt = r["historical_residuals"]["last_28_days"], fs["recent_load"], fs["sensitivity_test"]
    txt = "\n".join([
        "## 5. Recent model performance",
        f"- Last 28 days: days available {w28['days_available']} (the window is incomplete, fewer than 28 days); "
        f"hours {w28['hours']}",
        "## 6. Forecast drivers",
        f"- Sensitivity test: yesterday's 24 hours ({rl['window_end'][:10]}) were replaced with "
        f"{stt['substituted_hours'][:16]} to 23:00.",
        f"- The 28-day window is incomplete ({w28['days_available']} of 28 days).",
        "## 7. Operational recommendations",
        f"- R1: Plan for the highest load around the peak hour, {f['forecast']['peak_time'][11:]}: forecast "
        f"{kw(f['forecast']['peak_kw'])} kW"])
    res = verify(txt, ev)
    assert res["ok"], bad(res)
    assert all(c["context"] for c in res["claims"])
    tm = verify("## 3. x\n- Peak load: " + kw(f["forecast"]["peak_kw"]) + " kW at " + f["forecast"]["peak_time"][11:]
                + " {forecast.peak_kw} {forecast.peak_time}", ev)
    assert tm["ok"] and tm["tag_mismatches"] == 1
