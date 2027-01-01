"""Tests for Step 13 (src/loadcast/evaluation13.py, scripts/evaluate_agents.py): case selection,
pre-registration, the resumable run and the metrics. Fake Claude client, real MCP server, SYNTHETIC evidence."""
import csv
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "tests"))
from loadcast import evaluation13 as ev13  # noqa: E402
from loadcast.agents.controlled import kw, render_reference  # noqa: E402
from test_agents import RoleFake, ev_for, finding, msg, review_msg, tool_round  # noqa: E402
from test_copilot import env  # noqa: E402,F401
from test_evidence import built, evaluated, project  # noqa: E402,F401


def test_selection_rule_on_the_real_pool_size():
    days = [f"D{i:03d}" for i in range(192)]
    p = ev13.load_protocol()
    p = json.loads(json.dumps(p))
    p["cases"]["excluded_development_days"] = ["D000", "D100", "D191"]
    cases = ev13.select_cases(days, p)
    picked = [c["forecast_day"] for c in cases]
    assert len(picked) == 30 == len(set(picked)) and not {"D000", "D100", "D191"} & set(picked)
    assert picked[0] == "D001" and picked[-1] == "D190"
    assert ev13.select_cases(days, p) == cases


def test_protocol_matches_the_decisions():
    p = ev13.load_protocol()
    assert p["cases"]["n"] == 30 and p["cases"]["issue_time"] == "00:00"
    assert p["cases"]["excluded_development_days"] == ["2010-04-24", "2010-08-30", "2010-11-25"]
    assert "id" in p["metrics"]["primary"]["excluded_kinds"] and "id" not in p["metrics"]["primary"]["numerical_claim_kinds"]
    assert p["cache_mode"] == "refresh" and p["revision_uses_reviewer"] == "sonnet"
    assert [r["model"] for r in p["reviewers"]] == ["claude-sonnet-5-6", "claude-haiku-5-5"]


@pytest.fixture()
def setup(env, tmp_path):
    b, st, _ = env
    p = json.loads(json.dumps(ev13.load_protocol()))
    p["cases"]["n"] = 3
    p["cases"]["excluded_development_days"] = [st.days[0]]
    p["output_dir"] = str(tmp_path / "eval13")
    return b, st, p, tmp_path


def scripted(st, days):
    ex, rv = [], []
    for k, d in enumerate(days):
        e = ev_for(st, d)
        fc = e[0]["result"]["forecast"]
        text = render_reference(e)
        if k == 1:  # a wrong peak: one numeric mismatch
            text = text.replace(f"- Peak load: {kw(fc['peak_kw'])} kW", f"- Peak load: {kw(fc['peak_kw'] + 0.3)} kW", 1)
        if k == 2:  # a non-numeric unsupported cause
            text = text.replace("- SHAP values show how", "- The load is high because of cooking.\n- SHAP values show how", 1)
        ex += [tool_round(d), msg([("text", text)], "end_turn"), msg([("text", render_reference(e))], "end_turn")]
        f_cook = [finding("unsupported_causality", "The load is high because of cooking.")] if k == 2 else []
        f_num = [finding("unsupported_claim", f"Peak load: {kw(fc['peak_kw'] + 0.3)} kW")] if k == 1 else []
        rv += [review_msg("REVISION_REQUIRED" if (f_cook or f_num) else "PASS", f_cook + f_num)] * 2
    return RoleFake(ex, rv)


def test_manifest_preregistration_and_run(setup):
    b, st, p, tmp = setup
    with pytest.raises(ev13.ProtocolError, match="no pre-registration"):
        ev13.run(b, p, client=RoleFake([], []))
    r = ev13.write_manifest(b, p)
    days = [c["forecast_day"] for c in r["manifest"]["cases"]]
    assert len(days) == 3 == len(set(days)) and st.days[0] not in days
    assert set(r["preregistration"]["file_sha256"]) == set(p["preregistered_files"])
    with pytest.raises(ev13.ProtocolError, match="written once"):
        ev13.write_manifest(b, p)
    fake = scripted(st, days)
    kw_ = dict(client=fake, ledger_path=tmp / "l.jsonl", cache_dir=tmp / "c", dotenv_path=tmp / "none", log=lambda *a: None)
    state = ev13.run(b, p, **kw_)
    assert all(set(c["steps"]) == {"explain", "review:haiku", "review:sonnet", "revise"} for c in state["cases"].values())
    roles = [role for role, _ in fake.requests]
    assert roles.count("reviewer") == 6 and roles.count("explainer") == 9
    models = [r["model"] for role, r in fake.requests if role == "reviewer"]
    assert models[:2] == ["claude-haiku-5-5", "claude-sonnet-5-6"]
    rev_req = [r for role, r in fake.requests if role == "explainer" and "tools" not in r]
    assert len(rev_req) == 3 and all("<findings>" in r["messages"][0]["content"] for r in rev_req)
    # resumable: nothing is called again
    again = RoleFake([], [])
    ev13.run(b, p, **{**kw_, "client": again})
    assert again.requests == []
    led = [json.loads(l) for l in (tmp / "l.jsonl").read_text().splitlines()]
    assert {x["purpose"] for x in led} == {"eval13"} and {x["cache"] for x in led} == {"refresh"}

    res = ev13.report(b, p)
    pr = res["primary"]
    assert res["cases_done"] == 3 and pr["mismatches"] == 1 and pr["incorrect"] == 1
    assert pr["rate_pct"] == round(100 / pr["claims"], 2) and pr["ci95_pct"][0] <= pr["rate_pct"] <= pr["ci95_pct"][1]
    assert res["identifiers"]["claims"] == 9 and res["identifiers"]["mismatches"] == 0
    for lab in ("sonnet", "haiku"):
        s = res["reviewer_non_numeric_unsupported"][lab]
        assert s["reviewed"] == 3 and s["non_numeric_unsupported"] == 1 and s["drafts_with_nnu"] == 1
        assert s["findings"] == 2
    assert res["after_revision"]["drafts"] == 3 and res["after_revision"]["mismatches"] == 0
    assert "SEPARATE RESULT" in res["after_revision"]["label"]
    out = Path(p["output_dir"])
    tpl = list(csv.DictReader((out / "audit_template.csv").open()))
    assert len(tpl) == 1 and tpl[0]["status"] == "incorrect"
    tpl[0]["audit_label"] = "explainer_error"
    with (out / "audit.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(tpl[0]))
        w.writeheader()
        w.writerows(tpl)
    res2 = ev13.report(b, p, out / "audit.csv")
    assert res2["audit"]["explainer_errors"] == 1 and res2["audit"]["verifier_precision_pct"] == 100.0
    assert "Primary" in (out / "results.md").read_text()


def test_changed_files_after_preregistration_are_refused(setup):
    b, st, p, tmp = setup
    ev13.write_manifest(b, p)
    m = Path(p["output_dir"]) / "manifest.json"
    m.write_text(m.read_text().replace("C01", "C99"))
    with pytest.raises(ev13.ProtocolError, match="manifest.json changed"):
        ev13.check_preregistration(b, p)


def test_bootstrap_is_reproducible():
    pairs = [(0, 80), (2, 90), (1, 85), (0, 70)]
    assert ev13.bootstrap_ci(pairs, 2000) == ev13.bootstrap_ci(pairs, 2000)
