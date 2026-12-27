"""Tests for Step 10: the forecast-report Agent Skill, its loading into Claude's system prompt, the
report structure check and scripts/explain_forecast.py. Fake Claude client, real MCP server,
SYNTHETIC evidence (tests/test_evidence.py)."""
import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "tests"))
sys.path.insert(0, str(ROOT / "scripts"))
from loadcast.copilot import run_copilot  # noqa: E402
from loadcast.skill import (DRAFT_LINE, HEADINGS, TAG_RE, SkillError, check_report, load_skill,  # noqa: E402
                            merge_evidence, resolve, strip_tags, _MISSING)
from test_copilot import FakeClient, env, msg  # noqa: E402,F401
from test_evidence import built, evaluated, project  # noqa: E402,F401

SKILL = ROOT / "skills" / "forecast-report" / "SKILL.md"


def evidence_for(st, day):
    return [{"round": 1, "tool": "forecast", "input": {"forecast_day": day}, "is_error": False, "result": st.forecast(day)},
            {"round": 1, "tool": "get_residuals", "input": {"forecast_day": day}, "is_error": False, "result": st.residuals(day)},
            {"round": 1, "tool": "get_feature_summaries", "input": {"forecast_day": day}, "is_error": False,
             "result": st.feature_summaries(day)}]


def good_report(st, day):
    f, r, fs = st.forecast(day), st.residuals(day), st.feature_summaries(day)
    fc = f["forecast"]
    i = int(fc["peak_time"][11:13])
    w = r["historical_residuals"]["last_28_days"]
    return "\n".join([
        f"# Forecast explanation — {day} {{forecast_day}} (DRAFT)", "",
        HEADINGS[0], f"- Forecast day {day} {{forecast_day}}, issued {f['issue_time']} {{issue_time}}, information cutoff "
        f"{f['information_cutoff']} {{information_cutoff}}, horizon {f['horizon_hours']} hours {{horizon_hours}}, "
        f"model {f['model']} {{model}}. Hours are naive local clock time; each label is the start of its hour.", "",
        HEADINGS[1], f"The mean forecast is {fc['mean_kw']:.3f} kW {{forecast.mean_kw}}, peaking at {fc['peak_time'][11:]} "
        f"{{forecast.peak_time}}.", "",
        HEADINGS[2], f"- Mean load: {fc['mean_kw']:.3f} kW {{forecast.mean_kw}}",
        f"- Peak load: {fc['peak_kw']:.3f} kW {{forecast.peak_kw}} at {fc['peak_time'][11:]} {{forecast.peak_time}}",
        f"- Sum of hourly forecasts: {fc['sum_of_hourly_forecasts_kwh']:.3f} kWh {{forecast.sum_of_hourly_forecasts_kwh}}; "
        "the model forecasts median-like hours, so this sum tends to underestimate the day's energy.", "",
        HEADINGS[3], f"- The empirical 10–90% band from validation errors (nominal {f['error_band']['nominal_coverage_pct']}% "
        f"{{error_band.nominal_coverage_pct}}) at the peak hour: {fc['hourly'][i]['band_p10_kw']:.3f} kW "
        f"{{forecast.hourly[{i}].band_p10_kw}} to {fc['hourly'][i]['band_p90_kw']:.3f} kW {{forecast.hourly[{i}].band_p90_kw}}.", "",
        HEADINGS[4], f"- Last 28 days: {w['days_available']} days {{historical_residuals.last_28_days.days_available}} available.",
        f"- {f['caveats'][5]} {{caveats[5]}}", "",
        HEADINGS[5], f"- Base value {fs['shap']['base_value_kw']:.3f} kW {{shap.base_value_kw}}. SHAP values show how the "
        "model used its inputs, not real-world causes.", "",
        HEADINGS[6], f"- R1: plan for the peak around {fc['peak_time'][11:]} {{forecast.peak_time}}.", "",
        HEADINGS[7], "- Flags: " + ", ".join(f["flags"]) + ".", "",
        HEADINGS[8], DRAFT_LINE, f"Forecast ID {f['forecast_id']} {{forecast_id}}, evidence {f['source']['file']} "
        f"{{source.file}}, SHA-256 {f['source']['sha256']} {{source.sha256}}."])


# ------------------------------------------------------------------ the skill file
def test_skill_loads_and_is_valid():
    s = load_skill(SKILL)
    assert s.name == "forecast-report" and s.version == "1.3.0" and len(s.description) <= 1024
    assert s.sha256 == __import__("hashlib").sha256(SKILL.read_bytes()).hexdigest()
    assert not s.body.startswith("---")


def test_skill_defines_every_flag_the_evidence_builder_can_raise():
    src = (ROOT / "src" / "loadcast" / "evidence.py").read_text()
    flags = set(re.findall(r'flags\.append\("([A-Z_0-9]+)"\)', src))
    windows = json.loads((ROOT / "config" / "evidence.json").read_text())["residual_windows_days"]
    flags |= {f"RESIDUAL_WINDOW_{w}D_INCOMPLETE" for w in windows}
    body = load_skill(SKILL).body
    assert flags and all(f"| {f} |" in body for f in flags), sorted(f for f in flags if f"| {f} |" not in body)


def test_tags_named_in_the_skill_exist_in_the_tool_results(env):
    _, st, _ = env
    ev = merge_evidence(evidence_for(st, st.days[4]))
    body = load_skill(SKILL).body.replace("[i]", "[0]")
    tags = set(TAG_RE.findall(body)) - {"the"}
    assert len(tags) > 15
    def exists(t):  # an index into a list that is empty on this synthetic day still names a real field
        return resolve(t, ev) is not _MISSING or ("[" in t and isinstance(resolve(t[:t.rindex("[")], ev), list))
    bad = sorted(t for t in tags if not exists(t))
    assert not bad, bad


@pytest.mark.parametrize("change,msg", [
    (lambda t: t.replace("name: forecast-report", "name: Forecast_Report"), "lowercase"),
    (lambda t: t.replace("### 7. Operational recommendations", "### 7. Advice"), "Operational recommendations"),
    (lambda t: t.replace("| SENSITIVITY_UNAVAILABLE |", "| SENS |"), "SENSITIVITY_UNAVAILABLE"),
    (lambda t: t.replace(DRAFT_LINE, "Status: draft"), "DRAFT status line"),
    (lambda t: t.split("---\n", 2)[2], "frontmatter"),
    (lambda t: t.replace('  version: "1.3.0"\n', ""), "metadata.version"),
])
def test_invalid_skill_is_refused(tmp_path, change, msg):
    p = tmp_path / "forecast-report" / "SKILL.md"
    p.parent.mkdir()
    p.write_text(change(SKILL.read_text()))
    with pytest.raises(SkillError, match=msg):
        load_skill(p)


# ------------------------------------------------------------------ the structure check
def test_check_accepts_a_compliant_report(env):
    _, st, _ = env
    day = st.days[4]
    c = check_report(good_report(st, day), evidence_for(st, day))
    assert c["ok"], c["errors"]
    assert c["kind"] == "report" and c["tags"] > 15 and c["unknown_tags"] == []
    assert "{" not in strip_tags(good_report(st, day))


@pytest.mark.parametrize("mutate,msg", [
    (lambda t: t.replace(HEADINGS[5] + "\n", ""), "missing sections: 6. Forecast drivers"),
    (lambda t: t.replace(HEADINGS[1], "##TMP").replace(HEADINGS[2], HEADINGS[1]).replace("##TMP", HEADINGS[2]), "order"),
    (lambda t: t.replace(DRAFT_LINE, "Draft."), "DRAFT status line"),
    (lambda t: t + "\n**Status: APPROVED.**", "exactly one status line"),
    (lambda t: t.replace("{shap.base_value_kw}", "{shap.base_kw}"), "do not name a field"),
    (lambda t: t.replace("Sum of hourly forecasts", "Daily energy"), "forbidden wording 'daily energy'"),
    (lambda t: t.replace("{source.sha256}", ""), "lacks the tag {source.sha256}"),
    (lambda t: t.replace("(DRAFT)", ""), "first line"),
    (lambda t: "## 0. Preface\n" + t, "first line"),
    (lambda t: TAG_RE.sub("", t), "no evidence tags"),
])
def test_check_finds_structural_errors(env, mutate, msg):
    _, st, _ = env
    day = st.days[4]
    c = check_report(mutate(good_report(st, day)), evidence_for(st, day))
    assert not c["ok"] and any(msg in e for e in c["errors"]), c["errors"]


def test_no_report_rules(env):
    _, st, _ = env
    day = st.days[4]
    err = [{"round": 1, "tool": "forecast", "input": {}, "is_error": True, "result": "no forecast for 2030-01-01"}]
    assert check_report("NO REPORT: no forecast for 2030-01-01", err)["ok"]
    assert not check_report("NO REPORT: none", evidence_for(st, day))["ok"]
    assert not check_report(good_report(st, day), err)["ok"]


# ------------------------------------------------------------------ integration (S10)
def report_script(st, day):
    return [msg([("tool_use", "a", "forecast", {"forecast_day": day}), ("tool_use", "b", "get_residuals", {"forecast_day": day}),
                 ("tool_use", "c", "get_feature_summaries", {"forecast_day": day})], "tool_use"),
            msg([("text", good_report(st, day))], "end_turn")]


def test_application_loads_the_skill_into_claudes_system_prompt(env, tmp_path):
    b, st, cfg = env
    day = st.days[4]
    fake = FakeClient(report_script(st, day))
    res = run_copilot("Write the report.", b, client=fake, ledger_path=tmp_path / "l.jsonl", cache_dir=tmp_path / "c",
                      dotenv_path=tmp_path / "none")
    skill = load_skill(SKILL)
    sysp = fake.requests[0]["system"]
    assert sysp.startswith(cfg["system_prompt"]) and skill.body in sysp and '<skill name="forecast-report" version="1.3.0">' in sysp
    assert res["skill"] == skill.info()
    assert check_report(res["text"], res["evidence"])["ok"]


def test_a_changed_skill_changes_the_cache_key(env, tmp_path):
    b, st, _ = env
    day = st.days[4]
    kw = dict(ledger_path=tmp_path / "l.jsonl", cache_dir=tmp_path / "c", dotenv_path=tmp_path / "none")
    run_copilot("Write the report.", b, client=FakeClient(report_script(st, day)), **kw)
    alt = tmp_path / "s" / "forecast-report" / "SKILL.md"
    alt.parent.mkdir(parents=True)
    alt.write_text(SKILL.read_text() + "\nOne more rule.\n")
    f = FakeClient(report_script(st, day))
    r = run_copilot("Write the report.", b, client=f, skill=alt, **kw)
    assert len(f.requests) == 2 and r["skill"]["sha256"] != load_skill(SKILL).sha256
    f0 = FakeClient(report_script(st, day))
    r0 = run_copilot("Write the report.", b, client=f0, skill=False, **kw)
    assert len(f0.requests) == 2 and r0["skill"] is None


def test_explain_script_writes_draft_and_json_from_cache(env, tmp_path):
    b, st, _ = env
    import explain_forecast as ef
    day = st.days[8]
    run_copilot(ef.QUESTION.format(day=day), b, client=FakeClient(report_script(st, day)), dotenv_path=tmp_path / "none")
    envv = {k: v for k, v in os.environ.items() if k != "ANTHROPIC_API_KEY"}
    r = subprocess.run([sys.executable, str(ROOT / "scripts" / "explain_forecast.py"), "--days", day, "--root", str(b),
                        "--out-dir", str(tmp_path / "drafts"), "--show"], capture_output=True, text=True, env=envv)
    assert r.returncode == 0, r.stdout[-2000:] + r.stderr[-2000:]
    assert "structure PASSED" in r.stdout and "cache hits 2" in r.stdout
    md = next((tmp_path / "drafts").glob(f"{day}__*.md")).read_text()
    js = json.loads(next((tmp_path / "drafts").glob(f"{day}__*.json")).read_text())
    skill = load_skill(SKILL)
    assert md.startswith(f"# Forecast explanation — {day}") and DRAFT_LINE in md
    assert f"SKILL.md SHA-256 {skill.sha256}" in md and "Approval: pending (Step 14)" in md
    assert js["check"]["ok"] and js["skill"]["sha256"] == skill.sha256 and len(js["evidence"]) == 3


def test_pick_days_by_flag(env):
    b, _, _ = env
    import explain_forecast as ef
    rows = (b / "evidence" / "index.csv").read_text()
    d = ef.pick_days(b, ["MISSING_FIELD"])[0]
    line = next(l for l in rows.splitlines() if l.startswith(d))
    assert "MISSING_FIELD" in line
    with pytest.raises(SystemExit, match="no forecast day"):
        ef.pick_days(b, ["NO_SUCH_FLAG"])


def test_mcp_prompt_points_to_the_skill():
    assert "skills/forecast-report/SKILL.md" in (ROOT / "mcp_server" / "server.py").read_text()


def test_full_caveats_and_flags_come_from_the_forecast_tool(env):
    _, st, _ = env
    day = st.days[4]
    ev = evidence_for(st, day)[::-1]  # forecast result last ... and first
    for order in (ev, ev[::-1]):
        m = merge_evidence(order)
        assert m["caveats"] == st.forecast(day)["caveats"] and m["flags"] == st.forecast(day)["flags"]
    assert len(st.feature_summaries(day)["caveats"]) < len(st.forecast(day)["caveats"])


# ------------------------------------------------------------------ v1.1 checks
@pytest.mark.parametrize("mutate,msg", [
    (lambda t: t.replace("{shap.base_value_kw}", "{shap.base_value_kw, forecast.mean_kw}"), "malformed evidence tag"),
    (lambda t: t.replace("{forecast_day} (DRAFT)", "{forecast_day: 2010} (DRAFT)"), "malformed evidence tag"),
    (lambda t: t + " }", "unmatched curly brace"),
    (lambda t: t.replace("SHAP values show", " ".join(["word"] * 720) + " SHAP values show"), "refused above 700"),
])
def test_v11_checker_errors(env, mutate, msg):
    _, st, _ = env
    day = st.days[4]
    c = check_report(mutate(good_report(st, day)), evidence_for(st, day))
    assert not c["ok"] and any(msg in e for e in c["errors"]), c["errors"]


def test_v11_checker_warnings(env):
    _, st, _ = env
    day = st.days[4]
    c = check_report(good_report(st, day).replace("Base value", "A wide base value"), evidence_for(st, day))
    assert c["ok"] and any("judgement word 'wide'" in w for w in c["warnings"])
    c = check_report(good_report(st, day).replace("SHAP values show", " ".join(["word"] * 480) + " SHAP values show"),
                     evidence_for(st, day))
    assert c["ok"] and any("limit 600" in w for w in c["warnings"])


def test_skill_v11_rules_present():
    body = load_skill(SKILL).body
    for needle in ("−0.003 is negative", "A tag holds exactly one path", "do not explain why an item does not apply",
                   "nominal coverage 80% {error_band.nominal_coverage_pct}", "at most 600 words", "R2′ (when it is negative"):
        assert needle in body, needle


def test_archived_skill_and_replay_settings():
    old = load_skill(ROOT / "skills" / "archive" / "1.0.0" / "forecast-report" / "SKILL.md")
    assert old.version == "1.0.0" and old.sha256.startswith("3820de66e29e")
    rp = json.loads((ROOT / "reports" / "failure_cases" / "step10_thinking_budget" / "replay" / "llm_v1.1.0.json").read_text())
    assert rp["max_tokens"] == 3000 and "thinking" not in rp and rp["skill"].startswith("skills/archive/1.0.0/")


def test_replay_mode_never_calls_the_api(env, tmp_path):
    b, st, _ = env
    from loadcast.llm import LLMConfigError
    day = st.days[4]
    kw = dict(ledger_path=tmp_path / "l.jsonl", cache_dir=tmp_path / "c", dotenv_path=tmp_path / "none")
    with pytest.raises(LLMConfigError, match="replay mode"):
        run_copilot("Write the report.", b, client=FakeClient(report_script(st, day)), cache_mode="replay", **kw)
    run_copilot("Write the report.", b, client=FakeClient(report_script(st, day)), **kw)
    f = FakeClient([])
    r = run_copilot("Write the report.", b, client=f, cache_mode="replay", **kw)
    assert f.requests == [] and r["cache_hits"] == 2 and r["api_calls"] == 0


def test_tags_must_name_one_value(env):
    _, st, _ = env
    day = st.days[4]
    t = good_report(st, day).replace("{caveats[5]}", "{caveats}")
    c = check_report(t, evidence_for(st, day))
    assert not c["ok"] and any("whole list or object" in e for e in c["errors"])
