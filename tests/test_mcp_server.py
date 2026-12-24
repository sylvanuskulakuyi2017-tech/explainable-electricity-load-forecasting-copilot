"""Tests for Step 8: EvidenceStore (src/loadcast/serving.py) and the MCP server
(mcp_server/server.py) through a real stdio MCP client, on the SYNTHETIC evidence built by
tests/test_evidence.py."""
import asyncio
import json
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "tests"))
from loadcast.serving import EvidenceError, EvidenceStore  # noqa: E402
from test_evidence import built, evaluated, project  # noqa: E402,F401

from mcp import ClientSession, StdioServerParameters  # noqa: E402
from mcp.client.stdio import stdio_client  # noqa: E402

TOOLS = {"forecast", "get_residuals", "get_feature_summaries"}


@pytest.fixture(scope="module")
def store(built):
    b = built[0]
    return b, EvidenceStore(b / "evidence")


def mcp_call(b: Path, fn):
    async def go():
        params = StdioServerParameters(command=sys.executable, args=[str(ROOT / "mcp_server" / "server.py"), "--root", str(b)])
        async with stdio_client(params) as (r, w):
            async with ClientSession(r, w) as s:
                await s.initialize()
                return await fn(s)
    return asyncio.run(go())


def payload(result) -> dict:
    return json.loads(result.content[0].text)


# ------------------------------------------------------------------ store
def test_store_blocks_equal_record_files(store):
    b, st = store
    day = st.days[len(st.days) // 2]
    rec = json.loads((b / "evidence" / "test" / f"{day}.json").read_text())
    assert st.forecast(day)["forecast"] == rec["forecast"]
    assert st.residuals(day)["historical_residuals"] == rec["historical_residuals"]
    fs = st.feature_summaries(day)
    assert fs["recent_load"] == rec["recent_load"] and fs["sensitivity_test"] == rec["sensitivity_test"]
    assert isinstance(fs["shap"]["detail"], str)
    assert st.feature_summaries(day, include_detail=True)["shap"] == rec["shap"]
    assert st.forecast(day)["source"]["sha256"] == __import__("hashlib").sha256(
        (b / "evidence" / "test" / f"{day}.json").read_bytes()).hexdigest()


@pytest.mark.parametrize("arg,msg", [
    ("yesterday", "not a date"), ("2010-13-40", "not a valid calendar date"),
    ("{first} 06:00", "00:00 only"), ("1999-01-01", "available from"), ("2030-01-01", "available from"),
])
def test_store_rejects_invalid_requests(store, arg, msg):
    _, st = store
    with pytest.raises(EvidenceError, match=msg):
        st.forecast(arg.format(first=st.days[0]))


def test_store_accepts_midnight_variants_and_rejects_horizon(store):
    _, st = store
    d = st.days[0]
    assert st.forecast(d + " 00:00")["forecast_day"] == d == st.forecast(d + "T00:00:00")["forecast_day"]
    with pytest.raises(EvidenceError, match="unsupported horizon"):
        st.forecast(d, horizon_hours=48)


def test_store_explains_days_without_forecast(store):
    _, st = store
    miss = st.available()["days_without_forecast"]
    assert miss, "the synthetic test period contains an outage"
    with pytest.raises(EvidenceError, match="data outage"):
        st.forecast(miss[0])


def test_store_refuses_changed_evidence(store, tmp_path):
    b, st = store
    c = tmp_path / "ev"
    shutil.copytree(b / "evidence", c)
    f = c / "test" / f"{st.days[0]}.json"
    f.write_text(f.read_text().replace('"peak_kw"', '"peak_kw" ', 1))
    with pytest.raises(EvidenceError, match="changed since Step 7"):
        EvidenceStore(c)
    with pytest.raises(EvidenceError, match="different frozen model"):
        EvidenceStore(b / "evidence", frozen_sha_prefix="0000")


def test_model_card_has_no_test_period_metrics(store):
    _, st = store
    card = json.dumps(st.model_card())
    assert "validation_mae_kw" in card and "test_mae" not in card.lower()


# --------------------------------------------------------- MCP client
def test_client_discovers_tools_resources_prompt(store):
    b, _ = store

    async def fn(s):
        tools = {t.name for t in (await s.list_tools()).tools}
        res = {str(r.uri) for r in (await s.list_resources()).resources}
        prompts = {p.name for p in (await s.list_prompts()).prompts}
        card = json.loads((await s.read_resource("model://card")).contents[0].text)
        avail = json.loads((await s.read_resource("forecasts://available")).contents[0].text)
        pr = await s.get_prompt("forecast_report", {"forecast_day": avail["first"]})
        return tools, res, prompts, card, avail, pr
    tools, res, prompts, card, avail, pr = mcp_call(b, fn)
    assert tools == TOOLS
    assert not any(w in t for t in tools for w in ("publish", "retrain", "write", "delete"))
    assert {"model://card", "forecasts://available"} <= res and "forecast_report" in prompts
    assert card["model"] == "catboost_ensemble" and avail["count"] == len(avail["days"])
    text = pr.messages[0].content.text
    assert avail["first"] in text and "DRAFT" in text


def test_client_tool_results_match_direct_python(store):
    b, st = store
    days = [st.days[0], st.days[-1]]

    async def fn(s):
        out = []
        for d in days:
            out.append((payload(await s.call_tool("forecast", {"forecast_day": d})),
                        payload(await s.call_tool("get_residuals", {"forecast_day": d})),
                        payload(await s.call_tool("get_feature_summaries", {"forecast_day": d})),
                        payload(await s.call_tool("get_feature_summaries", {"forecast_day": d, "include_detail": True}))))
        return out
    res = mcp_call(b, fn)
    for d, (f, r, fs, fsd) in zip(days, res):
        assert f == st.forecast(d) and r == st.residuals(d)
        assert fs == st.feature_summaries(d) and fsd == st.feature_summaries(d, include_detail=True)


def test_client_gets_clear_errors(store):
    b, st = store
    miss = st.available()["days_without_forecast"][0]
    cases = [("forecast", {"forecast_day": "not-a-date"}, "not a date"),
             ("forecast", {"forecast_day": st.days[0] + " 12:00"}, "00:00 only"),
             ("forecast", {"forecast_day": "2030-01-01"}, "available from"),
             ("forecast", {"forecast_day": st.days[0], "horizon_hours": 48}, "unsupported horizon"),
             ("get_residuals", {"forecast_day": miss}, "data outage")]

    async def fn(s):
        return [await s.call_tool(t, a) for t, a, _ in cases]
    for res, (_, _, msg) in zip(mcp_call(b, fn), cases):
        assert res.isError and msg in res.content[0].text


def test_server_refuses_to_start_on_changed_evidence(store, tmp_path):
    b, st = store
    c = tmp_path / "root"
    shutil.copytree(b / "evidence", c / "evidence")
    shutil.copytree(b / "config", c / "config")
    f = c / "evidence" / "test" / f"{st.days[-1]}.json"
    f.write_text(f.read_text() + " ")
    r = subprocess.run([sys.executable, str(ROOT / "mcp_server" / "server.py"), "--root", str(c)],
                       capture_output=True, text=True, timeout=60)
    assert r.returncode == 1 and "refusing to serve" in r.stderr
