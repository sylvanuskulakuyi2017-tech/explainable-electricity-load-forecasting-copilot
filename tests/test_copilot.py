"""Tests for Step 9 (src/loadcast/llm.py, src/loadcast/copilot.py, scripts/llm_usage.py).

A scripted fake Claude client replaces the API, so no key is needed and nothing is spent. The MCP
server is real and serves the SYNTHETIC evidence built by tests/test_evidence.py.
"""
import json
import shutil
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace as NS

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "tests"))
from loadcast.copilot import run_copilot  # noqa: E402
from loadcast.llm import (BudgetExceeded, LLMConfigError, ResponseCache, UsageLedger, call_cost,  # noqa: E402
                          load_config, usage_dict)
from loadcast.serving import EvidenceStore  # noqa: E402
from test_evidence import built, evaluated, project  # noqa: E402,F401

USAGE = {"input_tokens": 3000, "output_tokens": 400, "cache_creation_input_tokens": 0, "cache_read_input_tokens": 0}


def msg(blocks, stop, usage=USAGE):
    content = [NS(type="text", text=b[1]) if b[0] == "text" else NS(type="tool_use", id=b[1], name=b[2], input=b[3])
               for b in blocks]
    return NS(id="msg_fake", model="claude-haiku-5-5", stop_reason=stop, content=content, usage=NS(**usage))


class FakeClient:
    """Plays a list of responses; records every request."""

    def __init__(self, script):
        self.script, self.requests = list(script), []
        self.messages = self

    def create(self, **req):
        self.requests.append(json.loads(json.dumps(req)))
        return self.script[min(len(self.requests) - 1, len(self.script) - 1)]


def three_tool_script(day):
    return [msg([("text", "Fetching the forecast."), ("tool_use", "tu_1", "forecast", {"forecast_day": day})], "tool_use"),
            msg([("tool_use", "tu_2", "get_residuals", {"forecast_day": day}),
                 ("tool_use", "tu_3", "get_feature_summaries", {"forecast_day": day})], "tool_use"),
            msg([("text", f"Draft summary for {day}.")], "end_turn")]


@pytest.fixture(scope="module")
def env(built):
    b = built[0]
    (b / "config").mkdir(exist_ok=True)
    shutil.copy(ROOT / "config" / "llm.json", b / "config" / "llm.json")
    return b, EvidenceStore(b / "evidence"), load_config(ROOT)


def run(b, tmp, client, **kw):
    return run_copilot(kw.pop("question", "Summarise."), b, client=client, ledger_path=tmp / "ledger.jsonl",
                       cache_dir=tmp / "cache", dotenv_path=tmp / "no.env", **kw)


# ----------------------------------------------------------------- cost
def test_cost_from_token_counts(env):
    _, _, cfg = env
    p = cfg["pricing"]
    u = {"input_tokens": 1_000_000, "output_tokens": 1_000_000, "cache_creation_input_tokens": 0, "cache_read_input_tokens": 0}
    assert call_cost("claude-haiku-5-5", {**u, "input_tokens": 50_000, "output_tokens": 1_000}, p) == pytest.approx(0.0055)
    assert call_cost("claude-haiku-5-5", u, p) == pytest.approx(0.50 + 2.50)  # prompt > 100k -> long-prompt prices
    w = {**usage_dict({"input_tokens": 10_000, "output_tokens": 0, "cache_creation_input_tokens": 20_000,
                       "cache_read_input_tokens": 30_000, "cache_creation": {"ephemeral_1h_input_tokens": 5_000}})}
    assert call_cost("claude-haiku-5-5", w, p) == pytest.approx((10_000 * .10 + 15_000 * .125 + 5_000 * .20 + 30_000 * .01) / 1e6)
    with pytest.raises(LLMConfigError, match="no price"):
        call_cost("claude-unknown", u, p)


# -------------------------------------------------------------- routing
def test_tool_requests_go_through_mcp_and_evidence_is_returned(env, tmp_path):
    b, st, _ = env
    day = st.days[3]
    fake = FakeClient(three_tool_script(day))
    res = run(b, tmp_path, fake)
    assert res["complete"] and res["stop_reason"] == "end_turn" and res["rounds"] == 2
    assert res["text"] == f"Draft summary for {day}." and res["api_calls"] == 3
    assert [t["tool"] for t in res["tool_calls"]] == ["forecast", "get_residuals", "get_feature_summaries"]
    ev = {e["tool"]: e["result"] for e in res["evidence"]}
    assert ev["forecast"] == st.forecast(day) and ev["get_residuals"] == st.residuals(day)
    assert ev["get_feature_summaries"] == st.feature_summaries(day)
    assert res["sources"] == [st.forecast(day)["source"]]
    # Claude was given exactly the MCP server's tools, and got the MCP results back verbatim
    r0, r2 = fake.requests[0], fake.requests[2]
    assert [t["name"] for t in r0["tools"]] == ["forecast", "get_feature_summaries", "get_residuals"]
    assert all("input_schema" in t for t in r0["tools"]) and r0["model"] == "claude-haiku-5-5"
    assert "temperature" not in r0 and r0["thinking"] == {"type": "disabled"}
    sent = {m["tool_use_id"]: json.loads(m["content"]) for m in r2["messages"][-1]["content"]}
    assert sent["tu_2"] == st.residuals(day) and sent["tu_3"] == st.feature_summaries(day)
    assert r2["messages"][1]["content"][0] == {"type": "text", "text": "Fetching the forecast."}


def test_tool_errors_are_sent_back_as_errors(env, tmp_path):
    b, st, _ = env
    fake = FakeClient([msg([("tool_use", "tu_1", "forecast", {"forecast_day": "2030-01-01"})], "tool_use"),
                       msg([("text", "No forecast exists for that day.")], "end_turn")])
    res = run(b, tmp_path, fake)
    assert res["evidence"][0]["is_error"] and "available from" in res["evidence"][0]["result"]
    tr = fake.requests[1]["messages"][-1]["content"][0]
    assert tr["is_error"] is True and "available from" in tr["content"] and res["sources"] == []


def test_tool_rounds_are_capped(env, tmp_path):
    b, st, cfg = env
    fake = FakeClient([msg([("tool_use", "tu_x", "forecast", {"forecast_day": st.days[0]})], "tool_use")])
    res = run(b, tmp_path, fake)
    assert res["stop_reason"] == "max_tool_rounds" and not res["complete"]
    assert res["rounds"] == cfg["max_tool_rounds"] and len(fake.requests) == cfg["max_tool_rounds"] + 1


# ------------------------------------------------------- cache & ledger
def test_cache_use_refresh_off(env, tmp_path):
    b, st, cfg = env
    day = st.days[5]
    first = run(b, tmp_path, FakeClient(three_tool_script(day)))
    one = call_cost("claude-haiku-5-5", usage_dict(USAGE), cfg["pricing"])
    assert first["cost_usd"] == pytest.approx(3 * one) and first["cache_hits"] == 0
    again = FakeClient(three_tool_script(day))
    second = run(b, tmp_path, again)
    assert again.requests == [] and second["cache_hits"] == 3 and second["cost_usd"] == 0
    assert second["text"] == first["text"] and second["evidence"] == first["evidence"]
    assert second["cumulative_usd"] == pytest.approx(first["cumulative_usd"])
    for mode in ("refresh", "off"):
        f = FakeClient(three_tool_script(day))
        r = run(b, tmp_path, f, cache_mode=mode)
        assert len(f.requests) == 3 and r["cache_hits"] == 0
    led = UsageLedger(tmp_path / "ledger.jsonl")
    assert [e["cache"] for e in led.entries()] == ["miss"] * 3 + ["hit"] * 3 + ["refresh"] * 3 + ["off"] * 3
    assert led.cumulative_usd() == pytest.approx(9 * one)
    s = led.summary()
    assert s["api_calls"] == 9 and s["cache_hits"] == 3 and s["tokens"]["input_tokens"] == 9 * 3000


def test_cache_key_depends_on_prompt_and_evidence(env, tmp_path):
    b, st, cfg = env
    day = st.days[5]
    run(b, tmp_path, FakeClient(three_tool_script(day)))
    f = FakeClient(three_tool_script(day))
    run(b, tmp_path, f, config={**cfg, "system_prompt": cfg["system_prompt"] + " Changed."})
    assert len(f.requests) == 3
    f2 = FakeClient(three_tool_script(day))
    run(b, tmp_path, f2, question="A different question.")
    assert len(f2.requests) == 3


def test_ledger_holds_no_prompt_or_response_text(env, tmp_path):
    b, st, _ = env
    run(b, tmp_path, FakeClient(three_tool_script(st.days[1])))
    raw = (tmp_path / "ledger.jsonl").read_text()
    assert "Draft summary" not in raw and "Summarise" not in raw and "explanation assistant" not in raw
    keys = set(json.loads(raw.splitlines()[0]))
    assert keys == {"time", "run_id", "purpose", "role", "round", "model", "request_sha256", "cache", "stop_reason",
                    "usage", "cost_usd", "cumulative_usd"}
    assert all(p.suffix == ".json" for p in (tmp_path / "cache").rglob("*") if p.is_file())


# ---------------------------------------------------------------- budget & key
def test_budget_stop_and_warning(env, tmp_path):
    b, st, cfg = env
    led = UsageLedger(tmp_path / "ledger.jsonl")
    base = {"time": "t", "run_id": "r", "purpose": "p", "round": 0, "model": "claude-haiku-5-5", "request_sha256": "x",
            "cache": "miss", "stop_reason": "end_turn", "usage": usage_dict(USAGE)}
    led.append({**base, "cost_usd": cfg["budget"]["warn_usd"]})
    with pytest.warns(UserWarning, match="warning level"):
        run(b, tmp_path, FakeClient(three_tool_script(st.days[2])))
    led.append({**base, "cost_usd": cfg["budget"]["stop_usd"]})
    f = FakeClient(three_tool_script(st.days[2]))
    with pytest.raises(BudgetExceeded, match="Contact the instructor"):
        run(b, tmp_path, f, cache_mode="off")
    assert f.requests == []
    # a cached run still works after the stop: it makes no API call
    r = run(b, tmp_path, FakeClient([]))
    assert r["cache_hits"] == 3 and r["api_calls"] == 0


def test_missing_key_is_a_clear_error(env, tmp_path, monkeypatch):
    b, st, _ = env
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    with pytest.raises(LLMConfigError, match="ANTHROPIC_API_KEY is not set"):
        run(b, tmp_path, None)
    assert not (tmp_path / "ledger.jsonl").exists()


def test_cache_mode_validation(tmp_path):
    with pytest.raises(LLMConfigError, match="cache mode"):
        ResponseCache(tmp_path, "sometimes")


def test_usage_script(env, tmp_path):
    b, st, _ = env
    run(b, tmp_path, FakeClient(three_tool_script(st.days[4])), purpose="dev:test")
    root = tmp_path / "root"
    (root / "config").mkdir(parents=True)
    cfg = load_config(ROOT)
    cfg["ledger"] = str(tmp_path / "ledger.jsonl")
    (root / "config" / "llm.json").write_text(json.dumps(cfg))
    r = subprocess.run([sys.executable, str(ROOT / "scripts" / "llm_usage.py"), "--root", str(root), "--json"],
                       capture_output=True, text=True)
    s = json.loads(r.stdout)
    assert s["api_calls"] == 3 and s["by_purpose"]["dev:test"]["api_calls"] == 3 and s["budget"]["stop_usd"] == 8.0


def test_ask_script_replays_from_cache_without_key(env, tmp_path):
    b, st, _ = env
    day = st.days[6]
    sys.path.insert(0, str(ROOT / "scripts"))
    from ask_claude import DEFAULT_Q
    run_copilot(DEFAULT_Q.format(day=day), b, client=FakeClient(three_tool_script(day)), purpose="dev:smoke",
                dotenv_path=tmp_path / "no.env")
    envv = {k: v for k, v in __import__("os").environ.items() if k != "ANTHROPIC_API_KEY"}
    r = subprocess.run([sys.executable, str(ROOT / "scripts" / "ask_claude.py"), "--day", day, "--root", str(b),
                        "--out-dir", str(tmp_path / "out")], capture_output=True, text=True, env=envv)
    assert r.returncode == 0, r.stderr[-2000:]
    assert f"Draft summary for {day}." in r.stdout and "cache hits 3" in r.stdout and "this run US$0.000000" in r.stdout
    saved = json.loads(next((tmp_path / "out").glob("*.json")).read_text())
    assert saved["evidence"][0]["result"] == st.forecast(day)
    r2 = subprocess.run([sys.executable, str(ROOT / "scripts" / "ask_claude.py"), "--day", st.days[7], "--root", str(b),
                         "--out-dir", str(tmp_path / "out")], capture_output=True, text=True, env=envv, cwd=tmp_path)
    assert r2.returncode == 2 and "ANTHROPIC_API_KEY is not set" in r2.stderr


def test_key_from_env_file_when_shell_variable_is_empty(tmp_path, monkeypatch):
    from loadcast.copilot import _live_client
    monkeypatch.setenv("ANTHROPIC_API_KEY", "")
    (tmp_path / ".env").write_text("ANTHROPIC_API_KEY=your-key-here\n")
    with pytest.raises(LLMConfigError, match="placeholder"):
        _live_client(tmp_path, None)
    with pytest.raises(LLMConfigError, match="no .env file"):
        _live_client(tmp_path / "missing", None)
    (tmp_path / ".env").write_text('ANTHROPIC_API_KEY="sk-ant-test-0000"\n')
    assert _live_client(tmp_path, None).api_key == "sk-ant-test-0000"


def test_api_error_propagates_and_is_not_billed(env, tmp_path):
    import anthropic, httpx
    b, st, _ = env

    class Refusing:
        def __init__(self):
            self.messages = self

        def create(self, **req):
            raise anthropic.APIConnectionError(request=httpx.Request("POST", "https://api.anthropic.com/v1/messages"))
    with pytest.raises(anthropic.APIConnectionError):
        run(b, tmp_path, Refusing())
    assert not (tmp_path / "ledger.jsonl").exists() and not (tmp_path / "cache").exists()


def test_thinking_blocks_and_tokens_are_kept():
    from loadcast.copilot import _block
    b = _block(NS(type="thinking", thinking="", signature="sig123"))
    assert b == {"type": "thinking", "thinking": "", "signature": "sig123"}
    assert _block(NS(type="redacted_thinking", data="xyz")) == {"type": "redacted_thinking", "data": "xyz"}
    u = usage_dict({**USAGE, "output_tokens_details": {"thinking_tokens": 250}})
    assert u["thinking_tokens"] == 250 and usage_dict(USAGE)["thinking_tokens"] == 0
