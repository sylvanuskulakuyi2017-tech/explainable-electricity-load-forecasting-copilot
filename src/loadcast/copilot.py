"""Step 9: call Claude from Python and route its tool requests through the project's MCP server.

    result = run_copilot("Summarise the forecast issued at 00:00 on 2010-04-24.", root=".")

Flow: start mcp_server/server.py (stdio) -> list its tools -> call Claude with those tools ->
for each tool request, call the tool through the MCP client and send the JSON result back ->
repeat until Claude ends its turn (at most max_tool_rounds rounds of tool calls).

The result holds Claude's text and the structured evidence: every tool result exactly as the
MCP server returned it, with the evidence record's SHA-256. Every request passes the budget guard
and the response cache, and is written to the usage ledger.
"""
from __future__ import annotations

import asyncio
import json
import os
import sys
import uuid
from pathlib import Path

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

from .skill import Skill, load_skill, system_prompt
from .llm import (BudgetGuard, LLMConfigError, ResponseCache, UsageLedger, call_cost, canonical, load_config, now,
                  sha256_text, usage_dict)


def _block(b) -> dict:
    """Content block -> the minimal dict used both for the cache and for the next request."""
    t = b["type"] if isinstance(b, dict) else b.type
    g = (lambda k: b[k]) if isinstance(b, dict) else (lambda k: getattr(b, k))
    if t == "text":
        return {"type": "text", "text": g("text")}
    if t == "tool_use":
        return {"type": "tool_use", "id": g("id"), "name": g("name"), "input": g("input")}
    if t == "thinking":  # kept whole (with its signature) so it can be sent back in a tool loop
        return {"type": "thinking", "thinking": g("thinking") or "", "signature": g("signature")}
    if t == "redacted_thinking":
        return {"type": "redacted_thinking", "data": g("data")}
    return {"type": t}


REPO = Path(__file__).resolve().parents[2]
PLACEHOLDERS = {"", "your-key-here"}


def _live_client(root: Path, dotenv_path: Path | None):
    """The key comes from the environment if it is set there to a real value, otherwise from .env."""
    env_file = Path(dotenv_path or Path(root) / ".env")
    key = os.environ.get("ANTHROPIC_API_KEY", "").strip()
    where = "environment"
    if key in PLACEHOLDERS and env_file.exists():
        from dotenv import dotenv_values
        key, where = (dotenv_values(env_file).get("ANTHROPIC_API_KEY") or "").strip(), str(env_file)
    if key in PLACEHOLDERS:
        if not env_file.exists():
            why = f"no .env file at {env_file}"
        elif key == "your-key-here":
            why = f"{env_file} still holds the placeholder 'your-key-here'"
        else:
            why = f"ANTHROPIC_API_KEY in {env_file} is empty"
        raise LLMConfigError(f"ANTHROPIC_API_KEY is not set ({why}): copy .env.example to .env and put your key "
                             "there (.env is git-ignored). No API call was made.")
    if not key.startswith("sk-ant-"):
        import warnings
        warnings.warn(f"the ANTHROPIC_API_KEY from the {where} does not start with 'sk-ant-'; "
                      "check that it is an Anthropic API key", stacklevel=2)
    import anthropic
    return anthropic.Anthropic(api_key=key)


async def run_copilot_async(question: str, root: Path = Path("."), *, purpose: str = "dev", cache_mode: str | None = None,
                            client=None, ledger_path: Path | None = None, cache_dir: Path | None = None,
                            dotenv_path: Path | None = None, config: dict | None = None,
                            skill: Skill | Path | None | bool = True) -> dict:
    root = Path(root).resolve()
    cfg = config or load_config(root)
    ledger = UsageLedger(ledger_path or root / cfg["ledger"])
    guard = BudgetGuard(ledger, cfg["budget"])
    cache = ResponseCache(cache_dir or root / cfg["cache"]["dir"], cache_mode or cfg["cache"]["default_mode"])
    model = cfg["model"]
    if model not in cfg["pricing"]["models"]:
        raise LLMConfigError(f"no price for model '{model}' in config/llm.json")
    if skill is True:
        skill = load_skill(REPO / cfg["skill"]) if cfg.get("skill") else None  # the skill is application code
    elif isinstance(skill, (str, Path)):
        skill = load_skill(Path(skill))
    elif skill is False:
        skill = None
    manifest_sha = (root / "evidence" / "manifest.json.sha256").read_text().split()[0]
    run_id = f"{now().replace(':', '').replace('-', '')[:15]}_{uuid.uuid4().hex[:6]}"

    params = StdioServerParameters(command=sys.executable,
                                   args=[str(REPO / "mcp_server" / "server.py"), "--root", str(root)])
    out = {"run_id": run_id, "purpose": purpose, "question": question, "model": model,
           "evidence_manifest_sha256": manifest_sha, "skill": skill.info() if skill else None, "tool_calls": [], "evidence": [], "usage": {}, "api_calls": 0, "cache_hits": 0,
           "cost_usd": 0.0}
    try:
        await _session_loop(params, cfg, out, cache, guard, ledger, client, root, dotenv_path, model, manifest_sha,
                            run_id, purpose, question, system_prompt(cfg["system_prompt"], skill))
    except BaseExceptionGroup as eg:  # anyio wraps errors raised inside the MCP client's task group
        raise _leaf(eg) from None
    srcs = {(e["result"]["source"]["file"], e["result"]["source"]["sha256"])
            for e in out["evidence"] if not e["is_error"] and isinstance(e["result"], dict) and "source" in e["result"]}
    out["sources"] = [{"file": f, "sha256": s} for f, s in sorted(srcs)]
    return out


def _leaf(eg: BaseException) -> BaseException:
    while isinstance(eg, BaseExceptionGroup) and eg.exceptions:
        eg = eg.exceptions[0]
    return eg


async def _session_loop(params, cfg, out, cache, guard, ledger, client, root, dotenv_path, model, manifest_sha,
                        run_id, purpose, question, base_system):
    async with stdio_client(params) as (r, w):
        async with ClientSession(r, w) as session:
            await session.initialize()
            tools = sorted(({"name": t.name, "description": t.description or "", "input_schema": t.inputSchema}
                            for t in (await session.list_tools()).tools), key=lambda t: t["name"])
            system = base_system
            if cfg.get("prompt_caching"):
                system = [{"type": "text", "text": system, "cache_control": {"type": "ephemeral"}}]
            messages = [{"role": "user", "content": question}]
            rounds, text, stop = 0, "", None
            while True:
                req = {"model": model, "max_tokens": cfg["max_tokens"], "system": system, "tools": tools, "messages": messages}
                if cfg.get("thinking") is not None:
                    req["thinking"] = cfg["thinking"]
                if cfg.get("temperature") is not None:
                    req["temperature"] = cfg["temperature"]
                key = sha256_text(canonical({"request": req, "evidence_manifest_sha256": manifest_sha}))
                resp = cache.get(key)
                if resp is not None:
                    status, cost = "hit", 0.0
                    out["cache_hits"] += 1
                else:
                    guard.check()
                    if client is None:
                        client = _live_client(root, dotenv_path)
                    live = client.messages.create(**req)
                    resp = {"id": getattr(live, "id", None), "model": getattr(live, "model", model),
                            "stop_reason": live.stop_reason, "content": [_block(b) for b in live.content],
                            "usage": usage_dict(live.usage)}
                    status = {"use": "miss", "refresh": "refresh", "off": "off"}[cache.mode]
                    cost = call_cost(model, resp["usage"], cfg["pricing"])
                    cache.put(key, resp, {"model": model, "purpose": purpose})
                    out["api_calls"] += 1
                    for k, v in resp["usage"].items():
                        out["usage"][k] = out["usage"].get(k, 0) + v
                    out["cost_usd"] = round(out["cost_usd"] + cost, 8)
                entry = ledger.append({"time": now(), "run_id": run_id, "purpose": purpose, "round": rounds,
                                       "model": model, "request_sha256": key, "cache": status,
                                       "stop_reason": resp["stop_reason"], "usage": resp["usage"], "cost_usd": cost})
                out["cumulative_usd"] = entry["cumulative_usd"]
                stop = resp["stop_reason"]
                text = "\n".join(b["text"] for b in resp["content"] if b["type"] == "text").strip()
                uses = [b for b in resp["content"] if b["type"] == "tool_use"]
                if stop != "tool_use" or not uses:
                    break
                if rounds >= cfg["max_tool_rounds"]:
                    stop = "max_tool_rounds"
                    break
                rounds += 1
                messages = messages + [{"role": "assistant", "content": resp["content"]}]
                results = []
                for u in uses:
                    res = await session.call_tool(u["name"], u["input"])
                    body = "\n".join(c.text for c in res.content if getattr(c, "type", "") == "text")
                    err = bool(res.isError)
                    try:
                        parsed = body if err else json.loads(body)
                    except json.JSONDecodeError:
                        parsed = body
                    out["tool_calls"].append({"round": rounds, "tool": u["name"], "input": u["input"], "is_error": err})
                    out["evidence"].append({"round": rounds, "tool": u["name"], "input": u["input"], "is_error": err,
                                            "result": parsed})
                    results.append({"type": "tool_result", "tool_use_id": u["id"], "content": body, "is_error": err})
                messages = messages + [{"role": "user", "content": results}]
            out.update(text=text, stop_reason=stop, rounds=rounds, complete=(stop == "end_turn"))


def run_copilot(question: str, root: Path = Path("."), **kw) -> dict:
    return asyncio.run(run_copilot_async(question, root, **kw))
