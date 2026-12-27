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


class CallContext:
    """Everything one Claude call needs: budget guard, response cache, usage ledger and the client.
    Shared by the Step 9 copilot loop and the Step 11 agents, so every call is cached, guarded,
    costed and written to the ledger in the same way."""

    def __init__(self, root: Path, cfg: dict, *, purpose: str = "dev", role: str = "copilot", cache_mode: str | None = None,
                 client=None, ledger_path: Path | None = None, cache_dir: Path | None = None,
                 dotenv_path: Path | None = None, run_id: str | None = None):
        self.root, self.cfg, self.purpose, self.role = Path(root).resolve(), cfg, purpose, role
        self.ledger = UsageLedger(ledger_path or self.root / cfg["ledger"])
        self.guard = BudgetGuard(self.ledger, cfg["budget"])
        self.cache = ResponseCache(cache_dir or self.root / cfg["cache"]["dir"], cache_mode or cfg["cache"]["default_mode"])
        self.client, self.dotenv_path = client, dotenv_path
        self.model = cfg["model"]
        if self.model not in cfg["pricing"]["models"]:
            raise LLMConfigError(f"no price for model '{self.model}' in config/llm.json")
        self.manifest_sha = (self.root / "evidence" / "manifest.json.sha256").read_text().split()[0]
        self.run_id = run_id or new_run_id()
        self.calls: list[dict] = []
        self.stats = {"api_calls": 0, "cache_hits": 0, "cost_usd": 0.0, "usage": {}, "cumulative_usd": None}

    def request(self, **fields) -> dict:
        req = {"model": self.model, "max_tokens": self.cfg["max_tokens"], **fields}
        if self.cfg.get("thinking") is not None:
            req["thinking"] = self.cfg["thinking"]
        if self.cfg.get("temperature") is not None:
            req["temperature"] = self.cfg["temperature"]
        if self.cfg.get("effort"):
            req["output_config"] = {**req.get("output_config", {}), "effort": self.cfg["effort"]}
        return req

    def call(self, req: dict, round_no: int = 0, extra: dict | None = None) -> dict:
        key = sha256_text(canonical({"request": req, "evidence_manifest_sha256": self.manifest_sha}))
        resp = self.cache.get(key)
        if resp is not None:
            status, cost = "hit", 0.0
            self.stats["cache_hits"] += 1
        else:
            if self.cache.mode == "replay":
                raise LLMConfigError("replay mode: this request is not in the local cache, so it cannot be replayed; "
                                     "no API call was made")
            self.guard.check()
            if self.client is None:
                self.client = _live_client(self.root, self.dotenv_path)
            live = _create(self.client, req)
            resp = {"id": getattr(live, "id", None), "model": getattr(live, "model", self.model),
                    "stop_reason": live.stop_reason, "content": [_block(b) for b in live.content],
                    "usage": usage_dict(live.usage)}
            status = {"use": "miss", "refresh": "refresh", "off": "off"}[self.cache.mode]
            cost = call_cost(self.model, resp["usage"], self.cfg["pricing"])
            self.cache.put(key, resp, {"model": self.model, "purpose": self.purpose})
            self.stats["api_calls"] += 1
            for k, v in resp["usage"].items():
                self.stats["usage"][k] = self.stats["usage"].get(k, 0) + v
            self.stats["cost_usd"] = round(self.stats["cost_usd"] + cost, 8)
        entry = self.ledger.append({"time": now(), "run_id": self.run_id, "purpose": self.purpose, "role": self.role,
                                    "round": round_no, "model": self.model, "request_sha256": key, "cache": status,
                                    "stop_reason": resp["stop_reason"], "usage": resp["usage"], "cost_usd": cost})
        self.stats["cumulative_usd"] = entry["cumulative_usd"]
        self.calls.append({**entry, **(extra or {})})
        return resp


def _create(client, req: dict):
    try:
        return client.messages.create(**req)
    except TypeError as e:  # an older SDK without the output_config argument: send it as a raw body field
        if "output_config" in req and "output_config" in str(e):
            r = dict(req)
            oc = r.pop("output_config")
            return client.messages.create(**r, extra_body={"output_config": oc})
        raise


def new_run_id() -> str:
    return f"{now().replace(':', '').replace('-', '')[:15]}_{uuid.uuid4().hex[:6]}"


def resolve_skill(skill, cfg: dict):
    if skill is True:
        return load_skill(REPO / cfg["skill"]) if cfg.get("skill") else None  # the skill is application code
    if isinstance(skill, (str, Path)):
        return load_skill(Path(skill))
    if skill is False:
        return None
    return skill


async def run_copilot_async(question: str, root: Path = Path("."), *, purpose: str = "dev", cache_mode: str | None = None,
                            client=None, ledger_path: Path | None = None, cache_dir: Path | None = None,
                            dotenv_path: Path | None = None, config: dict | None = None,
                            skill: Skill | Path | None | bool = True, system_base: str | None = None,
                            role: str = "copilot") -> dict:
    root = Path(root).resolve()
    cfg = config or load_config(root)
    skill = resolve_skill(skill, cfg)
    ctx = CallContext(root, cfg, purpose=purpose, role=role, cache_mode=cache_mode, client=client,
                      ledger_path=ledger_path, cache_dir=cache_dir, dotenv_path=dotenv_path)
    params = StdioServerParameters(command=sys.executable,
                                   args=[str(REPO / "mcp_server" / "server.py"), "--root", str(root)])
    out = {"run_id": ctx.run_id, "purpose": purpose, "role": role, "question": question, "model": ctx.model,
           "evidence_manifest_sha256": ctx.manifest_sha, "skill": skill.info() if skill else None,
           "tool_calls": [], "evidence": [], "tools_offered": []}
    try:
        await _session_loop(params, cfg, out, ctx, question,
                            system_prompt(system_base if system_base is not None else cfg["system_prompt"], skill))
    except BaseExceptionGroup as eg:  # anyio wraps errors raised inside the MCP client's task group
        raise _leaf(eg) from None
    finally:
        out.update({k: ctx.stats[k] for k in ("api_calls", "cache_hits", "cost_usd", "usage", "cumulative_usd")})
        out["calls"] = ctx.calls
    srcs = {(e["result"]["source"]["file"], e["result"]["source"]["sha256"])
            for e in out["evidence"] if not e["is_error"] and isinstance(e["result"], dict) and "source" in e["result"]}
    out["sources"] = [{"file": f, "sha256": s} for f, s in sorted(srcs)]
    return out


def _leaf(eg: BaseException) -> BaseException:
    while isinstance(eg, BaseExceptionGroup) and eg.exceptions:
        eg = eg.exceptions[0]
    return eg


async def _session_loop(params, cfg, out, ctx: CallContext, question, base_system):
    async with stdio_client(params) as (r, w):
        async with ClientSession(r, w) as session:
            await session.initialize()
            tools = sorted(({"name": t.name, "description": t.description or "", "input_schema": t.inputSchema}
                            for t in (await session.list_tools()).tools), key=lambda t: t["name"])
            out["tools_offered"] = [t["name"] for t in tools]
            system = base_system
            if cfg.get("prompt_caching"):
                system = [{"type": "text", "text": system, "cache_control": {"type": "ephemeral"}}]
            messages = [{"role": "user", "content": question}]
            rounds, text, stop = 0, "", None
            while True:
                resp = ctx.call(ctx.request(system=system, tools=tools, messages=messages), rounds)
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
