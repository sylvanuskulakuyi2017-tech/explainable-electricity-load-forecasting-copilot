"""Step 11: the EXPLAINER agent. Applies the forecast-report skill to the MCP evidence and writes a draft.

Instructions: prompts/explainer.md (its role) + the skill (binding rules), as the system prompt.
Tools: only the project's MCP tools. A revision is a separate explainer call that gets the stored
evidence, the earlier draft and the findings in the message, and no tools.
"""
from __future__ import annotations

import json
from pathlib import Path

from ..copilot import REPO, CallContext, run_copilot
from ..skill import Skill, load_skill, system_prompt

QUESTION = ("Write the forecast explanation report for the forecast issued at 00:00 on {day}, "
            "following the forecast-report skill.")


def role_config(llm_cfg: dict, agents_cfg: dict, role: str) -> dict:
    """Settings of one role's calls: the role's model, max_tokens and thinking, then any settings that the
    model itself needs (config/agents.json model_settings), e.g. models that reject thinking 'disabled'."""
    r = agents_cfg["roles"][role]
    cfg = {**llm_cfg, "model": r["model"], "max_tokens": r["max_tokens"], "thinking": r.get("thinking"), "effort": None}
    ms = agents_cfg.get("model_settings", {}).get(r["model"], {})
    for k in ("thinking", "effort", "max_tokens"):
        if k in ms:
            cfg[k] = ms[k]
    return cfg


def instructions(agents_cfg: dict, role: str) -> tuple[str, Skill]:
    r = agents_cfg["roles"][role]
    return (REPO / r["prompt"]).read_text().strip(), load_skill(REPO / r["skill"])


def explain(day: str, root: Path, *, llm_cfg: dict, agents_cfg: dict, **ctx) -> dict:
    prompt, skill = instructions(agents_cfg, "explainer")
    res = run_copilot(QUESTION.format(day=day), root, config=role_config(llm_cfg, agents_cfg, "explainer"),
                      skill=skill, system_base=prompt, role="explainer", **ctx)
    res["instructions"] = {"prompt": agents_cfg["roles"]["explainer"]["prompt"], "skill": skill.info()}
    return res


def revise(evidence: list[dict], draft: str, findings: list[dict], root: Path, *, llm_cfg: dict, agents_cfg: dict,
           **ctx) -> dict:
    prompt, skill = instructions(agents_cfg, "explainer")
    c = CallContext(root, role_config(llm_cfg, agents_cfg, "explainer"), role="explainer", **ctx)
    user = ("<evidence>\n" + json.dumps(evidence, ensure_ascii=False) + "\n</evidence>\n\n<draft>\n" + draft
            + "\n</draft>\n\n<findings>\n" + json.dumps(findings, ensure_ascii=False, indent=1) + "\n</findings>\n\n"
            "Write the complete corrected report, following the forecast-report skill. Use only this evidence.")
    resp = c.call(c.request(system=system_prompt(prompt, skill), messages=[{"role": "user", "content": user}]))
    text = "\n".join(b["text"] for b in resp["content"] if b["type"] == "text").strip()
    return {"text": text, "stop_reason": resp["stop_reason"], "complete": resp["stop_reason"] == "end_turn",
            "calls": c.calls, **{k: c.stats[k] for k in ("api_calls", "cache_hits", "cost_usd", "usage", "cumulative_usd")},
            "run_id": c.run_id, "model": c.model, "skill": skill.info()}
