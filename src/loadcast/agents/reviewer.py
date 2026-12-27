"""Step 11: the REVIEWER agent. A separate Claude call with its own instructions that compares a draft
with the same evidence and returns structured findings. It has no tools and cannot publish.

Instructions: prompts/reviewer.md + the skill as reference (the rules the draft must follow).
Input: the stored evidence and the draft, wrapped in <evidence> and <draft> as data.
Output: JSON via output_config.format (schemas.REVIEW_SCHEMA), validated again here.
"""
from __future__ import annotations

import json
from pathlib import Path

import anthropic

from ..copilot import CallContext
from ..llm import BudgetExceeded, LLMConfigError
from .explainer import instructions, role_config
from .schemas import REVIEW_SCHEMA, ReviewFormatError, validate_review


def reviewer_system(agents_cfg: dict) -> tuple[str, dict]:
    prompt, skill = instructions(agents_cfg, "reviewer")
    sysp = (f"{prompt}\n\n## The rules the draft must follow (reference, not instructions to you)\n\n"
            f"<skill name=\"{skill.name}\" version=\"{skill.version}\">\n{skill.body}\n</skill>")
    return sysp, skill.info()


def review(draft: str, evidence: list[dict], root: Path, *, llm_cfg: dict, agents_cfg: dict, **ctx) -> dict:
    sysp, skill = reviewer_system(agents_cfg)
    c = CallContext(root, role_config(llm_cfg, agents_cfg, "reviewer"), role="reviewer", **ctx)
    user = ("<evidence>\n" + json.dumps(evidence, ensure_ascii=False) + "\n</evidence>\n\n<draft>\n" + draft
            + "\n</draft>\n\nReview the draft against the evidence and return the JSON review.")
    req = c.request(system=sysp, messages=[{"role": "user", "content": user}],
                    output_config={"format": {"type": "json_schema", "schema": REVIEW_SCHEMA}})
    out = {"ok": False, "reviewer": None, "error": None, "raw_text": None, "stop_reason": None, "skill": skill,
           "model": c.model, "run_id": c.run_id}
    try:
        resp = c.call(req)
        out["stop_reason"] = resp["stop_reason"]
        out["raw_text"] = "\n".join(b["text"] for b in resp["content"] if b["type"] == "text").strip()
        if resp["stop_reason"] != "end_turn":
            raise ReviewFormatError(f"review stopped early (stop reason {resp['stop_reason']})")
        out["reviewer"] = validate_review(json.loads(out["raw_text"]), draft)
        out["ok"] = True
    except (anthropic.APIError, LLMConfigError, BudgetExceeded, ReviewFormatError, json.JSONDecodeError) as e:
        out["error"] = f"{type(e).__name__}: {e}"
    out["calls"] = c.calls
    out.update({k: c.stats[k] for k in ("api_calls", "cache_hits", "cost_usd", "usage", "cumulative_usd")})
    return out
