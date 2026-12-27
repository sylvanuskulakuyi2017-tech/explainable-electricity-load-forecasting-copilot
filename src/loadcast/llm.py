"""Step 9: cost, budget, response cache and usage ledger for Claude API calls.

Nothing here contacts the API; src/loadcast/copilot.py does. The ledger stores token counts
and costs only, never prompts, responses or keys.
"""
from __future__ import annotations

import hashlib
import json
import os
import tempfile
import warnings
from datetime import datetime, timezone
from pathlib import Path


class BudgetExceeded(RuntimeError):
    pass


class LLMConfigError(RuntimeError):
    pass


def canonical(obj) -> str:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def sha256_text(s: str) -> str:
    return hashlib.sha256(s.encode("utf-8")).hexdigest()


# --------------------------------------------------------------------- cost
def usage_dict(usage) -> dict:
    """Token counts from an API usage object (or dict)."""
    get = (lambda k: usage.get(k)) if isinstance(usage, dict) else (lambda k: getattr(usage, k, None))
    out = {k: int(get(k) or 0) for k in ("input_tokens", "output_tokens", "cache_creation_input_tokens", "cache_read_input_tokens")}
    cc = get("cache_creation")
    if cc is not None:
        g = (lambda k: cc.get(k)) if isinstance(cc, dict) else (lambda k: getattr(cc, k, None))
        out["cache_write_1h_tokens"] = int(g("ephemeral_1h_input_tokens") or 0)
    else:
        out["cache_write_1h_tokens"] = 0
    det = get("output_tokens_details")
    th = (det.get("thinking_tokens") if isinstance(det, dict) else getattr(det, "thinking_tokens", None)) if det is not None else None
    out["thinking_tokens"] = int(th or 0)  # part of output_tokens (billed as output)
    return out


def call_cost(model: str, usage: dict, pricing: dict) -> float:
    """USD cost of one API call from its token counts."""
    models = pricing["models"]
    if model not in models:
        raise LLMConfigError(f"no price for model '{model}' in config/llm.json; add it from {pricing['source']}")
    p = models[model]
    prompt = usage["input_tokens"] + usage["cache_creation_input_tokens"] + usage["cache_read_input_tokens"]
    thr = p.get("long_prompt_threshold_tokens")
    r = p["long"] if thr is not None and prompt > thr else p["standard"]
    w1h = usage.get("cache_write_1h_tokens", 0)
    w5m = usage["cache_creation_input_tokens"] - w1h
    usd = (usage["input_tokens"] * r["input"] + usage["output_tokens"] * r["output"] + w5m * r["cache_write_5m"]
           + w1h * r["cache_write_1h"] + usage["cache_read_input_tokens"] * r["cache_read"]) / 1e6
    return round(usd, 8)


# ------------------------------------------------------------------- ledger
class UsageLedger:
    """Append-only JSON-lines record of every request (API calls and cache hits)."""

    def __init__(self, path: Path):
        self.path = Path(path)

    def entries(self) -> list[dict]:
        if not self.path.exists():
            return []
        return [json.loads(l) for l in self.path.read_text().splitlines() if l.strip()]

    def cumulative_usd(self) -> float:
        return round(sum(e["cost_usd"] for e in self.entries()), 8)

    def append(self, entry: dict) -> dict:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        entry = {**entry, "cumulative_usd": round(self.cumulative_usd() + entry["cost_usd"], 8)}
        with self.path.open("a") as f:
            f.write(json.dumps(entry, sort_keys=True) + "\n")
        return entry

    def summary(self) -> dict:
        es = self.entries()
        api = [e for e in es if e["cache"] != "hit"]
        tok = {k: sum(e["usage"].get(k, 0) for e in api) for k in
               ("input_tokens", "output_tokens", "thinking_tokens", "cache_creation_input_tokens", "cache_read_input_tokens")}
        by = lambda key: {v: {"api_calls": sum(1 for e in api if e[key] == v),
                              "cost_usd": round(sum(e["cost_usd"] for e in api if e[key] == v), 8)}
                          for v in sorted({e[key] for e in es})}
        return {"requests": len(es), "api_calls": len(api), "cache_hits": len(es) - len(api), "tokens": tok,
                "cost_usd": self.cumulative_usd(), "by_model": by("model"), "by_purpose": by("purpose")}


# ------------------------------------------------------------------- budget
class BudgetGuard:
    def __init__(self, ledger: UsageLedger, budget: dict):
        self.ledger, self.b = ledger, budget

    def check(self) -> float:
        spent = self.ledger.cumulative_usd()
        if spent >= self.b["stop_usd"]:
            raise BudgetExceeded(
                f"API budget stop reached: US${spent:.4f} spent >= stop limit US${self.b['stop_usd']:.2f}. "
                f"No call made. Contact the instructor before total spending exceeds US${self.b['instructor_contact_usd']:.2f}.")
        if spent >= self.b["warn_usd"]:
            warnings.warn(f"API spending US${spent:.4f} has passed the warning level US${self.b['warn_usd']:.2f}", stacklevel=2)
        return spent


# -------------------------------------------------------------------- cache
class ResponseCache:
    MODES = ("use", "refresh", "off", "replay")

    def __init__(self, directory: Path, mode: str = "use"):
        if mode not in self.MODES:
            raise LLMConfigError(f"cache mode must be one of {self.MODES}, not '{mode}'")
        self.dir, self.mode = Path(directory), mode

    def _p(self, key: str) -> Path:
        return self.dir / key[:2] / f"{key}.json"

    def get(self, key: str):
        if self.mode not in ("use", "replay"):
            return None
        p = self._p(key)
        return json.loads(p.read_text())["response"] if p.exists() else None

    def put(self, key: str, response: dict, meta: dict) -> None:
        if self.mode in ("off", "replay"):
            return
        p = self._p(key)
        p.parent.mkdir(parents=True, exist_ok=True)
        fd, tmp = tempfile.mkstemp(dir=p.parent, suffix=".tmp")
        with os.fdopen(fd, "w") as f:
            json.dump({"key": key, "saved": now(), **meta, "response": response}, f, sort_keys=True)
        os.replace(tmp, p)


def now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def load_config(root: Path) -> dict:
    return json.loads((Path(root) / "config" / "llm.json").read_text())
