"""Step 10: load the forecast-report Agent Skill and check the structure of a draft report.

load_skill()       reads skills/<name>/SKILL.md, checks its frontmatter and required content, hashes it
system_prompt()    puts the skill into Claude's system prompt (how the application uses the skill)
check_report()     structural check of a draft: title, the nine headings in order, the DRAFT line,
                   evidence tags that resolve to fields of the tool results, forbidden wording
provenance_block() the block the application appends below the report
strip_tags()       the same text without evidence tags (for reading)

Full numerical verification (each tagged value against its field) is Step 12.
"""
from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass
from pathlib import Path

HEADINGS = ["## 1. Forecast identification", "## 2. Executive summary", "## 3. Forecast statistics",
            "## 4. Forecast uncertainty", "## 5. Recent model performance", "## 6. Forecast drivers",
            "## 7. Operational recommendations", "## 8. Data quality and limitations", "## 9. Approval status"]
TITLE_PREFIX = "# Forecast explanation — "
DRAFT_LINE = "**Status: DRAFT — awaiting human review. Not approved for publication.**"
FLAGS = ["BAND_CLIPPED_AT_ZERO", "FORECAST_OUTSIDE_OWN_BAND", "NEGATIVE_FORECAST", "FILLED_INPUT_HOURS",
         "RESIDUAL_WINDOW_7D_INCOMPLETE", "RESIDUAL_WINDOW_28D_INCOMPLETE", "MISSING_FIELD", "SENSITIVITY_UNAVAILABLE"]
FORBIDDEN = {"daily energy": "the sum of hourly forecasts must not be called daily energy",
             "expected energy": "the sum of hourly forecasts must not be called expected energy",
             "total consumption": "the sum of hourly forecasts must not be called total consumption"}
JUDGEMENT_WORDS = ["wide", "narrow", "large", "small", "significant", "strong", "weak", "close to actual"]
BRACE_RE = re.compile(r"\{[^{}]*\}")
SEG = r"[A-Za-z_][A-Za-z0-9_]*(?:\[\d+\])*"
TAG_RE = re.compile(r"\{(" + SEG + r"(?:\." + SEG + r")*)\}")
NAME_RE = re.compile(r"^[a-z0-9]+(?:-[a-z0-9]+)*$")


class SkillError(RuntimeError):
    pass


@dataclass(frozen=True)
class Skill:
    name: str
    description: str
    version: str
    path: str
    body: str
    sha256: str

    def info(self) -> dict:
        return {"name": self.name, "version": self.version, "path": self.path, "sha256": self.sha256}


def _frontmatter(text: str) -> tuple[dict, str]:
    if not text.startswith("---\n"):
        raise SkillError("SKILL.md must start with a '---' frontmatter block")
    end = text.find("\n---\n", 4)
    if end < 0:
        raise SkillError("SKILL.md frontmatter is not closed with '---'")
    meta, cur = {}, None
    for line in text[4:end].splitlines():
        if not line.strip():
            continue
        k, _, v = line.strip().partition(":")
        v = v.strip().strip('"').strip("'")
        if line.startswith((" ", "\t")):
            if cur is None:
                raise SkillError(f"indented frontmatter line without a parent key: {line!r}")
            meta[cur][k] = v
        elif v == "":
            cur = k
            meta[k] = {}
        else:
            cur = None
            meta[k] = v
    return meta, text[end + 5:]


def load_skill(path: Path) -> Skill:
    path = Path(path)
    if not path.exists():
        raise SkillError(f"skill not found: {path}")
    raw = path.read_bytes()
    text = raw.decode("utf-8")
    meta, body = _frontmatter(text)
    name, desc = meta.get("name", ""), meta.get("description", "")
    version = (meta.get("metadata") or {}).get("version", "")
    problems = []
    if not NAME_RE.match(name) or len(name) > 64:
        problems.append("name must be lowercase words joined by hyphens, at most 64 characters")
    if name != path.parent.name:
        problems.append(f"name '{name}' must match its folder '{path.parent.name}'")
    if not desc or len(desc) > 1024:
        problems.append("description must be 1-1024 characters")
    if not version:
        problems.append("metadata.version is required")
    for h in HEADINGS:
        if "\n" + h.replace("## ", "### ") + "\n" not in body:
            problems.append(f"skill has no instructions for section '{h[3:]}'")
        if "\n" + h + "\n" not in body:
            problems.append(f"skill's report template lacks the heading '{h}'")
    for f in FLAGS:
        if f"| {f} |" not in body:
            problems.append(f"flag glossary lacks {f}")
    if DRAFT_LINE not in body:
        problems.append("skill does not contain the DRAFT status line")
    if problems:
        raise SkillError("invalid skill: " + "; ".join(problems))
    return Skill(name, desc, version, str(path), body.strip(), hashlib.sha256(raw).hexdigest())


def system_prompt(base: str, skill: Skill | None) -> str:
    if skill is None:
        return base
    return (f"{base}\n\nThe following Agent Skill applies to this task. Follow it exactly.\n\n"
            f"<skill name=\"{skill.name}\" version=\"{skill.version}\">\n{skill.body}\n</skill>")


# ------------------------------------------------------------------ evidence paths
def merge_evidence(evidence: list[dict]) -> dict:
    """Successful tool results merged into one namespace (they share the same header fields).
    `flags` and `caveats` come from the forecast tool, which returns the full lists (the other tools
    return subsets)."""
    ok = [e for e in evidence if not e["is_error"] and isinstance(e["result"], dict)]
    ok.sort(key=lambda e: e["tool"] == "forecast")  # forecast last, so its lists win
    merged: dict = {}
    for e in ok:
        merged.update(e["result"])
    return merged


_MISSING = object()


def resolve(path: str, data):
    cur = data
    for seg in path.split("."):
        m = re.match(r"^([A-Za-z_][A-Za-z0-9_]*)((?:\[\d+\])*)$", seg)
        if not m or not isinstance(cur, dict) or m.group(1) not in cur:
            return _MISSING
        cur = cur[m.group(1)]
        for idx in re.findall(r"\[(\d+)\]", m.group(2)):
            i = int(idx)
            if not isinstance(cur, list) or i >= len(cur):
                return _MISSING
            cur = cur[i]
    return cur


def strip_tags(text: str) -> str:
    return re.sub(r"[ \t]?" + TAG_RE.pattern, "", text)


# ------------------------------------------------------------------ report check
def check_report(text: str, evidence: list[dict], max_words: int = 600, hard_max_words: int = 700) -> dict:
    errors, warnings = [], []
    t = (text or "").strip()
    forecast_ok = any(e["tool"] == "forecast" and not e["is_error"] for e in evidence)
    tags = TAG_RE.findall(t)
    if t.startswith("NO REPORT:"):
        if "\n" in t:
            errors.append("a NO REPORT reply must be a single line")
        if forecast_ok:
            errors.append("NO REPORT given although the forecast tool returned evidence")
        return {"ok": not errors, "kind": "no_report", "errors": errors, "warnings": warnings, "words": 0,
                "tags": 0, "unknown_tags": []}
    if not forecast_ok:
        errors.append("a report was written without successful forecast evidence")
    lines = t.splitlines()
    if not lines or not lines[0].startswith(TITLE_PREFIX) or "(DRAFT)" not in lines[0]:
        errors.append(f"first line must be the title '{TITLE_PREFIX}<day> (DRAFT)'")
    found = [l.strip() for l in lines if l.startswith("## ")]
    if found != HEADINGS:
        missing = [h for h in HEADINGS if h not in found]
        extra = [h for h in found if h not in HEADINGS]
        if missing:
            errors.append("missing sections: " + ", ".join(h[3:] for h in missing))
        if extra:
            errors.append("unexpected sections: " + ", ".join(h[3:] for h in extra))
        if not missing and not extra:
            errors.append("sections are not in the required order")
    sec9 = t.split(HEADINGS[-1], 1)[1] if HEADINGS[-1] in t else ""
    if DRAFT_LINE not in sec9:
        errors.append("section 9 lacks the exact DRAFT status line")
    status_lines = [l for l in lines if l.strip().startswith("**Status:")]
    if len(status_lines) != 1:
        errors.append("there must be exactly one status line")
    for need in ("forecast_id", "source.sha256"):
        if "{" + need + "}" not in sec9:
            errors.append(f"section 9 lacks the tag {{{need}}}")
    low = strip_tags(t).lower()
    for phrase, why in FORBIDDEN.items():
        if phrase in low:
            errors.append(f"forbidden wording '{phrase}': {why}")
    malformed = sorted({m for m in BRACE_RE.findall(t) if not TAG_RE.fullmatch(m)})
    if malformed:
        errors.append(f"{len(malformed)} malformed evidence tag(s) (a tag holds exactly one field path): "
                      + ", ".join(malformed[:6]))
    rest = BRACE_RE.sub("", t)
    if "{" in rest or "}" in rest:
        errors.append("unmatched curly brace")
    for wd in JUDGEMENT_WORDS:
        if re.search(r"\b" + re.escape(wd) + r"\b", low):
            warnings.append(f"judgement word '{wd}' (the skill asks for values, not judgements)")
    ev = merge_evidence(evidence)
    unknown = sorted({p for p in tags if resolve(p, ev) is _MISSING})
    if unknown:
        errors.append(f"{len(unknown)} evidence tag(s) do not name a field of the tool results: " + ", ".join(unknown[:8]))
    nonscalar = sorted({p for p in tags if p not in unknown and isinstance(resolve(p, ev), (list, dict))})
    if nonscalar:
        errors.append(f"{len(nonscalar)} evidence tag(s) name a whole list or object instead of one value: "
                      + ", ".join(nonscalar[:8]))
    words = len(re.findall(r"\S+", "\n".join(l for l in strip_tags(t).splitlines() if not l.startswith("#"))))
    if words > hard_max_words:
        errors.append(f"report has {words} words (limit {max_words}; refused above {hard_max_words})")
    elif words > max_words:
        warnings.append(f"report has {words} words (limit {max_words})")
    if not tags:
        errors.append("the report has no evidence tags")
    return {"ok": not errors, "kind": "report", "errors": errors, "warnings": warnings, "words": words,
            "tags": len(tags), "unknown_tags": unknown}


def provenance_block(result: dict, skill: Skill, check: dict) -> str:
    st = "passed" if check["ok"] else f"FAILED ({len(check['errors'])} error(s))"
    return "\n".join([
        "", "---", "**Provenance (added by the application, not by Claude)**", "",
        f"- Explanation model: {result['model']}",
        f"- Skill: {skill.name} v{skill.version}, SKILL.md SHA-256 {skill.sha256}",
        f"- Evidence manifest SHA-256: {result['evidence_manifest_sha256']}",
        f"- Evidence records: " + (", ".join(f"{s['file']} ({s['sha256']})" for s in result["sources"]) or "none"),
        f"- Run {result['run_id']}: {result['api_calls']} API call(s), {result['cache_hits']} cache hit(s), "
        f"US${result['cost_usd']:.6f}",
        f"- Structure check (Step 10): {st}; numerical verification: pending (Step 12)",
        f"- Approval: pending (Step 14)", ""])
