"""Step 11: structured responses and statuses of the explainer/reviewer workflow."""
from __future__ import annotations

import re

REVIEW_STATUSES = ["PASS", "REVISION_REQUIRED", "BLOCKED"]
SEVERITIES = ["high", "medium", "low"]
CATEGORIES = ["incorrect_value", "wrong_timestamp", "unit_error", "sign_error", "unsupported_causality",
              "unsupported_claim", "invented_value", "missing_uncertainty", "missing_limitation",
              "missing_evidence_acknowledgement", "missing_flag", "contradiction", "recommendation_rule",
              "identity_error", "tag_error", "prompt_injection", "format"]
NON_FINDING_RE = re.compile(r"^\s*(none|n/?a|no change|no changes|nothing|keep( it)? as is|keep[;.,]|no action|"
                            r"no correction)|\boptional(ly)?\b", re.IGNORECASE)
NO_RULE_RE = re.compile(r"^\s*(|none|n/?a|-|unknown|not applicable)\s*\.?\s*$", re.IGNORECASE)
MAX_FINDINGS = 12
FINDING_FIELDS = ["category", "severity", "rule", "claim", "evidence", "reason", "recommendation"]
APPROVAL_PENDING = "PENDING_HUMAN_APPROVAL (Step 14)"

# JSON schema sent as output_config.format; every property is required (the 5.5 models may skip an
# optional one) and enum casing is normalised again by validate_review().
REVIEW_SCHEMA = {
    "type": "object",
    "properties": {
        "review_status": {"type": "string", "enum": REVIEW_STATUSES},
        "summary": {"type": "string"},
        "checks_passed": {"type": "array", "items": {"type": "string"}},
        "findings": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "category": {"type": "string", "enum": CATEGORIES},
                    "severity": {"type": "string", "enum": SEVERITIES},
                    "rule": {"type": "string"},
                    "claim": {"type": "string"},
                    "evidence": {"type": "string"},
                    "reason": {"type": "string"},
                    "recommendation": {"type": "string"},
                },
                "required": FINDING_FIELDS,
                "additionalProperties": False,
            },
        },
    },
    "required": ["review_status", "summary", "checks_passed", "findings"],
    "additionalProperties": False,
}
TOP_FIELDS = ["review_status", "summary", "checks_passed", "findings"]


class ReviewFormatError(ValueError):
    pass


def _norm(s: str) -> str:
    return re.sub(r"\s+", " ", s.replace("−", "-").replace("′", "'")).strip().lower()


def validate_review(obj, draft: str) -> dict:
    """Check the reviewer's JSON against the schema (the API does not guarantee it for these models),
    normalise enum casing and record whether each quoted claim really occurs in the draft."""
    if not isinstance(obj, dict):
        raise ReviewFormatError("review is not a JSON object")
    missing = [k for k in TOP_FIELDS if k not in obj]
    if missing:
        raise ReviewFormatError(f"review lacks {missing}")
    extra = set(obj) - set(TOP_FIELDS)
    if extra:
        raise ReviewFormatError(f"review has unexpected fields {sorted(extra)}")
    status = str(obj["review_status"]).strip().upper()
    if status not in REVIEW_STATUSES:
        raise ReviewFormatError(f"invalid review_status {obj['review_status']!r}")
    if not isinstance(obj["findings"], list):
        raise ReviewFormatError("findings is not a list")
    if not isinstance(obj["checks_passed"], list):
        raise ReviewFormatError("checks_passed is not a list")
    nd = _norm(draft)
    out, non = [], []
    for i, f in enumerate(obj["findings"]):
        if not isinstance(f, dict) or set(f) != set(FINDING_FIELDS):
            raise ReviewFormatError(f"finding {i} must have exactly the fields {FINDING_FIELDS}")
        cat, sev = str(f["category"]).strip().lower(), str(f["severity"]).strip().lower()
        if cat not in CATEGORIES:
            raise ReviewFormatError(f"finding {i}: unknown category {f['category']!r}")
        if sev not in SEVERITIES:
            raise ReviewFormatError(f"finding {i}: unknown severity {f['severity']!r}")
        claim = str(f["claim"])
        omission = claim.strip().lower().startswith("[omission]")
        item = {"category": cat, "severity": sev, "rule": str(f["rule"]), "claim": claim, "evidence": str(f["evidence"]),
                "reason": str(f["reason"]), "recommendation": str(f["recommendation"]), "source": "reviewer",
                "claim_found_in_draft": None if omission else (_norm(claim) in nd if claim.strip() else False)}
        # a "finding" that asks for no (or only an optional) change, or names no rule, is recorded but not counted
        why_not = ("asks for no change" if NON_FINDING_RE.search(item["recommendation"]) and
                   (NON_FINDING_RE.match(item["recommendation"]) or "optional" in item["recommendation"].lower())
                   else "names no rule" if NO_RULE_RE.match(item["rule"]) else None)
        if why_not:
            non.append({**item, "not_counted_because": why_not})
        else:
            out.append(item)
    return {"review_status": status, "summary": str(obj["summary"]),
            "checks_passed": [str(c) for c in obj["checks_passed"]], "findings": out, "non_findings": non,
            "too_many_findings": len(out) > MAX_FINDINGS}


def app_finding(category: str, severity: str, claim: str, reason: str, recommendation: str,
                evidence: str = "application check", rule: str = "application check") -> dict:
    return {"category": category, "severity": severity, "rule": rule, "claim": claim, "evidence": evidence, "reason": reason,
            "recommendation": recommendation, "source": "application", "claim_found_in_draft": None}


def decide_status(*, draft_ok: bool, reviewer: dict | None, review_error: str | None, app_findings: list[dict],
                  structure_ok: bool, evidence_injection: bool) -> tuple[str, list[str]]:
    """Final review status of one draft version (config/agents.json status_rules). Returns the status
    and the reasons that decided it."""
    why = []
    if not draft_ok:
        return "BLOCKED", ["the draft is incomplete or no report was written, or the forecast evidence is missing"]
    if evidence_injection:
        return "BLOCKED", ["the evidence text contains an instruction-like pattern"]
    if review_error:
        return "BLOCKED", [f"review could not finish: {review_error}"]
    if reviewer["review_status"] == "BLOCKED":
        return "BLOCKED", ["the reviewer returned BLOCKED"]
    findings = reviewer["findings"] + app_findings
    if reviewer["review_status"] == "PASS" and reviewer["findings"]:
        why.append("reviewer said PASS but listed findings: raised to REVISION_REQUIRED")
    if findings:
        why.append(f"{len(findings)} finding(s)")
    if not structure_ok:
        why.append("the Step 10 structure check failed")
    if reviewer["review_status"] == "REVISION_REQUIRED" and (findings or not structure_ok):
        why.append("the reviewer returned REVISION_REQUIRED")
    elif reviewer["review_status"] == "REVISION_REQUIRED":
        why.append("the reviewer returned REVISION_REQUIRED without any finding that asks for a change: kept, "
                   "for the operator to judge")
    if why:
        return "REVISION_REQUIRED", why
    return "PASS", ["no finding and the structure check passed"]
