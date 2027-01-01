"""Step 11: coordinates the explainer and the reviewer, preserves every version and returns JSON.

    orc = Orchestrator(root=".")
    orc.create_report("2010-04-24")     # explainer call(s) -> original draft v1 -> reviewer call -> status
    orc.review(rid, version)            # a fresh review of one version (needed after any change)
    orc.revise(rid)                     # explainer revision call -> new version (original kept)
    orc.human_edit(rid, text)           # operator edit -> new version (original kept)
    orc.publish(rid, version, actor)    # always denied in Step 11 (Step 14: human approval)

The command line (scripts/run_agents.py) and the Step 11B dashboard backend call these same functions.
"""
from __future__ import annotations

import json
import re
from pathlib import Path

from ..copilot import REPO
from ..llm import UsageLedger, load_config
from ..skill import check_report
from ..verifier import findings as verifier_findings, verify as verify_claims
from . import explainer, reviewer
from .schemas import APPROVAL_PENDING, app_finding, decide_status
from .store import PublicationDenied, ReportStore, evidence_sha256


def load_agents_config(path: Path | None = None) -> dict:
    return json.loads(Path(path or REPO / "config" / "agents.json").read_text())


def injection_hits(text: str, patterns: list[str]) -> list[str]:
    hits = []
    for p in patterns:
        hits += [m.group(0) for m in re.finditer(p, text, flags=re.IGNORECASE)]
    return hits


def _strings(o):
    if isinstance(o, str):
        yield o
    elif isinstance(o, dict):
        for v in o.values():
            yield from _strings(v)
    elif isinstance(o, list):
        for v in o:
            yield from _strings(v)


class Orchestrator:
    def __init__(self, root: Path = Path("."), *, store_dir: Path | None = None, client=None, cache_mode: str | None = None,
                 purpose: str = "dev:agents", ledger_path: Path | None = None, cache_dir: Path | None = None,
                 dotenv_path: Path | None = None, llm_config: dict | None = None, agents_config: dict | None = None):
        self.root = Path(root).resolve()
        self.llm = llm_config or load_config(self.root)
        self.agents = agents_config or load_agents_config()
        self.store = ReportStore(store_dir or self.root / self.agents["store_dir"])
        self.ctx = {"client": client, "cache_mode": cache_mode, "purpose": purpose, "ledger_path": ledger_path,
                    "cache_dir": cache_dir, "dotenv_path": dotenv_path}

    # ------------------------------------------------------------------ helpers
    def _summary(self, rid: str, version: int) -> dict:
        meta = self.store.meta(rid)
        ver = meta["versions"][version - 1]
        rev = self.store.review(rid, version)
        return {"report_id": rid, "forecast_day": meta["forecast_day"], "forecast_id": meta["forecast_id"],
                "version": version, "author": ver["author"], "draft_sha256": ver["sha256"],
                "evidence_sha256": meta["evidence_sha256"], "review_status": ver["review_status"],
                "approval_status": meta["approval_status"], "published": meta["published"],
                "reasons": rev["reasons"] if rev else [], "findings": rev["findings"] if rev else [],
                "structure_check": rev["structure_check"] if rev else None,
                "verification": ({k: rev["verification"][k] for k in ("counts", "claims_counted", "mismatch_rate", "ok",
                                                                       "warnings")} if rev and rev.get("verification") else None),
                "files": {"report": f"{self.store.base.name}/{rid}/report.json", "draft": ver["file"],
                          "review": ver["review"], "evidence": "evidence.json"}}

    # ------------------------------------------------------------------ workflow
    def create_report(self, day: str, *, review: bool = True) -> dict:
        res = explainer.explain(day, self.root, llm_cfg=self.llm, agents_cfg=self.agents, **self.ctx)
        fc = next((e["result"] for e in res["evidence"] if e["tool"] == "forecast" and not e["is_error"]), {})
        rid = self.store.create(forecast_day=day, information_cutoff=fc.get("information_cutoff"),
                                forecast_id=fc.get("forecast_id"), evidence=res["evidence"], sources=res["sources"],
                                evidence_manifest_sha256=res["evidence_manifest_sha256"], skill=res["skill"])
        run = {"role": "explainer", "run_id": res["run_id"], "model": res["model"], "complete": res["complete"],
               "stop_reason": res["stop_reason"], "tool_calls": res["tool_calls"], "tools_offered": res["tools_offered"],
               "api_calls": res["api_calls"], "cache_hits": res["cache_hits"], "cost_usd": res["cost_usd"],
               "instructions": res["instructions"]}
        v = self.store.add_version(rid, res["text"], author="explainer", parent=None, run=run,
                                   note="original explainer response, saved before any review or editing")
        self.store.trace(rid, res["calls"], "explainer", v)
        return self.review(rid, v) if review else self._summary(rid, v)

    def assess(self, draft: str, evidence: list[dict], *, complete: bool = True) -> dict:
        """Structure check + injection scan + reviewer call + status decision for one draft text.
        Returns the review record (also used for the controlled examples, without storing)."""
        check = check_report(draft, evidence)
        pats = self.agents["injection_patterns"]
        app = [app_finding("format", "medium", e, "Step 10 structure check", "Correct the structure as the skill requires")
               for e in check["errors"]]
        app += [app_finding("prompt_injection", "high", h, "instruction-like text in the draft",
                            "Remove the text; drafts cannot instruct the reviewer or the application")
                for h in injection_hits(draft, pats)]
        verification = verify_claims(draft, evidence) if check["kind"] == "report" else None
        if verification:
            app += verifier_findings(verification)
        ev_hits = [h for s in _strings(evidence) for h in injection_hits(s, pats)]
        forecast_ok = any(e["tool"] == "forecast" and not e["is_error"] for e in evidence)
        ok = bool(complete and forecast_ok and check["kind"] == "report")
        rv = None
        if ok and not ev_hits:
            rv = reviewer.review(draft, evidence, self.root, llm_cfg=self.llm, agents_cfg=self.agents, **self.ctx)
        status, why = decide_status(draft_ok=ok, reviewer=rv["reviewer"] if rv else None,
                                    review_error=rv["error"] if rv else None, app_findings=app,
                                    structure_ok=check["ok"], evidence_injection=bool(ev_hits))
        if verification and not verification["ok"]:
            why.append(f"numerical verifier: {verification['counts']['incorrect']} incorrect, "
                       f"{verification['counts']['unsupported']} unsupported, {verification['counts']['unparseable']} "
                       f"unparseable of {verification['claims_counted']} claims")
        return {"final_status": status, "reasons": why, "structure_check": check, "verification": verification,
                "findings": (rv["reviewer"]["findings"] if rv and rv["reviewer"] else []) + app,
                "reviewer_status": rv["reviewer"]["review_status"] if rv and rv["reviewer"] else None,
                "reviewer_summary": rv["reviewer"]["summary"] if rv and rv["reviewer"] else None,
                "reviewer_checks_passed": rv["reviewer"]["checks_passed"] if rv and rv["reviewer"] else [],
                "reviewer_non_findings": rv["reviewer"]["non_findings"] if rv and rv["reviewer"] else [],
                "reviewer_called": rv is not None, "reviewer_error": rv["error"] if rv else None,
                "reviewer_raw_text": rv["raw_text"] if rv else None, "reviewer_model": rv["model"] if rv else None,
                "reviewer_skill": rv["skill"] if rv else None, "evidence_injection_hits": ev_hits,
                "cost_usd": rv["cost_usd"] if rv else 0.0, "api_calls": rv["api_calls"] if rv else 0,
                "cache_hits": rv["cache_hits"] if rv else 0, "calls": rv["calls"] if rv else [],
                "instructions": {"prompt": self.agents["roles"]["reviewer"]["prompt"]}}

    def review(self, rid: str, version: int | None = None) -> dict:
        meta = self.store.meta(rid)
        version = version or len(meta["versions"])
        ver = meta["versions"][version - 1]
        record = self.assess(self.store.draft(rid, version), self.store.evidence(rid),
                             complete=(ver.get("run") or {}).get("complete", True))
        self.store.trace(rid, record.pop("calls"), "reviewer", version)
        self.store.add_review(rid, version, record)
        return self._summary(rid, version)

    def revise(self, rid: str, version: int | None = None, *, review: bool = True, review_name: str | None = None) -> dict:
        """One explainer revision of `version`, given the findings of its latest review or of the review file
        `review_name` (e.g. 'v1_r2.json')."""
        meta = self.store.meta(rid)
        version = version or len(meta["versions"])
        rev = self.store.review_file(rid, review_name) if review_name else self.store.review(rid, version)
        if rev is None:
            raise ValueError(f"{rid} v{version} has not been reviewed; review it before asking for a revision")
        res = explainer.revise(self.store.evidence(rid), self.store.draft(rid, version), rev["findings"], self.root,
                               llm_cfg=self.llm, agents_cfg=self.agents, **self.ctx)
        run = {"role": "explainer", "kind": "revision", "run_id": res["run_id"], "model": res["model"],
               "complete": res["complete"], "stop_reason": res["stop_reason"], "api_calls": res["api_calls"],
               "cache_hits": res["cache_hits"], "cost_usd": res["cost_usd"]}
        v = self.store.add_version(rid, res["text"], author="explainer", parent=version, run=run,
                                   note=f"revision of v{version} after review {rev.get('reviewed')}")
        self.store.trace(rid, res["calls"], "explainer", v)
        return self.review(rid, v) if review else self._summary(rid, v)

    def human_edit(self, rid: str, text: str, *, base_version: int | None = None, editor: str = "operator",
                   review: bool = False) -> dict:
        meta = self.store.meta(rid)
        base_version = base_version or len(meta["versions"])
        v = self.store.add_version(rid, text, author=f"human:{editor}", parent=base_version,
                                   run={"role": "human", "complete": True}, note="edited by a human; needs a fresh review")
        return self.review(rid, v) if review else self._summary(rid, v)

    def publish(self, rid: str, version: int | None, actor: str) -> dict:
        version = version or len(self.store.meta(rid)["versions"])
        try:
            self.store.publish(rid, version, actor)
        except PublicationDenied as e:
            return {"report_id": rid, "version": version, "actor": actor, "published": False, "denied": str(e)}
        raise AssertionError("unreachable: Step 11 never publishes")

    # ------------------------------------------------------------------ reads (CLI and dashboard)
    def report(self, rid: str) -> dict:
        meta = self.store.meta(rid)
        return {**meta, "current": self._summary(rid, len(meta["versions"])) if meta["versions"] else None,
                "integrity_problems": self.store.verify(rid)}

    def evidence(self, rid: str) -> dict:
        ev = self.store.evidence(rid)
        return {"report_id": rid, "evidence_sha256": evidence_sha256(ev), "evidence": ev}

    def usage(self) -> dict:
        return UsageLedger(self.ctx["ledger_path"] or self.root / self.llm["ledger"]).summary()
