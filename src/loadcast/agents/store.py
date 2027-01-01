"""Step 11: versioned, write-once storage of reports, evidence, reviews and call traces.

reports/agents/<report_id>/
    report.json        metadata, versions, reviews, publication state (rewritten atomically)
    evidence.json      the exact MCP tool results the explainer received (written once)
    drafts/v1.md       the explainer's ORIGINAL response, byte for byte (written once, read-only)
    drafts/v2.md ...   revisions (explainer revision call or human edit), each written once
    reviews/v1_r1.json review results, each bound to a draft version, its SHA-256 and the evidence SHA-256
    trace.jsonl        one line per Claude call: role, model, time, request hash, cache status, tokens, cost

Nothing here can publish: publish() always refuses in Step 11 and records the attempt; the Step 14
human approval will be the only way to publish.
"""
from __future__ import annotations

import hashlib
import json
import os
import stat
import tempfile
import uuid
from pathlib import Path

from ..llm import canonical, now
from .schemas import APPROVAL_PENDING


class StoreError(RuntimeError):
    pass


class PublicationDenied(PermissionError):
    pass


def sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def evidence_sha256(evidence: list[dict]) -> str:
    return sha256_bytes(canonical(evidence).encode("utf-8"))


class ReportStore:
    def __init__(self, base: Path):
        self.base = Path(base)

    # -------------------------------------------------------------- low level
    def _dir(self, rid: str) -> Path:
        d = self.base / rid
        if not (d / "report.json").exists():
            raise StoreError(f"unknown report {rid}")
        return d

    @staticmethod
    def _write_once(p: Path, data: bytes, readonly: bool = True) -> None:
        p.parent.mkdir(parents=True, exist_ok=True)
        try:
            with open(p, "xb") as f:  # fails if the file exists: originals are never overwritten
                f.write(data)
        except FileExistsError:
            raise StoreError(f"{p.name} already exists and is never overwritten") from None
        if readonly:
            os.chmod(p, stat.S_IRUSR | stat.S_IRGRP | stat.S_IROTH)

    def _save_meta(self, rid: str, meta: dict) -> None:
        d = self.base / rid
        fd, tmp = tempfile.mkstemp(dir=d, suffix=".tmp")
        with os.fdopen(fd, "w") as f:
            json.dump(meta, f, indent=1, ensure_ascii=False)
        os.replace(tmp, d / "report.json")

    def meta(self, rid: str) -> dict:
        return json.loads((self._dir(rid) / "report.json").read_text())

    # -------------------------------------------------------------- reports
    def create(self, *, forecast_day: str, information_cutoff: str | None, forecast_id: str | None,
               evidence: list[dict], sources: list[dict], evidence_manifest_sha256: str, skill: dict | None) -> str:
        rid = f"RPT-{forecast_day}-{uuid.uuid4().hex[:8]}"
        d = self.base / rid
        d.mkdir(parents=True)
        ev = json.dumps(evidence, indent=1, ensure_ascii=False).encode("utf-8")
        self._write_once(d / "evidence.json", ev)
        meta = {"report_id": rid, "created": now(), "forecast_day": forecast_day, "forecast_id": forecast_id,
                "information_cutoff": information_cutoff, "evidence_sha256": evidence_sha256(evidence),
                "evidence_file_sha256": sha256_bytes(ev), "evidence_sources": sources,
                "evidence_manifest_sha256": evidence_manifest_sha256, "skill": skill,
                "versions": [], "reviews": [], "approval_status": APPROVAL_PENDING, "published": False,
                "publication_attempts": []}
        self._save_meta(rid, meta)
        return rid

    def evidence(self, rid: str) -> list[dict]:
        d = self._dir(rid)
        raw = (d / "evidence.json").read_bytes()
        if sha256_bytes(raw) != self.meta(rid)["evidence_file_sha256"]:
            raise StoreError(f"evidence of {rid} changed after it was saved")
        return json.loads(raw)

    def add_version(self, rid: str, text: str, *, author: str, parent: int | None, run: dict | None = None,
                    note: str = "") -> int:
        meta = self.meta(rid)
        v = len(meta["versions"]) + 1
        raw = text.encode("utf-8")
        self._write_once(self._dir(rid) / "drafts" / f"v{v}.md", raw)
        meta["versions"].append({"version": v, "author": author, "parent": parent, "created": now(),
                                 "sha256": sha256_bytes(raw), "file": f"drafts/v{v}.md", "note": note,
                                 "run": run, "review_status": "NOT_REVIEWED", "review": None})
        self._save_meta(rid, meta)
        return v

    def draft(self, rid: str, version: int) -> str:
        meta = self.meta(rid)
        if not 1 <= version <= len(meta["versions"]):
            raise StoreError(f"{rid} has no version {version}")
        raw = (self._dir(rid) / "drafts" / f"v{version}.md").read_bytes()
        if sha256_bytes(raw) != meta["versions"][version - 1]["sha256"]:
            raise StoreError(f"draft v{version} of {rid} changed after it was saved")
        return raw.decode("utf-8")

    def add_review(self, rid: str, version: int, review: dict) -> str:
        meta = self.meta(rid)
        ver = meta["versions"][version - 1]
        k = sum(1 for r in meta["reviews"] if r["version"] == version) + 1
        name = f"v{version}_r{k}.json"
        bound = {**review, "report_id": rid, "version": version, "draft_sha256": ver["sha256"],
                 "evidence_sha256": meta["evidence_sha256"], "reviewed": now()}
        self._write_once(self._dir(rid) / "reviews" / name, json.dumps(bound, indent=1, ensure_ascii=False).encode())
        meta["reviews"].append({"version": version, "file": f"reviews/{name}", "status": review["final_status"],
                                "draft_sha256": ver["sha256"], "evidence_sha256": meta["evidence_sha256"],
                                "reviewed": bound["reviewed"]})
        ver["review_status"], ver["review"] = review["final_status"], f"reviews/{name}"
        self._save_meta(rid, meta)
        return name

    def review(self, rid: str, version: int) -> dict | None:
        ver = self.meta(rid)["versions"][version - 1]
        return json.loads((self._dir(rid) / ver["review"]).read_text()) if ver["review"] else None

    def review_file(self, rid: str, name: str) -> dict:
        return json.loads((self._dir(rid) / "reviews" / name).read_text())

    def trace(self, rid: str, entries: list[dict], role: str, version: int | None) -> None:
        with (self._dir(rid) / "trace.jsonl").open("a") as f:
            for e in entries:
                f.write(json.dumps({**e, "role": role, "version": version}, sort_keys=True) + "\n")

    def traces(self, rid: str) -> list[dict]:
        p = self._dir(rid) / "trace.jsonl"
        return [json.loads(l) for l in p.read_text().splitlines()] if p.exists() else []

    def list(self) -> list[str]:
        return sorted(p.parent.name for p in self.base.glob("RPT-*/report.json")) if self.base.exists() else []

    # -------------------------------------------------------------- publication
    def publish(self, rid: str, version: int, actor: str) -> None:
        """Always refused in Step 11; the attempt is recorded. Step 14 adds the human approval."""
        meta = self.meta(rid)
        meta["publication_attempts"].append({"time": now(), "actor": actor, "version": version, "result": "denied",
                                             "reason": "publication requires the Step 14 human approval"})
        self._save_meta(rid, meta)
        raise PublicationDenied(f"{actor} may not publish {rid} v{version}: publication requires the Step 14 "
                                "human approval of the reviewed draft")

    def verify(self, rid: str) -> list[str]:
        """Integrity check of the stored evidence and every draft; returns problems (empty = intact)."""
        probs = []
        try:
            self.evidence(rid)
        except StoreError as e:
            probs.append(str(e))
        for v in self.meta(rid)["versions"]:
            try:
                self.draft(rid, v["version"])
            except StoreError as e:
                probs.append(str(e))
        return probs
