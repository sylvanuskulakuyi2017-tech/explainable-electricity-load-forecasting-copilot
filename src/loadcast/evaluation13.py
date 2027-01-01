"""Step 13: evaluation of the explanation workflow on 30 held-out forecast origins (R5).

    manifest  -> reports/eval13/manifest.json + preregistration.json (case list and file hashes), written
                 once, before any case is run
    run       -> for each case: explainer original (v1) -> Haiku review -> Sonnet review -> one revision (v2)
                 using the Sonnet findings; resumable, every step saved in reports/eval13/state.json
    report    -> metrics from the stored drafts and reviews (no API call): primary numeric mismatch rate of
                 the originals, reviewers' non-numeric unsupported claims, the separate after-revision rate,
                 and audit.csv for the manual audit of every flagged claim
"""
from __future__ import annotations

import csv
import hashlib
import json
import math
import random
import statistics
from pathlib import Path

from .agents.orchestrator import Orchestrator, load_agents_config
from .copilot import REPO
from .llm import canonical, load_config, now
from .verifier import Verifier, verify

PROTOCOL_FILE = REPO / "config" / "eval13.json"


class ProtocolError(RuntimeError):
    pass


def load_protocol(path: Path | None = None) -> dict:
    return json.loads(Path(path or PROTOCOL_FILE).read_text())


def _sha(p: Path) -> str:
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


# ------------------------------------------------------------------ cases
def select_cases(days: list[str], protocol: dict) -> list[dict]:
    c = protocol["cases"]
    pool = [d for d in days if d not in set(c["excluded_development_days"])]
    n = c["n"]
    if len(pool) < n:
        raise ProtocolError(f"only {len(pool)} eligible days for {n} cases")
    idx = [math.floor(i * (len(pool) - 1) / (n - 1) + 0.5) for i in range(n)]
    if len(set(idx)) != n:
        raise ProtocolError("the selection rule produced duplicate days")
    return [{"case": f"C{i + 1:02d}", "i": i, "pool_index": k, "forecast_day": pool[k], "issue_time": c["issue_time"]}
            for i, k in enumerate(idx)]


def hashes(root: Path, protocol: dict) -> dict:
    out = {}
    for rel in protocol["preregistered_files"]:
        base = root if rel.startswith("evidence/") else REPO
        out[rel] = _sha(base / rel)
    return out


def write_manifest(root: Path, protocol: dict, protocol_path: Path | None = None) -> dict:
    out = Path(root) / protocol["output_dir"]
    if (out / "preregistration.json").exists():
        raise ProtocolError(f"{out / 'preregistration.json'} already exists; the pre-registration is written once")
    days = [r["forecast_day"] for r in csv.DictReader((Path(root) / "evidence" / "index.csv").open())]
    cases = select_cases(days, protocol)
    out.mkdir(parents=True, exist_ok=True)
    manifest = {"created": now(), "protocol_version": protocol["version"], "rule": protocol["cases"]["rule"],
                "pool_size": len(days) - len(set(protocol["cases"]["excluded_development_days"]) & set(days)),
                "excluded_development_days": protocol["cases"]["excluded_development_days"], "cases": cases}
    (out / "manifest.json").write_text(json.dumps(manifest, indent=1))
    agents, llm = load_agents_config(), load_config(root)
    prereg = {"created": manifest["created"], "manifest_sha256": _sha(out / "manifest.json"),
              "protocol": protocol, "file_sha256": hashes(root, protocol),
              "models": {"explainer": agents["roles"]["explainer"]["model"],
                         "reviewers": [r["model"] for r in protocol["reviewers"]]},
              "cumulative_usd_before": llm and _ledger_total(root, llm)}
    (out / "preregistration.json").write_text(json.dumps(prereg, indent=1))
    (out / "preregistration.json.sha256").write_text(_sha(out / "preregistration.json") + "  preregistration.json\n")
    return {"manifest": manifest, "preregistration": prereg}


def _ledger_total(root: Path, llm: dict) -> float:
    from .llm import UsageLedger
    return UsageLedger(Path(root) / llm["ledger"]).cumulative_usd()


def check_preregistration(root: Path, protocol: dict) -> dict:
    out = Path(root) / protocol["output_dir"]
    p = out / "preregistration.json"
    if not p.exists():
        raise ProtocolError("no pre-registration: run the manifest step first and commit it")
    if _sha(p) != (out / "preregistration.json.sha256").read_text().split()[0]:
        raise ProtocolError("preregistration.json changed after it was written")
    prereg = json.loads(p.read_text())
    if _sha(out / "manifest.json") != prereg["manifest_sha256"]:
        raise ProtocolError("manifest.json changed after the pre-registration")
    now_h = hashes(root, prereg["protocol"])
    changed = [f for f, h in prereg["file_sha256"].items() if now_h.get(f) != h]
    if changed:
        raise ProtocolError("files changed since the pre-registration: " + ", ".join(changed))
    return prereg


# ------------------------------------------------------------------ run
def _orcs(root: Path, protocol: dict, **ctx) -> dict:
    store = Path(root) / protocol["output_dir"] / "reports"
    out = {}
    for r in protocol["reviewers"]:
        ag = load_agents_config()
        ag["roles"]["reviewer"]["model"] = r["model"]
        out[r["label"]] = Orchestrator(root, store_dir=store, agents_config=ag, cache_mode=protocol["cache_mode"],
                                       purpose="eval13", **ctx)
    return out


def run(root: Path, protocol: dict, *, revise: bool = True, limit: int | None = None, log=print, **ctx) -> dict:
    """Runs every case step that is not done yet. Step order per case: explain, review:haiku,
    review:sonnet (last, so it is the version's latest review), revise (with the Sonnet findings)."""
    prereg = check_preregistration(root, protocol)
    out = Path(root) / protocol["output_dir"]
    manifest = json.loads((out / "manifest.json").read_text())
    sp = out / "state.json"
    state = json.loads(sp.read_text()) if sp.exists() else {"cases": {}}
    orcs = _orcs(root, protocol, **ctx)
    default = next(r["label"] for r in protocol["reviewers"] if r.get("default"))
    order = [r["label"] for r in protocol["reviewers"] if r["label"] != default] + [default]

    def save():
        tmp = sp.with_suffix(".tmp")
        tmp.write_text(json.dumps(state, indent=1))
        tmp.replace(sp)

    for c in manifest["cases"][:limit]:
        st = state["cases"].setdefault(c["case"], {"forecast_day": c["forecast_day"], "steps": {}})
        try:
            if "explain" not in st["steps"]:
                s = orcs[default].create_report(c["forecast_day"], review=False)
                st["report_id"] = s["report_id"]
                st["steps"]["explain"] = {"time": now(), "version": 1}
                save()
                log(f"{c['case']} {c['forecast_day']}: original draft {s['report_id']}")
            rid = st["report_id"]
            for lab in order:
                k = f"review:{lab}"
                if k not in st["steps"]:
                    s = orcs[lab].review(rid, 1)
                    name = orcs[lab].store.meta(rid)["versions"][0]["review"].split("/")[-1]
                    st["steps"][k] = {"time": now(), "status": s["review_status"], "review": name}
                    save()
                    log(f"{c['case']}: {lab} review {s['review_status']}")
            if revise and "revise" not in st["steps"]:
                rname = st["steps"][f"review:{protocol['revision_uses_reviewer']}"]["review"]
                s = orcs[default].revise(rid, 1, review=False, review_name=rname)
                st["steps"]["revise"] = {"time": now(), "version": s["version"], "from_review": rname}
                save()
                log(f"{c['case']}: revision v{s['version']}")
        except Exception as e:  # noqa: BLE001 - recorded, the run goes on with the next case
            st["error"] = f"{type(e).__name__}: {e}"
            save()
            log(f"{c['case']}: STOPPED ({st['error']})")
            if type(e).__name__ in ("BudgetExceeded", "LLMConfigError", "ProtocolError"):
                raise
        else:
            st.pop("error", None)
            save()
    state["preregistration_sha256"] = _sha(out / "preregistration.json")
    save()
    return state


# ------------------------------------------------------------------ metrics
def numeric(c: dict, protocol: dict) -> bool:
    return c["status"] != "ignored" and c["kind"] in protocol["metrics"]["primary"]["numerical_claim_kinds"]


def bootstrap_ci(pairs: list[tuple[int, int]], n: int = 10000, seed: int = 13) -> tuple[float, float]:
    rng = random.Random(seed)
    vals = []
    for _ in range(n):
        s = [pairs[rng.randrange(len(pairs))] for _ in pairs]
        tot = sum(b for _, b in s)
        vals.append(100 * sum(a for a, _ in s) / tot if tot else 0.0)
    vals.sort()
    return round(vals[int(0.025 * n)], 2), round(vals[int(0.975 * n) - 1], 2)


def _rate(claims: list[dict], protocol: dict) -> dict:
    num = [c for c in claims if numeric(c, protocol)]
    mis = [c for c in num if c["status"] != "correct"]
    return {"claims": len(num), "mismatches": len(mis), "rate_pct": round(100 * len(mis) / len(num), 2) if num else None,
            "incorrect": sum(c["status"] == "incorrect" for c in num),
            "unsupported": sum(c["status"] == "unsupported" for c in num),
            "unparseable": sum(c["status"] == "unparseable" for c in num)}


def _has_number(text: str, vf: Verifier) -> bool:
    return any(c.kind != "id" and c.status != "ignored" for c in vf.extract(text))


def report(root: Path, protocol: dict, audit_path: Path | None = None) -> dict:
    out = Path(root) / protocol["output_dir"]
    manifest = json.loads((out / "manifest.json").read_text())
    state = json.loads((out / "state.json").read_text())
    orc = _orcs(root, protocol)[next(r["label"] for r in protocol["reviewers"] if r.get("default"))]
    vf = Verifier()
    cats = set(("unsupported_causality", "unsupported_claim"))
    rows, claims_v1, claims_v2, id_claims, audit_rows = [], [], [], [], []
    rev_stats = {r["label"]: {"findings": 0, "non_numeric_unsupported": 0, "drafts_with_nnu": 0, "status": {},
                              "categories": {}, "cost_usd": 0.0, "reviewed": 0} for r in protocol["reviewers"]}
    label_of = {r["model"]: r["label"] for r in protocol["reviewers"]}
    for c in manifest["cases"]:
        st = state["cases"].get(c["case"])
        row = {"case": c["case"], "forecast_day": c["forecast_day"], "done": bool(st and "explain" in st["steps"]),
               "error": (st or {}).get("error")}
        if not row["done"]:
            rows.append(row)
            continue
        rid = st["report_id"]
        meta = orc.store.meta(rid)
        ev = orc.store.evidence(rid)
        v1 = orc.store.draft(rid, 1)
        r1 = verify(v1, ev)
        run1 = meta["versions"][0]["run"] or {}
        cl = [dict(x, case=c["case"], forecast_day=c["forecast_day"]) for x in r1["claims"]]
        claims_v1 += cl
        id_claims += [x for x in cl if x["kind"] == "id"]
        rate = _rate(cl, protocol)
        row.update(report_id=rid, complete=run1.get("complete"), stop_reason=run1.get("stop_reason"),
                   **{f"v1_{k}": v for k, v in rate.items()})
        for x in cl:
            if numeric(x, protocol) and x["status"] != "correct":
                audit_rows.append({"case": c["case"], "forecast_day": c["forecast_day"], "line": x["line"] + 1,
                                   "claim": x["raw"], "kind": x["kind"], "status": x["status"], "subtype": x["subtype"],
                                   "field": x["field"], "field_value": x["field_value"], "reason": x["reason"],
                                   "context": x["context"], "audit_label": "", "audit_note": ""})
        for rv in meta["reviews"]:
            if rv["version"] != 1:
                continue
            rec = orc.store.review_file(rid, rv["file"].split("/")[-1])
            lab = label_of.get(rec.get("reviewer_model"), rec.get("reviewer_model") or "none")
            if lab not in rev_stats:
                continue
            s = rev_stats[lab]
            s["reviewed"] += 1
            s["status"][rec["final_status"]] = s["status"].get(rec["final_status"], 0) + 1
            s["cost_usd"] = round(s["cost_usd"] + (rec.get("cost_usd") or 0), 6)
            rf = [f for f in rec["findings"] if f["source"] == "reviewer"]
            s["findings"] += len(rf)
            for f in rf:
                s["categories"][f["category"]] = s["categories"].get(f["category"], 0) + 1
            nnu = [f for f in rf if f["category"] in cats and not _has_number(f["claim"], vf)]
            s["non_numeric_unsupported"] += len(nnu)
            s["drafts_with_nnu"] += bool(nnu)
            row[f"{lab}_status"] = rec["final_status"]
            row[f"{lab}_nnu"] = len(nnu)
        if len(meta["versions"]) >= 2:
            r2 = verify(orc.store.draft(rid, 2), ev)
            cl2 = [dict(x, case=c["case"]) for x in r2["claims"]]
            claims_v2 += cl2
            row.update({f"v2_{k}": v for k, v in _rate(cl2, protocol).items()})
        rows.append(row)
    done = [r for r in rows if r["done"]]
    prim = _rate(claims_v1, protocol)
    pairs = [(r["v1_mismatches"], r["v1_claims"]) for r in done if r.get("v1_claims")]
    per = [r["v1_rate_pct"] for r in done if r.get("v1_rate_pct") is not None]
    breakdown = {}
    for key in ("subtype", "kind", "section"):
        d = {}
        for x in claims_v1:
            if numeric(x, protocol) and x["status"] != "correct":
                d[str(x[key])] = d.get(str(x[key]), 0) + 1
        breakdown[key] = dict(sorted(d.items(), key=lambda t: -t[1]))
    for s in rev_stats.values():
        s["mean_nnu_per_draft"] = round(s["non_numeric_unsupported"] / s["reviewed"], 3) if s["reviewed"] else None
        s["share_drafts_with_nnu_pct"] = round(100 * s["drafts_with_nnu"] / s["reviewed"], 1) if s["reviewed"] else None
    result = {
        "created": now(), "cases_planned": len(manifest["cases"]), "cases_done": len(done),
        "incomplete_drafts": sum(1 for r in done if r.get("complete") is False),
        "primary": {**prim, "label": protocol["metrics"]["primary"]["name"],
                    "ci95_pct": bootstrap_ci(pairs) if pairs else None,
                    "per_case": {"mean": round(statistics.mean(per), 2) if per else None,
                                 "median": round(statistics.median(per), 2) if per else None,
                                 "min": min(per) if per else None, "max": max(per) if per else None},
                    "breakdown": breakdown},
        "identifiers": {"claims": len(id_claims), "mismatches": sum(x["status"] not in ("correct", "ignored") for x in id_claims)},
        "reviewer_non_numeric_unsupported": rev_stats,
        "after_revision": {"label": protocol["metrics"]["optional_after_revision"]["label"], **_rate(claims_v2, protocol),
                           "drafts": sum(1 for r in done if "v2_claims" in r)} if claims_v2 else None,
        "rows": rows}
    if audit_path and Path(audit_path).exists():
        labels = list(csv.DictReader(Path(audit_path).open()))
        lab = [x["audit_label"].strip() for x in labels]
        if len(labels) != prim["mismatches"]:
            raise ProtocolError(f"audit file has {len(labels)} rows, the primary metric has {prim['mismatches']} mismatches")
        if any(x not in ("explainer_error", "verifier_gap") for x in lab):
            raise ProtocolError("every audit_label must be explainer_error or verifier_gap")
        ee = lab.count("explainer_error")
        result["audit"] = {"flagged": len(lab), "explainer_errors": ee, "verifier_gaps": lab.count("verifier_gap"),
                           "audited_rate_pct": round(100 * ee / prim["claims"], 2) if prim["claims"] else None,
                           "verifier_precision_pct": round(100 * ee / len(lab), 1) if lab else None,
                           "note": "the automatic rate stays the primary result"}
    out.mkdir(parents=True, exist_ok=True)
    (out / "results.json").write_text(json.dumps(result, indent=1, ensure_ascii=False, default=str))
    if True:  # the template is rewritten every time; the filled copy is audit.csv
        with (out / "audit_template.csv").open("w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(audit_rows[0]) if audit_rows else ["case"])
            w.writeheader()
            w.writerows(audit_rows)
    with (out / "claims_v1.csv").open("w", newline="") as f:
        keys = ["case", "forecast_day", "line", "section", "raw", "kind", "unit", "status", "subtype", "basis", "entry",
                "field", "field_value", "reason", "context"]
        w = csv.DictWriter(f, fieldnames=keys, extrasaction="ignore")
        w.writeheader()
        w.writerows([dict(x, line=x["line"] + 1) for x in claims_v1])
    (out / "results.md").write_text(render_md(result))
    return result


def render_md(r: dict) -> str:
    p = r["primary"]
    L = ["# Step 13 results", "",
         f"Cases: {r['cases_done']} of {r['cases_planned']} done; incomplete original drafts: {r['incomplete_drafts']}.", "",
         "## Primary: numeric mismatch rate of the original explanations (v1, before review or revision)", "",
         f"**{p['rate_pct']}%** = {p['mismatches']} mismatched / {p['claims']} quoted numerical claims "
         f"(incorrect {p['incorrect']}, unsupported {p['unsupported']}, unparseable {p['unparseable']}); "
         f"95% bootstrap CI over cases {p['ci95_pct']}.",
         f"Per case: mean {p['per_case']['mean']}%, median {p['per_case']['median']}%, range {p['per_case']['min']}–{p['per_case']['max']}%.",
         f"Identifiers (not in the rate): {r['identifiers']['claims']} claims, {r['identifiers']['mismatches']} mismatched.", "",
         "Mismatches by subtype: " + (", ".join(f"{k} {v}" for k, v in p["breakdown"]["subtype"].items()) or "none"), ""]
    if r.get("audit"):
        a = r["audit"]
        L += [f"Audit: {a['flagged']} flagged claims = {a['explainer_errors']} explainer errors + {a['verifier_gaps']} verifier gaps; "
              f"audited rate {a['audited_rate_pct']}%; verifier precision {a['verifier_precision_pct']}%.", ""]
    L += ["## Reviewers: non-numeric unsupported claims (separate metric)", "",
          "| Reviewer | Drafts reviewed | Findings | Non-numeric unsupported | Mean per draft | Drafts with ≥1 | Statuses | Cost |",
          "|---|---|---|---|---|---|---|---|"]
    for lab, s in r["reviewer_non_numeric_unsupported"].items():
        L.append(f"| {lab} | {s['reviewed']} | {s['findings']} | {s['non_numeric_unsupported']} | {s['mean_nnu_per_draft']} | "
                 f"{s['share_drafts_with_nnu_pct']}% | {s['status']} | US${s['cost_usd']} |")
    if r.get("after_revision"):
        a = r["after_revision"]
        L += ["", f"## {a['label']}", "",
              f"{a['rate_pct']}% = {a['mismatches']} / {a['claims']} numerical claims in {a['drafts']} revised drafts (v2)."]
    L += ["", "## Cases", "", "| Case | Day | v1 claims | v1 mismatches | v1 rate | Sonnet | Haiku | v2 rate | Error |",
          "|---|---|---|---|---|---|---|---|---|"]
    for x in r["rows"]:
        L.append(f"| {x['case']} | {x['forecast_day']} | {x.get('v1_claims', '')} | {x.get('v1_mismatches', '')} | "
                 f"{x.get('v1_rate_pct', '')} | {x.get('sonnet_status', '')} | {x.get('haiku_status', '')} | "
                 f"{x.get('v2_rate_pct', '')} | {x.get('error') or ''} |")
    return "\n".join(L) + "\n"
