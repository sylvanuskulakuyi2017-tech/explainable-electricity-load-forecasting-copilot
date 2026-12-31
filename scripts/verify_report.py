"""Step 12: run the numerical verifier on stored drafts (no API call, no cost).

    python scripts/verify_report.py --report RPT-2010-04-24-49334f65 [--version 1]
    python scripts/verify_report.py --draft reports/drafts/x.md --evidence evidence.json
    python scripts/verify_report.py --all            # every stored draft: reports/agents/*, reports/drafts/*.json,
                                                     # reports/failure_cases/**/*.json
    python scripts/verify_report.py --all --show-claims

Writes reports/verification/<run>/summary.json, summary.md and claims.csv.
Exit code 0 if every checked draft has only correct claims, 1 otherwise.
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from loadcast.agents.store import ReportStore  # noqa: E402
from loadcast.copilot import new_run_id  # noqa: E402
from loadcast.verifier import verify  # noqa: E402


def sources(root: Path, store_dir: Path) -> list[dict]:
    out = []
    st = ReportStore(store_dir)
    for rid in st.list():
        meta = st.meta(rid)
        for v in meta["versions"]:
            out.append({"name": f"{rid} v{v['version']} ({v['author']})", "text": st.draft(rid, v["version"]),
                        "evidence": st.evidence(rid), "original": v["version"] == 1})
    for p in sorted((root / "reports").glob("drafts/*.json")) + sorted((root / "reports").glob("failure_cases/**/*.json")):
        try:
            d = json.loads(p.read_text())
        except json.JSONDecodeError:
            continue
        if isinstance(d, dict) and "text" in d and "evidence" in d and d.get("text"):
            out.append({"name": str(p.relative_to(root)), "text": d["text"], "evidence": d["evidence"], "original": True})
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--report")
    ap.add_argument("--version", type=int, default=None)
    ap.add_argument("--draft", type=Path)
    ap.add_argument("--evidence", type=Path)
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--show-claims", action="store_true", help="print every claim that is not correct")
    ap.add_argument("--root", type=Path, default=ROOT)
    ap.add_argument("--store-dir", type=Path, default=None)
    ap.add_argument("--out-dir", type=Path, default=None)
    a = ap.parse_args()
    store_dir = a.store_dir or a.root / "reports" / "agents"
    items = []
    if a.report:
        st = ReportStore(store_dir)
        v = a.version or len(st.meta(a.report)["versions"])
        items.append({"name": f"{a.report} v{v}", "text": st.draft(a.report, v), "evidence": st.evidence(a.report),
                      "original": v == 1})
    if a.draft:
        ev = json.loads(a.evidence.read_text())
        items.append({"name": str(a.draft), "text": a.draft.read_text(), "evidence": ev.get("evidence", ev), "original": True})
    if a.all:
        items += sources(a.root, store_dir)
    if not items:
        ap.error("give --report, --draft/--evidence or --all")
    run = new_run_id()
    out_dir = (a.out_dir or a.root / "reports" / "verification") / run
    out_dir.mkdir(parents=True, exist_ok=True)
    rows, all_claims = [], []
    for it in items:
        r = verify(it["text"], it["evidence"])
        c = r["counts"]
        rows.append({"draft": it["name"], "original": it["original"], **c, "claims": r["claims_counted"],
                     "ignored": r["ignored"], "warnings": r["warnings"], "tag_mismatches": r["tag_mismatches"],
                     "mismatch_rate": r["mismatch_rate"], "ok": r["ok"]})
        for cl in r["claims"]:
            all_claims.append({"draft": it["name"], **{k: cl[k] for k in ("line", "section", "raw", "kind", "unit", "tag",
                                                                          "status", "subtype", "basis", "entry", "field",
                                                                          "field_value", "reason", "context")},
                               "line": cl["line"] + 1, "warnings": "; ".join(cl["warnings"])})
    orig = [r for r in rows if r["original"]]
    tot = {k: sum(r[k] for r in orig) for k in ("correct", "incorrect", "unsupported", "unparseable", "claims",
                                                 "tag_mismatches")}
    summary = {"run": run, "drafts": len(rows), "original_drafts": len(orig), "totals_original": tot,
               "mismatch_rate_original": round((tot["claims"] - tot["correct"]) / tot["claims"], 4) if tot["claims"] else 0.0,
               "rows": rows, "note": "mismatch rate = (incorrect + unsupported + unparseable) / counted claims"}
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=1, ensure_ascii=False))
    with (out_dir / "claims.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(all_claims[0]) if all_claims else ["draft"])
        w.writeheader()
        w.writerows(all_claims)
    md = ["| Draft | Claims | Correct | Incorrect | Unsupported | Unparseable | Mismatch rate | Tag mismatches | Warnings |",
          "|---|---|---|---|---|---|---|---|---|"]
    md += [f"| {r['draft']} | {r['claims']} | {r['correct']} | {r['incorrect']} | {r['unsupported']} | {r['unparseable']} | "
           f"{r['mismatch_rate']:.1%} | {r['tag_mismatches']} | {r['warnings']} |" for r in rows]
    (out_dir / "summary.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))
    print(f"\noriginal drafts: {len(orig)} | claims {tot['claims']} | mismatch rate {summary['mismatch_rate_original']:.1%} | "
          f"tag mismatches {tot['tag_mismatches']} (value correct, tag on another field) | saved {out_dir}")
    if a.show_claims:
        for cl in all_claims:
            if cl["status"] not in ("correct", "ignored"):
                print(f"\n  {cl['draft']} line {cl['line']}: {cl['raw']!r} {cl['status']} ({cl['subtype']}) "
                      f"field {cl['field']} = {cl['field_value']!r}: {cl['reason']}\n    | {cl['context']}")
        from collections import Counter
        wc = Counter(w.split(":")[0].split(",")[0] for cl in all_claims for w in cl["warnings"].split("; ") if w)
        if wc:
            print("\nwarnings by type: " + "; ".join(f"{k} x{v}" for k, v in wc.most_common()))
            for cl in all_claims:
                if cl["warnings"] and "tag names" in cl["warnings"]:
                    print(f"  {cl['draft']} line {cl['line']}: {cl['raw']!r} -> {cl['field']}: {cl['warnings']}")
    return 0 if all(r["ok"] for r in rows) else 1


if __name__ == "__main__":
    sys.exit(main())
