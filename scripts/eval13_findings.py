"""Step 13 follow-up: list the reviewers' findings on the original drafts (v1) for a manual check.
Read-only: no API call, no change to the stored reports or to any pre-registered file.

    python scripts/eval13_findings.py                      # Haiku's non-numeric unsupported findings
    python scripts/eval13_findings.py --reviewer sonnet    # the same for Sonnet
    python scripts/eval13_findings.py --all                # every finding of that reviewer

Writes reports/eval13/findings_<reviewer>[_nnu].csv with empty check_label / check_note columns
(check_label: valid = the claim really is unsupported by the evidence; false_positive = it is supported
or is not a claim). The selection is the same as in the Step 13 metric: categories unsupported_causality
and unsupported_claim whose claim text holds no numerical claim.
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from loadcast import evaluation13 as ev  # noqa: E402
from loadcast.verifier import Verifier  # noqa: E402

NNU_CATEGORIES = {"unsupported_causality", "unsupported_claim"}
COLUMNS = ["case", "forecast_day", "report_id", "reviewer", "category", "severity", "rule", "claim", "evidence",
           "reason", "recommendation", "in_draft", "check_label", "check_note"]


def reviewer_findings(root: Path, protocol: dict, reviewer: str, only_nnu: bool = True) -> list[dict]:
    out = Path(root) / protocol["output_dir"]
    manifest = json.loads((out / "manifest.json").read_text())
    state = json.loads((out / "state.json").read_text())
    models = {r["label"]: r["model"] for r in protocol["reviewers"]}
    if reviewer not in models:
        raise SystemExit(f"unknown reviewer {reviewer!r}; choose from {sorted(models)}")
    orc = ev._orcs(root, protocol)[reviewer]
    vf = Verifier()
    rows = []
    for c in manifest["cases"]:
        st = state["cases"].get(c["case"])
        if not st or "explain" not in st["steps"]:
            continue
        rid = st["report_id"]
        meta = orc.store.meta(rid)
        draft = orc.store.draft(rid, 1)
        for rv in meta["reviews"]:
            if rv["version"] != 1:
                continue
            rec = orc.store.review_file(rid, rv["file"].split("/")[-1])
            if rec.get("reviewer_model") != models[reviewer]:
                continue
            for f in rec["findings"]:
                if f["source"] != "reviewer":
                    continue
                if only_nnu and not (f["category"] in NNU_CATEGORIES and not ev._has_number(f["claim"], vf)):
                    continue
                rows.append({"case": c["case"], "forecast_day": c["forecast_day"], "report_id": rid,
                             "reviewer": reviewer, **{k: f.get(k, "") for k in
                             ("category", "severity", "rule", "claim", "evidence", "reason", "recommendation")},
                             "in_draft": "yes" if f["claim"].strip() and f["claim"].strip() in draft else "no",
                             "check_label": "", "check_note": ""})
    return rows


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--reviewer", default="haiku")
    ap.add_argument("--all", action="store_true", help="every finding, not only the non-numeric unsupported ones")
    ap.add_argument("--root", type=Path, default=ROOT)
    a = ap.parse_args()
    protocol = ev.load_protocol()
    rows = reviewer_findings(a.root, protocol, a.reviewer, only_nnu=not a.all)
    path = a.root / protocol["output_dir"] / f"findings_{a.reviewer}{'' if a.all else '_nnu'}.csv"
    with path.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=COLUMNS)
        w.writeheader()
        w.writerows(rows)
    for r in rows:
        print(f"{r['case']} {r['forecast_day']} [{r['category']}] in_draft={r['in_draft']}\n"
              f"  claim:  {r['claim']}\n  reason: {r['reason']}\n")
    print(f"{len(rows)} findings -> {path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
