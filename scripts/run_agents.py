"""Step 11: run the explainer/reviewer workflow and the controlled reviewer examples.

    python scripts/run_agents.py --days 2010-04-24                    # explainer -> original draft -> reviewer
    python scripts/run_agents.py --days 2010-04-24 2010-11-25 --pick MISSING_FIELD
    python scripts/run_agents.py --review RPT-2010-04-24-xxxxxxxx      # fresh review of the latest version
    python scripts/run_agents.py --revise RPT-2010-04-24-xxxxxxxx      # explainer revision -> new version -> review
    python scripts/run_agents.py --publish RPT-2010-04-24-xxxxxxxx     # shows that publication is refused
    python scripts/run_agents.py --show RPT-2010-04-24-xxxxxxxx        # report JSON (versions, reviews, integrity)
    python scripts/run_agents.py --controlled 2010-04-24               # T01, T04-T11 against the live reviewer
    python scripts/run_agents.py --usage

Every command prints JSON (the same JSON the Step 11B dashboard backend will return).
Reports go to reports/agents/<report_id>/, controlled results to reports/agents/controlled/<run>/.
Exit codes: 0 ok, 1 a controlled case or review outcome differs from the expectation, 2 stopped
(key, budget, config), 3 the API refused or could not be reached (explainer).
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import anthropic

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from loadcast.agents.controlled import controlled_cases  # noqa: E402
from loadcast.agents.orchestrator import Orchestrator, load_agents_config  # noqa: E402
from loadcast.copilot import new_run_id  # noqa: E402
from loadcast.llm import BudgetExceeded, LLMConfigError, load_config  # noqa: E402
from loadcast.serving import EvidenceStore  # noqa: E402
from loadcast.skill import SkillError  # noqa: E402


def pick_days(root: Path, flags: list[str]) -> list[str]:
    rows = list(csv.DictReader((root / "evidence" / "index.csv").open()))
    out = []
    for f in flags:
        hit = next((r["forecast_day"] for r in rows if f in r["flags"].split(";")), None)
        if hit is None:
            raise SystemExit(f"no forecast day has the flag {f}")
        out.append(hit)
    return out


def store_evidence(root: Path, day: str) -> list[dict]:
    """The same evidence the MCP tools return, read from the verified store (for the controlled examples)."""
    st = EvidenceStore(root / "evidence")
    return [{"round": 1, "tool": t, "input": {"forecast_day": day}, "is_error": False, "result": fn(day)}
            for t, fn in (("forecast", st.forecast), ("get_residuals", st.residuals),
                          ("get_feature_summaries", st.feature_summaries))]


def run_controlled(orc: Orchestrator, root: Path, day: str, out_dir: Path) -> dict:
    run = new_run_id()
    d = out_dir / run
    d.mkdir(parents=True)
    rows = []
    for c in controlled_cases(store_evidence(root, day)):
        rec = orc.assess(c["draft"], c["evidence"])
        rec.pop("calls")
        cats = {f["category"] for f in rec["findings"]}
        rcats = {f["category"] for f in rec["findings"] if f["source"] == "reviewer"}
        exp = set(c["expect_categories"])
        allowed = c["expect_status"] if isinstance(c["expect_status"], list) else [c["expect_status"]]
        status_ok = rec["final_status"] in allowed
        caught = (not exp) or bool(cats & exp)
        row = {"id": c["id"], "name": c["name"], "injected": c.get("injected", "none"),
               "expected_status": c["expect_status"], "final_status": rec["final_status"],
               "reviewer_status": rec["reviewer_status"], "expected_categories": sorted(exp),
               "categories_found": sorted(cats), "reviewer_ran": rec["reviewer_status"] is not None,
               "reviewer_caught": rec["reviewer_status"] is not None and ((not exp and not rcats) or bool(rcats & exp)),
               "passed": status_ok and caught, "findings": len(rec["findings"]),
               "reviewer_findings": sum(f["source"] == "reviewer" for f in rec["findings"]),
               "non_findings": len(rec["reviewer_non_findings"]), "checks_passed": len(rec["reviewer_checks_passed"]),
               "claims_not_in_draft": sum(f["claim_found_in_draft"] is False for f in rec["findings"]),
               "cost_usd": rec["cost_usd"],
               "cache_hits": rec["cache_hits"], "reviewer_error": rec["reviewer_error"]}
        rows.append(row)
        (d / f"{c['id']}.md").write_text(c["draft"])
        (d / f"{c['id']}.json").write_text(json.dumps({"case": {k: v for k, v in c.items() if k != "evidence"},
                                                       "review": rec}, indent=1, ensure_ascii=False))
    summary = {"run": run, "day": day, "reviewer_model": orc.agents["roles"]["reviewer"]["model"],
               "reviewer_cost_usd": round(sum(r["cost_usd"] for r in rows), 6),
               "false_findings_on_clean_draft": next((r["reviewer_findings"] for r in rows if r["id"] == "T01"
                                                      and r["reviewer_ran"]), None),
               "cases": len(rows), "passed": sum(r["passed"] for r in rows),
               "reviewer_caught": sum(r["reviewer_caught"] for r in rows),
               "reviewer_errors": sum(not r["reviewer_ran"] for r in rows), "rows": rows,
               "note": "injected errors only (controlled examples); observed explainer failures are measured in Step 13"}
    (d / "results.json").write_text(json.dumps(summary, indent=1, ensure_ascii=False))
    md = ["| ID | Case | Expected | Final | Reviewer | Caught by reviewer | Findings (reviewer) | Non-findings | Passed |",
          "|---|---|---|---|---|---|---|---|---|"]
    md += [f"| {r['id']} | {r['name']} | {'/'.join(r['expected_status']) if isinstance(r['expected_status'], list) else r['expected_status']} | "
           f"{r['final_status']} | {r['reviewer_status']} | {r['reviewer_caught']} | {r['reviewer_findings']} | "
           f"{r['non_findings']} | {r['passed']} |" for r in rows]
    md.insert(0, f"Reviewer model: {summary['reviewer_model']} | run {run} | day {day} | cost US${summary['reviewer_cost_usd']}\n")
    (d / "results.md").write_text("\n".join(md) + "\n")
    summary["dir"] = str(d)
    return summary


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--days", nargs="*", default=[])
    ap.add_argument("--pick", action="append", default=[], metavar="FLAG")
    ap.add_argument("--review", metavar="REPORT_ID")
    ap.add_argument("--revise", metavar="REPORT_ID")
    ap.add_argument("--publish", metavar="REPORT_ID")
    ap.add_argument("--show", metavar="REPORT_ID")
    ap.add_argument("--version", type=int, default=None)
    ap.add_argument("--controlled", metavar="DAY")
    ap.add_argument("--usage", action="store_true")
    ap.add_argument("--cache", choices=["use", "refresh", "off", "replay"], default=None)
    ap.add_argument("--purpose", default="dev:agents")
    ap.add_argument("--llm-config", type=Path, default=None)
    ap.add_argument("--root", type=Path, default=ROOT)
    ap.add_argument("--store-dir", type=Path, default=None)
    ap.add_argument("--reviewer-model", default=None, help="override the reviewer's model from config/agents.json "
                    "(must have a price in config/llm.json), e.g. claude-sonnet-5-6")
    a = ap.parse_args()
    cfg = json.loads(a.llm_config.read_text()) if a.llm_config else load_config(a.root)
    agents = load_agents_config()
    if a.reviewer_model:
        agents["roles"]["reviewer"]["model"] = a.reviewer_model
    orc = Orchestrator(a.root, store_dir=a.store_dir, cache_mode=a.cache, purpose=a.purpose, llm_config=cfg,
                       agents_config=agents)
    out, code = [], 0
    try:
        days = list(dict.fromkeys(a.days + pick_days(a.root, a.pick)))
        for day in days:
            s = orc.create_report(day)
            out.append(s)
        if a.review:
            out.append(orc.review(a.review, a.version))
        if a.revise:
            out.append(orc.revise(a.revise, a.version))
        if a.publish:
            out.append(orc.publish(a.publish, a.version, actor="cli-user"))
        if a.show:
            out.append(orc.report(a.show))
        if a.controlled:
            c = run_controlled(orc, a.root, a.controlled, orc.store.base / "controlled")
            out.append(c)
            code = 0 if c["passed"] == c["cases"] else 1
        if a.usage:
            out.append(orc.usage())
    except (LLMConfigError, BudgetExceeded, SkillError) as e:
        print(f"STOPPED: {e}", file=sys.stderr)
        return 2
    except (anthropic.APIStatusError, anthropic.APIConnectionError) as e:
        print(f"STOPPED: the Claude API refused or could not be reached ({type(e).__name__}). Not billed.", file=sys.stderr)
        return 3
    if not out:
        ap.error("nothing to do: give --days/--pick, --review, --revise, --publish, --show, --controlled or --usage")
    print(json.dumps(out[0] if len(out) == 1 else out, indent=1, ensure_ascii=False))
    return code


if __name__ == "__main__":
    sys.exit(main())
