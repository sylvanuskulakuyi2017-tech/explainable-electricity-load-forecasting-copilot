"""Step 10: write draft explanation reports with the forecast-report Agent Skill.

    python scripts/explain_forecast.py --days 2010-04-24
    python scripts/explain_forecast.py --days 2010-04-24 2010-11-25 --pick MISSING_FIELD   # live check, 3 days
    python scripts/explain_forecast.py --days 2010-04-24 --show                            # also print without tags
    python scripts/explain_forecast.py --days 2010-04-24 --cache replay \
        --llm-config reports/failure_cases/step10_thinking_budget/replay/llm_v1.1.0.json     # replay a failure, US$0

For each day it writes reports/drafts/<day>__<run_id>.md (the draft + the provenance block) and a .json
next to it (text, structure check, structured evidence, skill hash, usage and cost). Every report is a
DRAFT; approval is Step 14.
Exit codes: 0 all structure checks passed, 1 at least one failed, 2 stopped (key, budget, skill), 3 API refused.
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

from loadcast.copilot import REPO, run_copilot  # noqa: E402
from loadcast.llm import BudgetExceeded, LLMConfigError, load_config  # noqa: E402
from loadcast.skill import SkillError, check_report, load_skill, provenance_block, strip_tags  # noqa: E402

QUESTION = ("Write the forecast explanation report for the forecast issued at 00:00 on {day}, "
            "following the forecast-report skill.")


def pick_days(root: Path, flags: list[str]) -> list[str]:
    rows = list(csv.DictReader((root / "evidence" / "index.csv").open()))
    out = []
    for f in flags:
        hit = next((r["forecast_day"] for r in rows if f in r["flags"].split(";")), None)
        if hit is None:
            raise SystemExit(f"no forecast day has the flag {f}")
        out.append(hit)
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--days", nargs="*", default=[])
    ap.add_argument("--pick", action="append", default=[], metavar="FLAG",
                    help="add the first forecast day that has this flag (repeatable)")
    ap.add_argument("--cache", choices=["use", "refresh", "off", "replay"], default=None,
                    help="replay: use saved responses only, never call the API")
    ap.add_argument("--llm-config", type=Path, default=None,
                    help="settings file instead of config/llm.json (e.g. the archived settings of a failure case)")
    ap.add_argument("--purpose", default="dev:report")
    ap.add_argument("--root", type=Path, default=ROOT)
    ap.add_argument("--out-dir", type=Path, default=None, help="default <root>/reports/drafts")
    ap.add_argument("--show", action="store_true", help="print each report without evidence tags")
    a = ap.parse_args()
    days = list(dict.fromkeys(a.days + pick_days(a.root, a.pick)))
    if not days:
        ap.error("give --days and/or --pick")
    cfg = json.loads(a.llm_config.read_text()) if a.llm_config else load_config(a.root)
    try:
        skill = load_skill(REPO / cfg["skill"])
    except SkillError as e:
        print(f"STOPPED: {e}", file=sys.stderr)
        return 2
    out_dir = a.out_dir or a.root / "reports" / "drafts"
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"skill {skill.name} v{skill.version} sha256 {skill.sha256[:12]} | model {cfg['model']} | days {', '.join(days)}")
    all_ok, total = True, 0.0
    for day in days:
        try:
            res = run_copilot(QUESTION.format(day=day), a.root, purpose=a.purpose, cache_mode=a.cache, skill=skill,
                              config=cfg)
        except (LLMConfigError, BudgetExceeded) as e:
            print(f"STOPPED: {e}", file=sys.stderr)
            return 2
        except anthropic.APIStatusError as e:
            print(f"STOPPED: Claude API refused the request (HTTP {e.status_code}). Not billed.", file=sys.stderr)
            return 3
        except anthropic.APIConnectionError as e:
            print(f"STOPPED: could not reach the Claude API ({e}). Not billed.", file=sys.stderr)
            return 3
        chk = check_report(res["text"], res["evidence"])
        if not res["complete"]:
            chk["ok"] = False
            chk["errors"].append(f"Claude did not finish (stop reason {res['stop_reason']})")
        all_ok &= chk["ok"]
        total += res["cost_usd"]
        stem = f"{day}__{res['run_id']}"
        (out_dir / f"{stem}.md").write_text(res["text"].rstrip() + "\n" + provenance_block(res, skill, chk))
        (out_dir / f"{stem}.json").write_text(json.dumps({**res, "check": chk}, indent=1, ensure_ascii=False))
        print(f"\n{day}: structure {'PASSED' if chk['ok'] else 'FAILED'} | {chk['kind']} | words {chk['words']} | "
              f"tags {chk['tags']} | tools {[t['tool'] for t in res['tool_calls']]} | API calls {res['api_calls']} | "
              f"cache hits {res['cache_hits']} | output tokens {res['usage'].get('output_tokens', 0)} "
              f"(thinking {res['usage'].get('thinking_tokens', 0)}) | US${res['cost_usd']:.6f}")
        for e in chk["errors"]:
            print(f"  ERROR   {e}")
        for w in chk["warnings"]:
            print(f"  warning {w}")
        print(f"  saved {out_dir / stem}.md")
        if a.show:
            print("-" * 70 + "\n" + strip_tags(res["text"]) + "\n" + "-" * 70)
    print(f"\nall structure checks passed: {all_ok} | this run US${total:.6f} | "
          f"cumulative US${res['cumulative_usd']:.6f} (stop at US${cfg['budget']['stop_usd']:.2f})")
    return 0 if all_ok else 1


if __name__ == "__main__":
    sys.exit(main())
