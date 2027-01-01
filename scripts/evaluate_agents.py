"""Step 13: evaluation on 30 held-out forecast origins (config/eval13.json).

    python scripts/evaluate_agents.py manifest      # 1. case list + pre-registration (commit it before step 2)
    python scripts/evaluate_agents.py run           # 2. explainer originals, both reviews, one revision (resumable)
    python scripts/evaluate_agents.py report        # 3. metrics, results.md, audit_template.csv (no API call)
    python scripts/evaluate_agents.py report --audit reports/eval13/audit.csv    # 4. after the manual audit
    python scripts/evaluate_agents.py status        # progress and spending

Exit codes: 0 ok, 2 stopped (protocol, key, budget), 3 API refused or unreachable.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import anthropic

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from loadcast import evaluation13 as ev  # noqa: E402
from loadcast.llm import BudgetExceeded, LLMConfigError, UsageLedger, load_config  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("command", choices=["manifest", "run", "report", "status"])
    ap.add_argument("--root", type=Path, default=ROOT)
    ap.add_argument("--protocol", type=Path, default=None)
    ap.add_argument("--no-revise", action="store_true", help="skip the optional revision")
    ap.add_argument("--limit", type=int, default=None, help="run only the first N cases (e.g. a pilot of 1)")
    ap.add_argument("--audit", type=Path, default=None)
    a = ap.parse_args()
    protocol = ev.load_protocol(a.protocol)
    out = a.root / protocol["output_dir"]
    try:
        if a.command == "manifest":
            r = ev.write_manifest(a.root, protocol)
            for c in r["manifest"]["cases"]:
                print(f"{c['case']}  {c['forecast_day']} {c['issue_time']}  (pool index {c['pool_index']})")
            print(f"\n{len(r['manifest']['cases'])} cases from a pool of {r['manifest']['pool_size']} days; "
                  f"saved {out / 'manifest.json'} and preregistration.json. Commit both before 'run'.")
        elif a.command == "run":
            st = ev.run(a.root, protocol, revise=not a.no_revise, limit=a.limit)
            done = sum(1 for c in st["cases"].values() if "explain" in c["steps"])
            errs = [k for k, c in st["cases"].items() if c.get("error")]
            print(f"\ncases with an original draft: {done}; cases with an error: {errs or 'none'}")
        elif a.command == "report":
            r = ev.report(a.root, protocol, a.audit)
            print((out / "results.md").read_text())
        else:
            st = json.loads((out / "state.json").read_text()) if (out / "state.json").exists() else {"cases": {}}
            led = UsageLedger(a.root / load_config(a.root)["ledger"])
            e13 = [x for x in led.entries() if x["purpose"] == "eval13" and x["cache"] != "hit"]
            print(f"cases started {len(st['cases'])}; steps done "
                  f"{sum(len(c['steps']) for c in st['cases'].values())}; eval13 API calls {len(e13)}, "
                  f"US${sum(x['cost_usd'] for x in e13):.4f}; cumulative US${led.cumulative_usd():.4f}")
    except (ev.ProtocolError, LLMConfigError, BudgetExceeded) as e:
        print(f"STOPPED: {e}", file=sys.stderr)
        return 2
    except (anthropic.APIStatusError, anthropic.APIConnectionError) as e:
        print(f"STOPPED: Claude API refused or unreachable ({type(e).__name__}); not billed", file=sys.stderr)
        return 3
    return 0


if __name__ == "__main__":
    sys.exit(main())
