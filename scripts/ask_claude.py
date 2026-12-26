"""Step 9: ask Claude about one forecast; tool requests go through the project's MCP server.

    python scripts/ask_claude.py --day 2010-04-24                 # smoke test (about US$0.003)
    python scripts/ask_claude.py --day 2010-04-24 --cache refresh
    python scripts/ask_claude.py --question "..." --purpose dev:prompt-check

Writes reports/llm/<run_id>.json (text, tool calls, structured evidence, usage, cost) and appends
each request to artifacts/llm_usage.jsonl. Needs ANTHROPIC_API_KEY in .env unless every request
is already in the local cache.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import anthropic

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from loadcast.copilot import run_copilot  # noqa: E402
from loadcast.llm import BudgetExceeded, LLMConfigError, load_config  # noqa: E402

DEFAULT_Q = ("Summarise the forecast issued at 00:00 on {day}: the mean load, the peak and its time, the error band, "
             "the recent residuals and any flags. Use the tools.")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--day", default="2010-04-24")
    ap.add_argument("--question", default=None)
    ap.add_argument("--cache", choices=["use", "refresh", "off"], default=None, help="default from config/llm.json")
    ap.add_argument("--purpose", default="dev:smoke")
    ap.add_argument("--root", type=Path, default=ROOT)
    ap.add_argument("--out-dir", type=Path, default=None, help="default <root>/reports/llm")
    a = ap.parse_args()
    q = a.question or DEFAULT_Q.format(day=a.day)
    try:
        res = run_copilot(q, a.root, purpose=a.purpose, cache_mode=a.cache)
    except (LLMConfigError, BudgetExceeded) as e:
        print(f"STOPPED: {e}", file=sys.stderr)
        return 2
    except anthropic.APIStatusError as e:
        msg = (e.body or {}).get("error", {}).get("message") if isinstance(e.body, dict) else None
        print(f"STOPPED: Claude API refused the request (HTTP {e.status_code}): {msg or e}. "
              f"Refused requests are not billed and are not in the ledger.", file=sys.stderr)
        return 3
    except anthropic.APIConnectionError as e:
        print(f"STOPPED: could not reach the Claude API ({e}). Nothing was billed.", file=sys.stderr)
        return 3
    out_dir = a.out_dir or a.root / "reports" / "llm"
    out_dir.mkdir(parents=True, exist_ok=True)
    p = out_dir / f"{res['run_id']}.json"
    p.write_text(json.dumps(res, indent=1, ensure_ascii=False))
    b = load_config(a.root)["budget"]
    print("=" * 70)
    print(res["text"] or "(no text)")
    print("=" * 70)
    print(f"model {res['model']} | stop {res['stop_reason']} | complete {res['complete']} | tool rounds {res['rounds']}")
    for t in res["tool_calls"]:
        print(f"  round {t['round']}: {t['tool']}({json.dumps(t['input'])}){'  ERROR' if t['is_error'] else ''}")
    for s in res["sources"]:
        print(f"  evidence: {s['file']}  sha256 {s['sha256'][:12]}")
    print(f"API calls {res['api_calls']} | cache hits {res['cache_hits']} | this run US${res['cost_usd']:.6f} | "
          f"cumulative US${res['cumulative_usd']:.6f} (warn {b['warn_usd']}, stop {b['stop_usd']})")
    print(f"saved {p.relative_to(a.root) if p.is_relative_to(a.root) else p}")
    return 0 if res["complete"] else 1


if __name__ == "__main__":
    sys.exit(main())
