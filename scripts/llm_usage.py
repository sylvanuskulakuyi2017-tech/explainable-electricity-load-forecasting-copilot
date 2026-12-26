"""Step 9: print cumulative Claude API usage and cost from artifacts/llm_usage.jsonl.

    python scripts/llm_usage.py            # summary
    python scripts/llm_usage.py --json     # machine-readable
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from loadcast.llm import UsageLedger, load_config  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, default=ROOT)
    ap.add_argument("--json", action="store_true")
    a = ap.parse_args()
    cfg = load_config(a.root)
    s = UsageLedger(a.root / cfg["ledger"]).summary()
    b = cfg["budget"]
    s["budget"] = {**b, "remaining_to_stop_usd": round(b["stop_usd"] - s["cost_usd"], 8)}
    if a.json:
        print(json.dumps(s, indent=1))
        return 0
    t = s["tokens"]
    print(f"requests {s['requests']} | API calls {s['api_calls']} | cache hits {s['cache_hits']}")
    print(f"tokens: input {t['input_tokens']:,} | output {t['output_tokens']:,} (of which thinking "
          f"{t['thinking_tokens']:,}) | cache write {t['cache_creation_input_tokens']:,} | cache read {t['cache_read_input_tokens']:,}")
    print(f"cumulative cost US${s['cost_usd']:.6f} | warn at US${b['warn_usd']:.2f} | stop at US${b['stop_usd']:.2f} | "
          f"instructor contact before US${b['instructor_contact_usd']:.2f}")
    for k in ("by_model", "by_purpose"):
        for name, v in s[k].items():
            print(f"  {k[3:]:<8} {name:<28} API calls {v['api_calls']:>5}  US${v['cost_usd']:.6f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
