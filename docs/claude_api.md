# Step 9 — Claude API connection

`src/loadcast/copilot.py` calls Claude from Python. Claude's tool requests are routed through the
project's MCP server (Step 8) by an MCP client, and the structured evidence is returned with the text.

## Flow
1. Start `mcp_server/server.py` over stdio and connect an MCP `ClientSession`.
2. List the server's tools (`forecast`, `get_residuals`, `get_feature_summaries`) and pass them to Claude.
3. Call Claude. For every `tool_use` block, call that tool through the MCP client; send the JSON
   result back as a `tool_result` (`is_error: true` for a tool error).
4. Repeat until Claude ends its turn, at most `max_tool_rounds` (6) rounds of tool calls.
5. Return `text`, `stop_reason`, `complete`, `tool_calls`, `evidence` (each MCP result exactly as served),
   `sources` (evidence file and SHA-256), `api_calls`, `cache_hits`, `cost_usd`, `cumulative_usd`.

## Settings (`config/llm.json`, decided 2026-12-26)
| Setting | Value |
|---|---|
| Model | `claude-haiku-5-5` (smallest current model) |
| Prices | from https://platform.claude.com/docs/en/about-claude/pricing, checked 2026-12-26: US$0.10 input / US$0.50 output per million tokens for prompts up to 100k tokens; long-prompt prices above |
| Budget | warning at US$5; no API call once US$8 is reached; instructor contacted before US$10 |
| Response cache | `.cache/llm/` (git-ignored); mode `use` during development, `off` for the final Step 13 run |
| Anthropic prompt caching | off |
| Usage ledger | `artifacts/llm_usage.jsonl` (committed; token counts and costs only, no prompts, responses or key) |
| temperature | not sent (model default) |

The cache key is the SHA-256 of the full request (model, system prompt, messages, tools, settings) and
the evidence manifest SHA-256, so a changed prompt or changed evidence always makes a new API call.
A run whose requests are all cached needs no API key and costs nothing.

## Commands
```bash
python scripts/ask_claude.py --day 2010-04-24          # one forecast summary; saves reports/llm/<run_id>.json
python scripts/ask_claude.py --day 2010-04-24 --cache refresh
python scripts/llm_usage.py                            # cumulative tokens and cost
```
Exit codes of `ask_claude.py`: 0 complete, 1 incomplete (e.g. tool-round limit), 2 stopped (missing key or budget), 3 API refused or unreachable (not billed, not in the ledger).

## Tests
`tests/test_copilot.py` (14 tests) uses a scripted fake Claude client (no key, no cost) with the real MCP
server on synthetic evidence: cost arithmetic and the long-prompt tier; tool routing and evidence
equal to the MCP results; tool errors sent back as errors; the tool-round limit; cache use, refresh
and off; cache key changes with the prompt and question; ledger contents; budget warning and stop;
missing key (and a key in .env used when the shell variable is empty); the usage script; keyless replay of a cached run through `ask_claude.py`.
