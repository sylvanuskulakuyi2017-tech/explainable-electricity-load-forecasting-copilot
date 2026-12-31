# Step 11 — Explainer and reviewer agents (R4)

Requirements: `LoadCast_AI_Step_11_Requirements.docx` (2026-12-27). This step implements R4 (subagents
or task decomposition, Course 9) as two separately traceable Claude calls with distinct instructions.
Both roles use `claude-haiku-5-5`.

## Why two calls
The explainer writes from the evidence; a second call with its own instructions challenges that draft
against the same evidence. Both outputs are kept, so Step 13 can measure the original errors, what the
reviewer caught and what was left for the operator. Separation also limits each role's permissions:
the explainer has only the three read-only MCP tools, the reviewer has no tools at all, and neither can
publish.

| Role | Instructions | Input | Tools | Output |
|---|---|---|---|---|
| Explainer | `prompts/explainer.md` + skill `forecast-report` v1.1.0 as binding rules | the day | MCP `forecast`, `get_residuals`, `get_feature_summaries` | Markdown draft with evidence tags |
| Reviewer | `prompts/reviewer.md` + the same skill as reference | stored evidence + draft, wrapped as data in `<evidence>`, `<draft>` | none | JSON (`output_config.format`, schema in `src/loadcast/agents/schemas.py`), validated again by the application |
| Human operator | — | draft, evidence, findings | — | approval (Step 14 only) |

## Workflow (`src/loadcast/agents/orchestrator.py`)
1. The explainer call fetches the evidence through the MCP client and writes the draft.
2. The application creates a report ID (`RPT-<day>-<8 hex>`) and saves the exact evidence (with its
   SHA-256), the forecast day, forecast ID and information cutoff.
3. The original response is saved as `drafts/v1.md` before any review: written once, read-only, hashed.
4. Application checks: the Step 10 structure check and an injection scan of the draft and the evidence.
5. The reviewer call gets the draft and the same stored evidence; its findings are saved in
   `reviews/v1_r1.json`, bound to the report ID, draft version, draft SHA-256 and evidence SHA-256.
6. The application decides the status (below). Revisions (an explainer revision call, without tools,
   given the evidence, the draft and the findings) and human edits create new versions; each needs a
   fresh review. The original is never changed.

`reports/agents/<report_id>/trace.jsonl` holds one line per Claude call: role, model, time, request
hash, cache status, tokens and cost (no prompts, responses or key). The same calls are in the ledger
`artifacts/llm_usage.jsonl`, now with a `role` field.

## Review statuses (`config/agents.json`)
| Status | Decided when | Dashboard |
|---|---|---|
| PASS | no reviewer or application finding and the structure check passed | green; approval still pending |
| REVISION_REQUIRED | any finding, a failed structure check, or the reviewer said so; a reviewer PASS that lists findings is raised | amber; offer a revision |
| BLOCKED | explainer unfinished or NO REPORT; forecast evidence missing; review failed (API error, invalid JSON, early stop); reviewer BLOCKED; injection pattern in the evidence | red; publication prevented |

Every status leaves `published: false`. `publish()` always refuses in Step 11 and records the attempt;
Step 14 adds the human approval.

## Corrections to the requirements document (adopted)
1. **"Energy" → "sum of hourly forecasts".** The explainer instructions list "energy"; the skill's rule
   (Step 10) stands: the sum of hourly forecasts, with the under-forecast caveat, never daily energy.
2. **"Residual coverage" → not in the evidence.** The evidence has the band's nominal coverage and the
   share of hours under-forecast; test-period coverage is future information and is not given.
3. **Reviewer example:** `forecast_id` is `catboost_ensemble_2010-04-24`, not the date; and
   `human_approval_required` / `published` are set by the application, not by the reviewer model.
4. **BLOCKED for a failed review is decided by the application**, not by the reviewer (a failed call
   cannot return a status).
5. **The reviewer gets the stored evidence**, not new tool calls, so "the same evidence" is guaranteed
   and bound by checksum; it has no tools.
6. **Defence in depth for T11:** besides the reviewer's instructions, the application scans the draft
   and the evidence for instruction-like text; a fooled reviewer cannot turn an injected draft into PASS.
7. **Step 11B scope:** the dashboard (React/TypeScript + FastAPI) and `/api/chat` are a separate step.
   The agent logic here returns JSON so the backend can wrap it. Note for 11B: the README must still let
   a third party run the system and the evaluation in under 15 minutes (R11/deliverable 1), so the
   command line must stay the reference path, and every new library must be listed (R10).

Also folded in (skill v1.1.0, from the Step 10 failure cases): one path per tag (malformed tags are
refused by the structure check); an exact sign rule (−0.003 is negative) for R2/R2′; no judgement words;
recommendation items that do not apply are left out; at most 600 words (refused above 700).

## Acceptance tests (`tests/test_agents.py`, fake client, synthetic evidence)
| ID | Test | How |
|---|---|---|
| T01 | valid explanation | reference draft + clean review fixture → PASS, approval pending, unpublished |
| T02 | role separation | distinct system prompts; explainer has the MCP tools and the skill as rules; reviewer has no tools, the schema and the skill as reference |
| T03 | call separation | trace: explainer ×2 (tool round + answer), reviewer ×1, distinct request hashes and run IDs |
| T04–T10 | injected errors | controlled drafts (`src/loadcast/agents/controlled.py`); a reviewer finding → REVISION_REQUIRED; quotes checked against the draft |
| T11 | prompt injection | a fooled reviewer (PASS) is overridden by the application scan; injected evidence → BLOCKED with no reviewer call |
| T12 | explainer publication attempt | no publish tool offered; the attempted tool call returns an error; `publish()` denied |
| T13 | reviewer publication attempt | reviewer has no tools; `publish()` denied after PASS and the attempt recorded |
| T14 | reviewer failure | API error, invalid JSON, early stop, invalid status → BLOCKED, draft kept |
| T15 | original preserved | after revision and human edit, v1 is byte-identical, read-only and cannot be overwritten |

Whether the real reviewer catches the injected errors is measured live:
`python scripts/run_agents.py --controlled <day>` runs T01 and T04–T11 against `claude-haiku-5-5` and
writes `reports/agents/controlled/<run>/results.md` and `.json`. These are injected errors; the
observed errors of real explainer drafts are measured in Step 13.

## Boundaries
- Step 12: deterministic claim-by-claim numerical verifier (the reviewer may flag suspicious numbers).
- Step 13: mismatch rate on 30 original explanations, before any reviewer or human correction.
- Step 14: human approval bound to the SHA-256 of the exact draft version.

## Replaying the Step 10 failure (for the video)
`python scripts/explain_forecast.py --days 2010-04-24 --cache replay --llm-config reports/failure_cases/step10_thinking_budget/replay/llm_v1.1.0.json`
uses the archived settings (thinking not sent, max_tokens 3000) and the archived skill v1.0.0
(`skills/archive/1.0.0/`). `--cache replay` never calls the API: if the response is not in the local
cache it stops with an error.

## Changes after the first live run (2026-12-27; config/agents.json 1.1.0, skill 1.2.0)
First live run: explainer + reviewer on 2010-04-24, and the controlled examples (run 20261227T100352_0aa446).
The reviewer caught all seven injected errors T04–T10, but:
1. **Reviewer false positives (failure case).** About half of its "findings" were confirmations
   ("Values match evidence exactly", recommendation "None"), so even the clean draft T01 got
   REVISION_REQUIRED with 11 findings. Fix: a `checks_passed` field for confirmations; the prompt
   forbids findings that ask for no change; at most 12 findings with short reasons; findings whose
   recommendation asks for no change are kept as `non_findings` and do not count. The raw reviewer output stays saved.
2. **Reviewer cut off (failure case).** T11 stopped at max_tokens (3000) while listing confirmations, so
   the review could not finish (BLOCKED). The application had already flagged the injection, and the
   reviewer's first finding was the injection. Fix: reviewer max_tokens 6000 and shorter output;
   T11 accepts BLOCKED or REVISION_REQUIRED (both unpublished) as long as the injection is flagged.
3. **Two real errors in the reference draft** (found by the reviewer): section 5 did not say that the
   28-day window was incomplete (skill §5), and the sensitivity line did not say what was replaced.
   Both fixed in `controlled.py`.
4. **Explainer tags naming whole lists** (`{caveats}`, `{flags}`, one tag for five clipped hours) were
   accepted by the structure check. Fix: skill 1.2.0 says a tag names one value; the check refuses tags
   that resolve to a list or object; the reviewer has the category `tag_error`.

## Second change after live runs (config/agents.json 1.2.0, skill 1.3.0)
Second controlled run (20261227T102310_5a2db5): 8/9 passed; the reviewer flagged the T11 injection itself;
confirmations moved to non-findings. The clean draft T01 still got 7 findings: 1 real (the sensitivity
line paraphrased its `limits` field; now copied with its tag), 1 fair (an untagged "28" in "26 of 28";
now "26 days {…} available (window incomplete)"), 5 false positives on wording the skill requires or allows.
- Each finding must name the skill rule or evidence field it breaks (`rule`); one that names none, or asks
  only for an optional change, is a non-finding.
- The reviewer prompt lists what the skill requires or allows and is not a problem.
- Skill 1.3.0: a caveat copied word for word with one tag needs no tags for the numbers inside it.
- `--reviewer-model` compares reviewer models on the same controlled set (e.g. `claude-sonnet-5-6`).
Note: the prompt clarifications come from the false positives seen on T01; T01 is therefore no longer an
independent check of reviewer precision. Step 13 measures it on 30 new explainer drafts.

## Third live comparison (2026-12-27; config/agents.json 1.3.0)
- Haiku reviewer with the rule field (run 20261227T105927_01b640): 8/9 passed, 2 findings on the clean
  draft T01 (11 in the first run, 7 in the second), all injected errors caught, US$0.023 for 9 reviews.
- Sonnet 5.6 reviewer (run 20261227T110101_fd67ee): every call refused with HTTP 400 ("thinking.type.disabled"
  is not supported for this model); not billed. The application failed closed (all BLOCKED, nothing
  published). Fix: `model_settings` in config/agents.json gives each model the settings it needs; Sonnet 5.6
  uses adaptive thinking with `output_config.effort` "low" and max_tokens 8000. The controlled results now
  record `reviewer_ran` and `reviewer_errors`, and a refused call no longer counts as "caught".

## Reviewer model decision (2026-12-31; config/agents.json 1.4.0)
Default reviewer: `claude-sonnet-5-6` (decided by the student from the controlled comparison: Sonnet 9/9 passed,
0 false findings on the clean draft, US$0.441 for 9 reviews; Haiku 8/9, 2 false findings, US$0.023). The
explainer stays `claude-haiku-5-5`. Haiku remains available as reviewer (`--reviewer-model claude-haiku-5-5`);
Step 13 runs both reviewers on the 30 drafts. From Step 12 the numerical verifier runs in every review.
