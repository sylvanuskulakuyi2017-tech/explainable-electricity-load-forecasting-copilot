# Step 10 — Agent Skill `forecast-report`

`skills/forecast-report/SKILL.md` (standard Agent Skill format: YAML frontmatter with `name`,
`description`, `metadata.version`, then Markdown instructions) defines how Claude writes every
forecast explanation. Version 1.0.0, decided 2026-12-26.

## Requirements
| ID | Requirement | Where it is met |
|---|---|---|
| S1 | Agent Skill | `skills/forecast-report/SKILL.md` |
| S2 | Report format | Skill §4: fixed title and nine headings, in order, about 500 words |
| S3 | Required evidence | Skill §4: each section names the MCP tool and fields it uses; every number carries an evidence tag such as `{forecast.peak_kw}` |
| S4 | Units | Skill §3: kW (hourly mean), kWh only for the sum of hourly forecasts, %, `YYYY-MM-DD HH:MM` naive local clock, start-of-hour labels; one residual sign convention (actual − forecast) |
| S5 | Rounding | Skill §3: kW/kWh 3 decimals (pad, never re-round), % 1 decimal, whole counts, explicit signs |
| S6 | Limitations | Skill §4 sections 3, 4, 5 and 8: median/under-forecast caveat next to the sum, band = empirical 10–90% validation band (nominal 80%), clipped at 0, not a guarantee; information cutoff; historical simulation |
| S7 | Missing inputs | Skill §1–2: forecast tool error → `NO REPORT: <error>`; other tool error, null field, incomplete window or unavailable test → `Not available` with the reason or the count |
| S8 | Unsupported claims | Skill §2: copy only, no arithmetic, a tag after every value, no causes outside the evidence, SHAP = model sensitivity, no test-period results; §4.7 closed list R1–R4 of recommendations |
| S9 | Human oversight | Skill §4.9: exact DRAFT status line; the application adds a provenance block with "Approval: pending (Step 14)" |
| S10 | Integration | `src/loadcast/skill.py` loads and validates the skill; `copilot.py` puts it into Claude's system prompt and records its name, version and SHA-256 in every result; the cache key changes when the skill changes |

## Report sections
1 Forecast identification · 2 Executive summary · 3 Forecast statistics · 4 Forecast uncertainty ·
5 Recent model performance · 6 Forecast drivers · 7 Operational recommendations ·
8 Data quality and limitations · 9 Approval status (+ provenance block added by the application)

Corrections adopted from the review of the first live draft (Step 9): the sum of hourly forecasts is
never called daily energy (the structure check rejects "daily energy", "expected energy", "total
consumption"); residuals use only actual − forecast, and the validation bias is copied in words with no sign.

## Structure check (`check_report`)
Title with "(DRAFT)"; exactly the nine headings in order; one status line, the exact DRAFT line, in
section 9 with `{forecast_id}` and `{source.sha256}`; at least one evidence tag; every tag names an
existing field of the tool results; forbidden wording; word count (warning above 550). A `NO REPORT`
reply is valid only when the forecast tool failed. Matching each tagged value against its field is Step 12.

## Running
```bash
python scripts/explain_forecast.py --days 2010-04-24 2010-11-25 --pick MISSING_FIELD   # 3 drafts
python scripts/explain_forecast.py --days 2010-04-24 --show                            # print without tags
```
Output: `reports/drafts/<day>__<run_id>.md` (draft + provenance) and `.json` (text, check, evidence,
skill hash, usage, cost). The MCP prompt `forecast_report` now points to the same skill.

## Tests
`tests/test_skill.py` (27 tests): skill validity and hash; the glossary covers every flag the evidence
builder can raise; every tag named in the skill exists in the tool results; invalid skills refused;
the check accepts a compliant report and finds ten kinds of structural error; NO REPORT rules; the
skill reaches Claude's system prompt and is recorded in the result; a changed skill changes the cache
key; `explain_forecast.py` end to end from the cache without a key; picking days by flag.

## Correction after the first live check (2026-12-26, config/llm.json 1.2.0)
All three live drafts stopped at `max_tokens` (3000) with little text. Haiku 5.5 thinks adaptively
when the `thinking` field is omitted, its thinking is not displayed, and thinking tokens count toward
`max_tokens`. Thinking is now turned off (`{"type": "disabled"}`), `max_tokens` is 4000, and thinking
tokens are recorded in the ledger. Also fixed: `flags` and `caveats` tags now resolve against the
forecast tool's full lists (the other tools return subsets), which caused the `caveats[2]` error.

## Version 1.1.0 (2026-12-27, from the Step 10 failure cases)
- A tag holds exactly one field path; the structure check refuses malformed tags such as
  `{forecast_kw, peak_time}` or `{forecast_day: 2010-11-25}` and unmatched braces.
- Sign rule: positive > 0.000, negative < 0.000 (−0.003 is negative); R2/R2′ follow it.
- No judgement words ("wide", "large", "close to actual", …); the check warns on them.
- Recommendation items that do not apply are left out, without explanation.
- Exact band wording "nominal coverage 80% {error_band.nominal_coverage_pct}".
- At most 600 words (warning above 600, refused above 700); a skill-compliant reference draft needs ~560.
- v1.0.0 is kept in `skills/archive/1.0.0/forecast-report/SKILL.md` to replay the Step 10 failure.
