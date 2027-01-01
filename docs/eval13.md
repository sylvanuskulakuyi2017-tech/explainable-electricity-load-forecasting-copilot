# Step 13 — Evaluation on 30 held-out forecast origins (R5)

Protocol: `config/eval13.json` (version 1.0.0, decided 2027-01-01). Code: `src/loadcast/evaluation13.py`,
`scripts/evaluate_agents.py`. Tests: `tests/test_eval13.py`.

## Cases
30 distinct test days, issued at 00:00 (the frozen model and all evidence records are issued at 00:00
only). Pool: the 192 forecast days of the UCI test period minus the 3 days used in development
(2010-04-24, 2010-08-30, 2010-11-25), i.e. 189 days. Case i (i = 0..29) is
`pool[floor(i·(len(pool)−1)/29 + 0.5)]`, spread evenly over the test period. The case list is saved in
`reports/eval13/manifest.json` before any case is run.

## Pre-registration
`reports/eval13/preregistration.json` (+ `.sha256`) records the protocol, the manifest hash, the models and
the SHA-256 of the skill, both prompts, the verifier and its map, the agent, LLM and evaluation configs,
the orchestrator and the evidence manifest. `run` refuses to start if any of them changed. It is written
once and committed before the run; the map and the prompts are not changed after seeing results.

## Run (per case, resumable)
1. Explainer (`claude-haiku-5-5`) writes the original draft v1 (saved before any review).
2. Review by Haiku, then by Sonnet (`claude-sonnet-5-6`, the default); both include the structure check and the verifier.
3. One explainer revision given the Sonnet findings → v2 (no second review).
Cache mode `refresh`: every call is fresh and also saved, so the run can be replayed. Steps are recorded in
`reports/eval13/state.json`; a second `run` continues where it stopped and repeats nothing.

## Metrics
- **Primary — numeric mismatch rate of the originals:** 100 × (incorrect + unsupported + unparseable) ÷ all
  quoted numerical claims of the 30 v1 drafts (Step 12 verifier), pooled, with a 95% percentile bootstrap
  interval over cases (10,000 resamples, seed 13), per-case spread and a breakdown by subtype, kind and
  section. Numerical claims: numbers with units, %, counts, dates and times. Identifiers (forecast ID, file
  path, SHA-256) are reported separately; fixed wording is not a claim.
- **Audit:** every flagged claim goes to `audit_template.csv`; copied to `audit.csv` and labelled
  `explainer_error` or `verifier_gap` by hand, it gives the audited rate and the verifier's precision. The
  automatic rate stays the primary result.
- **Reviewers' non-numeric unsupported claims (separate metric):** reviewer findings in the categories
  `unsupported_causality` or `unsupported_claim` whose quoted text contains no numerical claim; per reviewer:
  total, mean per draft, share of drafts with at least one; also statuses, all categories and cost.
- **Separate result — after review and one revision:** the numeric mismatch rate of the v2 drafts.

## Outputs (`reports/eval13/`)
`manifest.json`, `preregistration.json(.sha256)`, `state.json`, `reports/` (the report store: every draft,
review and trace), `results.json`, `results.md`, `claims_v1.csv`, `audit_template.csv`, `audit.csv`.

## Cost
About US$0.057 per case (explainer US$0.0033, Haiku review US$0.0026, Sonnet review US$0.049, revision
US$0.0025), about US$1.70 for 30 cases.
