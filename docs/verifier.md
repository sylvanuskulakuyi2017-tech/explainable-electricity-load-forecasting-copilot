# Step 12 — Numerical verifier

`src/loadcast/verifier.py` checks every numerical claim of a draft against the evidence, with no model
call. The keyword-to-field map is `config/verifier.json` (version 1.0.0, decided 2026-12-31).

## Claims
Every number with its unit (kW, kWh, W, %, hours/h, days), plain numbers, times `HH:MM`, datetimes
`YYYY-MM-DD HH:MM`, dates, and IDs (forecast ID, evidence file path, SHA-256). In "A to B kW" the unit of
B also applies to A. Not counted (listed as *ignored*): section numbers and references ("section 8"),
R1–R4 labels, and the skill's fixed wording (`fixed_wording` in the map: "10–90%", "last 7 days",
"of 28", "fewer than 28", "clipped at 0 kW", the hour-label explanation, "24 input hours", "three members").

## Which field a claim is about (decision 1: keyword map first, tag as cross-check)
1. Line context: section, window (last 7 / last 28 days, from the line) and line modes
   (sensitivity, recent load, peak hour, clipped / outside-band / negative / filled hours).
2. The nearest map phrase before the number (first between the previous number and this one, then in
   the whole clause), else after it; ties go to the longer phrase, then to mode/window entries. On a
   clipped / outside-band / negative / filled line every time belongs to that list. SHAP group and feature
   names are generated from the evidence (G1–G3).
3. A number followed later in the line by a tag of a text field that contains it (a copied caveat or the
   model definition) is correct as copied text.
4. No keyword: the evidence tag is used. Neither: **unsupported** (decision 2).
5. Cross-check: if the tag names another field and the value equals the tagged field but not the
   keyword field, the claim is **incorrect (wrong field)**; if the value equals the keyword field, a
   warning records the tag mismatch.

## Rounding rule and classes
A quoted value is correct if it equals the field value rounded half-up (decimal arithmetic) to the number
of decimals quoted, with the same sign and unit; counts, times and dates must match exactly. A time
without a date is valid only for a timestamp on the forecast day.

| Class | Subtype | When |
|---|---|---|
| correct | — | equal under the rounding rule; fewer decimals than the skill asks give a precision warning (decision 3) |
| incorrect | wrong_value | differs from the field and from every other field |
| incorrect | wrong_field | equals another field of the same kind (swapped), or the tag's field instead of the described one |
| incorrect | wrong_unit / wrong_sign / wrong_date | other unit (no conversion); opposite or missing sign (a sign given in words such as "below" is accepted); a time whose field is on another day |
| unsupported | no_field / missing_field / null_field | no keyword and no tag; or the field is not in the evidence (e.g. a failed tool) or null |
| unparseable | approximate / malformed_number / malformed_tag | "about 1.2 kW"; "1.2.3"; a number inside a malformed tag |

Mismatch rate = (incorrect + unsupported + unparseable) / counted claims (used in Step 13 on the original drafts).

## Workflow (decision 4)
`Orchestrator.assess` runs the verifier after the Step 10 structure check. Its results are saved in the
review record (bound to the draft SHA-256), every non-correct claim becomes a finding with source
`verifier`, and any such finding makes the status REVISION_REQUIRED even if the reviewer said PASS.

## Commands (no API call, no cost)
```bash
python scripts/verify_report.py --all --show-claims       # every stored draft
python scripts/verify_report.py --report RPT-2010-04-24-49334f65 --version 1
```
Output: `reports/verification/<run>/summary.json`, `summary.md`, `claims.csv`.

## Tests (`tests/test_verifier.py`, 13)
The map is documented; reference drafts verify fully on every synthetic day; free Haiku-style wording
verifies; wrong value, swapped fields, wrong unit, wrong sign, missing date; the half-up rounding rule
and the precision warning; unsupported and unparseable claims; missing evidence (T09); the controlled
numeric errors T04, T05, T10 are caught without the reviewer and T01, T06–T08, T11 have no wrong number;
fixed wording ignored; verifier findings force REVISION_REQUIRED; the CLI over stored reports.

## Limits
The verifier checks numbers, not words: sign words ("ran low"), causes, missing caveats and injections
are the reviewer's job. A phrasing the map does not know makes a correct number *unsupported*; Step 13
reports these separately so map gaps are not counted as explainer errors without inspection.

## First run on the real drafts (2026-12-31, map 1.0.1)
8 stored drafts, 502 claims, mismatch rate 1.4%. Of the 7 flagged claims, 4 were verifier gaps, now fixed
(`08:00:` read as two numbers; "fewer than 28 days" not ignored; the date of "yesterday" in the
sensitivity line), and 1 more after the second run ("(26 of 28 days)": skipped fixed wording cut off the
following words, so the keyword was missed). Second run: 500 claims, mismatch rate 0.6% (3 claims).
Real explainer errors: a computed count "clipped at 0 kW at 10 hours" (2010-08-30, unsupported: no field,
the skill forbids arithmetic) and the malformed tag `{forecast_day: 2010-11-25}` (unparseable).

**Tag mismatches.** 41 correct values carried a tag of another field (mostly two tags placed together after
"1.180 kW at 10:00 {forecast.peak_kw} {forecast.peak_time}", swapped band tags, whole-list tags from skill
1.0.0, and a caveat tag on the cutoff date that the reviewer also flagged). They are counted separately
(`tag_mismatches`) and not as mismatches, because the value is right; they show why the keyword map, not
the tag, decides the field.
