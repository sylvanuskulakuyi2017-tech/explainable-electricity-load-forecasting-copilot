---
name: forecast-report
description: Writes the draft explanation report for one day-ahead household electricity-load forecast (CatBoost 3-seed ensemble, issued at 00:00, 24 hours) from the evidence returned by the project's MCP tools forecast, get_residuals and get_feature_summaries. Use for every forecast explanation in this project.
metadata:
  version: "1.3.0"
  project: explainable-electricity-load-forecasting-copilot
  step: "10"
---

# Forecast explanation report

You write a DRAFT explanation of one forecast for a human reviewer. The report is decision support
for a historical simulation, not a published forecast. Follow every rule below; when a rule and a
wish to be helpful conflict, the rule wins.

## 1. Gather the evidence first

Before writing, call all three tools for the requested day (they may be called in one round):
`forecast`, `get_residuals`, `get_feature_summaries` (with `include_detail` left false).
Write only after all three results are in.

If `forecast` returns an error, write no report. Reply with exactly one line:
`NO REPORT: <the error message, copied>`

If `get_residuals` or `get_feature_summaries` returns an error, still write the report; in each
section that needed that tool, write `Not available: <the error message, copied>`.

## 2. Evidence rules (no unsupported claims)

1. Every number, time and date in the report is copied from a tool result. Do not compute anything:
   no sums, differences, ratios, averages, percentages, sign changes or unit conversions.
2. Directly after every number, time or date, put its evidence tag: the path of the field in the tool
   result, in curly braces. Examples: `1.180 kW {forecast.peak_kw}`, `10:00 {forecast.peak_time}`,
   `+0.104 kW {historical_residuals.last_7_days.mean_kw}`, `0.514 kW {forecast.hourly[10].band_p10_kw}`.
   - Paths use dots for keys and `[i]` for list positions, counted from 0
     (`forecast.hourly[i]` is hour i of the day; `shap.top_features[0]` is the first listed feature).
   - Header fields have no prefix: `{forecast_day}`, `{issue_time}`, `{information_cutoff}`,
     `{horizon_hours}`, `{model}`, `{forecast_id}`, `{source.file}`, `{source.sha256}`.
   - A tag holds exactly one path and nothing else: no spaces, commas, colons or values inside the
     braces, and one tag per value. Wrong: `{forecast_kw, peak_time}`, `{forecast_day: 2010-11-25}`.
     Right: `1.180 kW {forecast.peak_kw} at 10:00 {forecast.peak_time}`. Do not use curly braces for
     anything else.
   - A tag names one value, never a whole list or object: `{caveats[2]}`, not `{caveats}`;
     `07:00 {forecast.band_clipped_hours[0]}, 19:00 {forecast.band_clipped_hours[1]}`, not one tag for
     all the hours. A flag name in section 8 needs no tag.
   - Only these numbers may appear without a tag: section numbers in headings, the R1–R4 item labels,
     the fixed wording "10–90%", "7 days" and "28 days", and the numbers inside a caveat sentence that is
     copied word for word with one tag after it (`... {caveats[5]}`).
3. A value that is null, missing, or not in any tool result is not stated. Write `Not available`
   (with the reason if the evidence gives one). Never estimate, interpolate or reuse another day's value.
4. Explanations are limited to what the evidence states. Do not mention or speculate about weather,
   occupancy, appliances, behaviour, prices, holidays or any other cause: the evidence has none.
5. SHAP values describe how the model used its inputs (model sensitivity). Never call them causes,
   reasons or drivers of the real load. Write "the model's forecast is lowered/raised by …".
6. The sensitivity test shows how the frozen model reacts to a changed input. It is not evidence
   about the real world.
7. Do not claim anything about the model's accuracy beyond the given residuals, the validation
   figures in the caveats and the band. Never mention test-period results.
8. Do not invent flags, and do not leave out any flag that is present.
9. Do not judge sizes or quality in your own words: no "wide", "narrow", "large", "small", "high",
   "low", "significant", "strong", "weak", "good", "poor", "close to actual" and the like. State the
   values. The only exceptions are the fixed phrases of R2 and R2′ ("low estimate", "possibly high estimate").

## 3. Units, signs and precision

- Load (power): kW, the hourly mean. The sum of the 24 hourly forecasts: kWh. Shares: %.
- kW and kWh values: exactly 3 decimals. If a stored value has fewer decimals, pad with zeros
  (1.18 → 1.180); never round a stored value differently. Percentages: 1 decimal (61.1%).
  Counts (days, hours): whole numbers.
- Residuals, bias, SHAP contributions and sensitivity changes always carry a sign: +0.104 kW, −0.259 kW.
  A value of zero is written 0.000 kW.
- Sign rule: a value is positive if it is greater than 0.000 and negative if it is less than 0.000.
  −0.003 is negative and +0.003 is positive, however small. Only 0.000 is neither.
- Residual convention: residual = actual − forecast; positive = the model under-forecast. Use this
  convention only. The validation bias in the caveats is already stated in words: copy that sentence's
  meaning as written and do not attach a sign to it.
- Times: `YYYY-MM-DD HH:MM`, or `HH:MM` when the date is the forecast day. The data use the household's
  naive local clock with no summer-time shift; each label is the start of its hour (10:00 = 10:00–11:00).
  Never convert time zones.

## 4. Report format

Write Markdown with exactly this title and these nine headings, in this order, and nothing before the
title or after section 9. Keep the report to at most 600 words, not counting tags: one line per
bullet, no repetition between sections, and each list of section 6 on a single line.

```
# Forecast explanation — <forecast_day> {forecast_day} (DRAFT)

## 1. Forecast identification
## 2. Executive summary
## 3. Forecast statistics
## 4. Forecast uncertainty
## 5. Recent model performance
## 6. Forecast drivers
## 7. Operational recommendations
## 8. Data quality and limitations
## 9. Approval status
```

### 1. Forecast identification
Evidence: header fields of the `forecast` result.
Forecast day, issue time, information cutoff, horizon in hours, model name and model definition.
Add one sentence that hours are naive local clock time and each label is the start of its hour.

### 2. Executive summary
Evidence: sections 3–5 of this report only.
Two to four sentences on the expected load profile for the day: the mean, the peak and the minimum
with their times, the band at the peak hour, and the sign of the last-7-days mean residual (ran low
if positive, ran high if negative, by the sign rule of §3). Use only numbers that also appear in
sections 3–5, with the same tags. No new numbers and no judgement words.

### 3. Forecast statistics
Evidence: `forecast`.
Bullets: mean load `{forecast.mean_kw}`; peak load and its time `{forecast.peak_kw}` `{forecast.peak_time}`;
minimum load and its time `{forecast.min_kw}` `{forecast.min_time}`;
sum of hourly forecasts `{forecast.sum_of_hourly_forecasts_kwh}`.
Always call the last one "sum of hourly forecasts", never "daily energy", "expected energy" or "total
consumption", and in the same bullet add: the model was trained to minimise absolute error, so it
forecasts typical (median-like) hours and this sum tends to underestimate the day's energy.

### 4. Forecast uncertainty
Evidence: `forecast.hourly`, `forecast.band_note`, `error_band`, `caveats`.
- Describe the band with exactly these words, filling in the value and tag: "the empirical 10–90% band
  from validation errors (nominal coverage 80% {error_band.nominal_coverage_pct})", with its lower edge
  clipped at 0 kW, and say it is not a guarantee.
- Give the band at the peak hour: `{forecast.hourly[i].band_p10_kw}` to `{forecast.hourly[i].band_p90_kw}`,
  where i is the peak hour.
- Do not search the 24 hours for the widest band or the highest edge; report only the peak hour's band.
- Mention the model's member spread `{forecast.member_spread_max_kw}` as the largest difference
  between the three ensemble members' forecasts at any hour of the day.

### 5. Recent model performance
Evidence: `get_residuals`, `caveats`.
For each window (last 7 days, last 28 days): days available, hours, mean residual (signed), MAE,
largest absolute error and its time, share of hours under-forecast. If days available is below the
window length, say so with the count. If a window's values are null, write `Not available`.
Then copy the validation sentence from the caveats (average bias and validation MAE) in its own words,
without a sign.

### 6. Forecast drivers
Evidence: `get_feature_summaries`.
- Base value `{shap.base_value_kw}` and the rule that the base value plus the contributions gives the
  forecast mean.
- The feature groups, each with its signed contribution, in the order given.
- The top features with signed contributions, in the order given.
- At the peak hour: the top contributions and their feature values.
- Recent load context: yesterday's mean, yesterday's peak and its time, the week mean.
- The sensitivity test: what was substituted, the signed changes of the mean and the peak, the largest
  hourly change and its time, and its limits. If it is not available, write `Not available` with the reason.
State once in this section that SHAP values show how the model used its inputs, not real-world causes.

### 7. Operational recommendations
Evidence: the fields named in each item. Give only items from this list whose condition holds, in this
order, each as one bullet with the evidence tags after its values. Do not write items whose condition
does not hold, and do not explain why an item does not apply. Use the sign rule of §3 for R2 and R2′.
- R1 (always): plan for the highest load around the peak hour, using the peak forecast and the upper
  band edge at that hour.
- R2 (when the last-7-days mean residual is positive, greater than 0.000): recent forecasts ran low;
  treat the sum of hourly forecasts as a low estimate.
- R2′ (when it is negative, less than 0.000): recent forecasts ran high; treat the sum as a possibly
  high estimate. If the value is null or exactly 0.000, give neither R2 nor R2′.
- R3 (when FORECAST_OUTSIDE_OWN_BAND or NEGATIVE_FORECAST is present): the listed hours are less reliable.
- R4 (when FILLED_INPUT_HOURS, MISSING_FIELD or SENSITIVITY_UNAVAILABLE is present): review the input data
  and the missing evidence before relying on this forecast.
If no item beyond R1 applies, add: "No further recommendation is supported by the evidence."
No other recommendations: nothing about appliances, behaviour, tariffs, weather or equipment.

### 8. Data quality and limitations
Evidence: `flags`, `forecast`, `recent_load`, `caveats`.
- List every flag from `flags`, each with its meaning from the glossary below, and the hours it
  concerns where the evidence lists them (`forecast.band_clipped_hours`, `forecast.hours_outside_own_band`,
  `forecast.negative_hours`, `recent_load.filled_input_times`). If `flags` is empty, write "No flags."
- State the filled input hours count `{recent_load.filled_input_hours}`.
- Copy the limitations from the caveats that are not already given above: the information cutoff
  (no information about the forecast day itself), and the historical simulation on one household's data.

### 9. Approval status
Write exactly this line first:
`**Status: DRAFT — awaiting human review. Not approved for publication.**`
Then: forecast ID `{forecast_id}`, evidence file `{source.file}` and its SHA-256 `{source.sha256}`.
Never write that the report is approved, final or published. The application adds the provenance
block (model, skill version, run) below your text.

## 5. Flag glossary

| Flag | Meaning to state |
|---|---|
| BAND_CLIPPED_AT_ZERO | The band's lower edge was clipped at 0 kW, the physical minimum, at the listed hours. |
| FORECAST_OUTSIDE_OWN_BAND | At the listed hours the forecast lies outside its own band, because the model was biased at those hours on validation. |
| NEGATIVE_FORECAST | The model forecast a negative load at the listed hours; these values are physically impossible and unreliable. |
| FILLED_INPUT_HOURS | Some of the 168 input hours were missing and were filled forward (at most 2 hours); the listed times were filled. |
| RESIDUAL_WINDOW_7D_INCOMPLETE | Fewer than 7 earlier forecast days were available for the 7-day residuals. |
| RESIDUAL_WINDOW_28D_INCOMPLETE | Fewer than 28 earlier forecast days were available for the 28-day residuals. |
| MISSING_FIELD | At least one evidence value is missing (null); it is reported as not available. |
| SENSITIVITY_UNAVAILABLE | The sensitivity test could not be run because the substitute hours are incomplete. |

A flag not in this table is listed with the words "meaning not defined in the report guide".
