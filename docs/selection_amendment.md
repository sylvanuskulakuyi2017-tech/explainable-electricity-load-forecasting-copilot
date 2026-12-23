# Step 5D: Selection amendment

**Status:** DRAFT. It becomes binding when the student signs the approval line at the end and commits
this file **before** any test-split data are read (Step 6).
**Prepared:** 2026-12-23, with Claude (`claude-opus-5-5`); the decisions below were made by the student.

## 1. The original rule (unchanged, kept for the record)

`config/baselines.json` (committed in Step 4, before any LSTM training):

> Step 5 selects the LSTM configuration with the lowest mean MAE (kW) over 3 seeds on the primary validation
> set (00:00 issues). The LSTM is reported as better than a baseline only if its mean validation MAE is lower on
> exactly the same forecasts. Baselines are reference points and are never selected as the project model. The
> test split is used only in Step 6, after the model and evaluation settings are frozen.

`config/lstm.json` (committed before training): the final model is the equal-weight ensemble of the selected
configuration's three seed models (17, 29, 43).

**Applied as written in Step 5:** LSTM-B was selected (mean validation MAE 0.4911 kW). Its ensemble
(0.4836 kW) was frozen in `artifacts/lstm/frozen.json` (SHA-256 `2ffbcbf8…`). Neither file is edited by
this amendment; the amendment is recorded here instead.

## 2. Chronology

| # | Date (UTC) | Event | Evidence (fill in commit hashes) |
|---|---|---|---|
| 1 | 2026-12-22 | Baselines run; selection rule recorded | `config/baselines.json`, commit `________` |
| 2 | 2026-12-23 | `config/lstm.json` committed before training | commit `________` |
| 3 | 2026-12-23 14:40 | LSTM training; LSTM-B selected and frozen | `reports/lstm/`, `frozen.json` 2ffbcbf8…, commit `________` |
| 4 | 2026-12-23 | Step 5B: exploratory tree models on UCI validation (post-hoc) | verification run 20261223_182050_941454, commit `________` |
| 5 | 2026-12-23 | Step 5C: London verification of the UCI tree-model finding, validation only | training run b3960addb1158da7, `london_verification.zip`, commit `________` |
| 6 | 2026-12-23 | Amendment decided by the student | this file, commit `________` |
| 7 | pending | CatBoost models frozen; Step 6 protocol committed | `artifacts/catboost/frozen.json`, commit `________` |
| 8 | pending | Step 6: first and only read of the UCI test split | must come after #6 and #7 in the Git history |

**No test-split data (UCI 2010-04-24 to 2010-11-25, or the London test period) have been used for any
model, setting or decision up to and including event #6.**

## 3. Why the rule is amended

Evidence from validation data only (primary set: 197 midnight forecasts):

| Comparison (UCI) | Δ MAE (kW) | 95% interval (kW) |
|---|---|---|
| CatBoost ensemble vs LSTM-B ensemble | −0.0277 | [−0.0381, −0.0166] |
| CatBoost ensemble vs Ridge | −0.0285 | [−0.0354, −0.0212] |
| LSTM-B ensemble vs Ridge (Step 5) | −0.0008 | [−0.0128, +0.0113] |

The UCI comparisons use a 7-day circular block bootstrap, except the Step 5 row, which resampled single days.
All are exploratory and unadjusted.

**External verification (Step 5C).** The London dataset was used specifically to check whether the UCI finding
(both tree models outperform LSTM-B) holds on independent data. The same pipelines and settings were retrained
per home: 10 homes, validation only.

| UCI finding | London result | Verified? |
|---|---|---|
| CatBoost better than LSTM-B | better in 8/10 homes; Δ −0.0088 kW, 95% CI [−0.0158, −0.0027] | **yes** |
| Histogram boosting better than LSTM-B | better in 9/10 homes; Δ −0.0100 kW, 95% CI [−0.0179, −0.0030] | **yes** |
| CatBoost better than histogram boosting (UCI Δ −0.0077 kW) | 5/10 homes; Δ +0.0012 kW, 95% CI [−0.0007, +0.0037] | **no** (unresolved) |

The confirmed findings held for 3-, 7- and 14-day blocks.

The choice of CatBoost **over histogram boosting** therefore rests on:
- the UCI result alone, which is exploratory
- CatBoost's lower seed-to-seed variability (0.0009 vs 0.0067 kW for LSTM-B on UCI)
- its built-in per-forecast attributions

Histogram boosting stays a frozen comparator in Step 6.

Further reasons: CatBoost's per-forecast attributions (SHAP) support the explainable-copilot goal (Step 7),
and it runs on CPU.

## 4. Provenance of the tree settings

- The settings of histogram boosting and CatBoost were **not tuned on the UCI or the London validation data**
  (stated by the student).
- The source of the values (e.g. library defaults or values chosen before any validation run):
  `________________________` *(the student fills this in)*.
- The same settings were used unchanged for every London household.

## 5. Decision

| Role | Pipeline | Status |
|---|---|---|
| **Final copilot model** | CatBoost, seeds 17, 29, 43, equal-weight ensemble of the forecasts | to be frozen (#7) |
| Pre-registered comparator | LSTM-B 3-seed ensemble | frozen (2ffbcbf8…) |
| Exploratory comparator | Histogram gradient boosting, seed 17 | to be frozen (#7) |
| Baselines | the seven Step 4 baselines | fitted on training data, Step 4 |

Unchanged by this amendment:
- the data, splits, scaler and features of Steps 1–3
- the Step 4 baselines
- all LSTM checkpoints

The CatBoost pipeline uses its own 23 midnight features, so it forecasts **from 00:00 issue times only**.

## 6. Caveats to report

1. The tree models were added after the validation results were known, so their validation advantage is
   optimistic. The test result (Step 6) is the deciding evidence.
2. The comparison is of whole pipelines (inputs differ, e.g. the trees use a month feature), not of tree vs
   recurrent architectures.
3. Many comparisons were made on validation data; only the two pre-registered test comparisons below count
   as confirmatory.
4. The London verification uses a high-coverage subset (≥ 98% complete hours, screened over the whole window); its
   timestamp convention is unconfirmed (30-minute ambiguity).

## 7. Freeze requirements (event #7)

- `artifacts/catboost/`: the three saved CatBoost models, the histogram-boosting model, `feature_order.json`
  (the 23 features in order, with definitions), seeds, aggregation rule.
- **Reload check:** the reloaded models reproduce the saved validation forecasts. Tolerance 1e-6 kW for each
  model and for the ensemble.
- `artifacts/catboost/frozen.json` lists the SHA-256 hash of every file above, plus `config/dataset.json`,
  `scaler.json`, `samples.csv`, `hourly_features.csv` and this file.
- The tree scripts and their tests (leakage/perturbation, recomputation, reload) are committed in the repository.

## 8. Pre-registered Step 6 protocol

- **Test set:** UCI test split, the **192 forecasts issued at 00:00** (2010-04-24 to 2010-11-25), 4,608 hourly
  targets. The test set is scored **once**.
- **Before scoring:** every frozen hash (LSTM, CatBoost, baselines, data) is verified. A mismatch stops the run.
- **Models scored:**
  - the CatBoost ensemble and its three seeds
  - the LSTM-B ensemble and its three seeds
  - histogram boosting
  - the seven baselines

  SARIMA continues its state update through the test period with fixed parameters.
- **Primary metric:** MAE (kW). Also reported: RMSE, MAPE (actual ≥ 0.05 kW, exclusions reported), WAPE, bias,
  MAE by horizon and by hour of day.
- **Negative forecasts:** kept raw for scoring and flagged; the number of negative hourly forecasts is reported
  per model.
- **Primary (confirmatory) comparisons:**
  - (1) CatBoost ensemble vs Ridge
  - (2) CatBoost ensemble vs LSTM-B ensemble

  For each: the paired difference in daily MAE; 7-day circular block bootstrap, 10,000 resamples, fixed seed;
  95% interval. Holm adjustment over these two comparisons.
- **Secondary (exploratory) comparisons:** CatBoost ensemble vs histogram boosting, vs SARIMA, vs weekly
  naive; unadjusted and labelled exploratory.
- **Reporting obligation:** all results are reported whatever they show, including if CatBoost does not beat
  Ridge or LSTM-B. **No model, feature, setting or rule is changed after the test split is read.**
- **London:** remains validation only; its test period is not scored.

## Approval

Approved by: `__________________` (student)  Date: `__________`

Commit this file, then freeze (#7), then run Step 6.
