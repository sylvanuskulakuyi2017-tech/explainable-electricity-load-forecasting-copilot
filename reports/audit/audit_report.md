# Dataset audit report

Generated automatically by `scripts/audit_dataset.py` v1.0.0 on 2026-12-21T06:37:42+00:00
(Python 3.14.4, pandas 3.1.2, runtime 37.4 s).
The audit only reads the file; it does not change any data.

**Dataset:** G. Hebrail, A. Berard, *Individual Household Electric Power Consumption*,
UCI Machine Learning Repository, 2006, DOI 10.24432/C58K54. Licence: CC BY 4.0.

## Summary
```
======================================================================
DATASET AUDIT  2026-12-21T06:37:42+00:00  (script 1.0.0)
======================================================================
File              data/raw/household_power_consumption.zip  (20,640,916 bytes)
SHA-256 (input)   9f84b46ade8a2d8e1286ec4b2b6c2987a45a755c59f263be3b3b3d10dfbda3ff
SHA-256 (data)    4259c9d7ece5dbee9ab8d53682baac68d791c864f0f64a52b4043cb3b90894b7  [household_power_consumption.txt]
Expected SHA-256  not given
Rows              2,075,259   Columns 9
Period            2006-12-16 17:24 .. 2010-11-26 21:02  (1441.15 days)
Sorted            True   duplicate timestamps 0   duplicate rows 0
Absent minutes    0 in 0 gaps
Missing rows      25,979 (1.2518%), partial 0
Missing load      25,979 of 2,075,259 grid minutes (1.2518%), 71 runs, longest 120.4 h
Negative values   0
Zero load         0   near-zero (<0.05 kW) 0
Load kW           mean 1.092  median 0.602  min 0.076  max 11.122
Outliers (load)   94,907 above Q3+1.5 IQR
Sub-meter > total 33   voltage out of band 57   stuck runs >=60 min 1
Complete days     1358 of 1442   hours <30 valid min 432
----------------------------------------------------------------------
Documented vs observed:
  [OK ] rows: documented 2075259, observed 2075259
  [OK ] columns (incl. Date, Time): documented 9, observed 9
  [OK ] period: documented December 2006 to November 2010 (47 months), observed 2006-12-16 17:24 to 2010-11-26 21:02
  [OK ] rows with missing values (%): documented ~1.25, observed 1.2518
  [OK ] data file name: documented household_power_consumption.txt, observed household_power_consumption.txt
----------------------------------------------------------------------
Findings requiring a decision: 6 (F1, F8, F9, F10, F11, F12)
======================================================================
```

## 1. File integrity
| item | value |
|---|---|
| input file | `data/raw/household_power_consumption.zip` |
| input size | 20,640,916 bytes |
| input SHA-256 | `9f84b46ade8a2d8e1286ec4b2b6c2987a45a755c59f263be3b3b3d10dfbda3ff` |
| data file | `household_power_consumption.txt` (132,960,755 bytes) |
| data SHA-256 | `4259c9d7ece5dbee9ab8d53682baac68d791c864f0f64a52b4043cb3b90894b7` |
| zip members / test | ['household_power_consumption.txt'] / OK |
| expected SHA-256 | not given |

## 2. Structure and format
- Rows (excluding header): **2,075,259**; physical lines: 2,075,260
- Columns (9): Date, Time, Global_active_power, Global_reactive_power, Voltage, Global_intensity, Sub_metering_1, Sub_metering_2, Sub_metering_3
- Separator `;`, line endings CRLF, UTF-8 decodable: True
- Unparseable timestamps: 0 

### Data types
| column | raw dtype (read as text) | parsed dtype |
|---|---|---|
| Date | str | datetime64[us] |
| Time | str | datetime64[us] |
| Global_active_power | str | float64 |
| Global_reactive_power | str | float64 |
| Voltage | str | float64 |
| Global_intensity | str | float64 |
| Sub_metering_1 | str | float64 |
| Sub_metering_2 | str | float64 |
| Sub_metering_3 | str | float64 |

### Missing-value tokens and unparseable values
| column | '?' | empty | unparseable | examples | max decimals |
|---|---|---|---|---|---|
| Global_active_power | 25979 | 0 | 0 | [] | 3 |
| Global_reactive_power | 25979 | 0 | 0 | [] | 3 |
| Voltage | 25979 | 0 | 0 | [] | 3 |
| Global_intensity | 25979 | 0 | 0 | [] | 3 |
| Sub_metering_1 | 25979 | 0 | 0 | [] | 3 |
| Sub_metering_2 | 25979 | 0 | 0 | [] | 3 |
| Sub_metering_3 | 0 | 25979 | 0 | [] | 3 |

## 3. Documented vs observed (UCI dataset page)
| item | documented | observed | match |
|---|---|---|---|
| rows | 2075259 | 2075259 | True |
| columns (incl. Date, Time) | 9 | 9 | True |
| column names | Date, Time, Global_active_power, Global_reactive_power, Voltage, Global_intensity, Sub_metering_1, Sub_metering_2, Sub_metering_3 | Date, Time, Global_active_power, Global_reactive_power, Voltage, Global_intensity, Sub_metering_1, Sub_metering_2, Sub_metering_3 | True |
| period | December 2006 to November 2010 (47 months) | 2006-12-16 17:24 to 2010-11-26 21:02 | True |
| rows with missing values (%) | ~1.25 | 1.252 | True |
| data file name | household_power_consumption.txt | household_power_consumption.txt | True |

## 4. Time axis
| item | value |
|---|---|
| first / last timestamp | 2006-12-16 17:24 / 2010-11-26 21:02 |
| span | 1441.15 days, 2,075,259 minutes |
| unique timestamps | 2,075,259 |
| sorted | True (0 backward steps) |
| not on a whole minute | 0 |
| duplicate timestamp rows | 0 (0 distinct, 0 conflicting) |
| duplicate rows (all columns) | 0 |
| gaps (absent rows) | 0 gaps, 0 minutes |

Step sizes between consecutive timestamps: {'0 days 00:01:00': 2075258}

Largest gaps (absent rows):
_none_

## 5. Missing values
- Rows with all measurements missing: **25,979** (1.2518%)
- Rows with some but not all measurements missing: 0
- On a complete 1-minute grid, minutes without a load value (row absent or missing):
  **25,979 of 2,075,259** (1.2518%)

Per column:
| column | count | pct |
|---|---|---|
| Global_active_power | 25979 | 1.252 |
| Global_reactive_power | 25979 | 1.252 |
| Voltage | 25979 | 1.252 |
| Global_intensity | 25979 | 1.252 |
| Sub_metering_1 | 25979 | 1.252 |
| Sub_metering_2 | 25979 | 1.252 |
| Sub_metering_3 | 25979 | 1.252 |

Missing runs by length (this decides the forward-fill limit in Step 2):
| run length | runs | minutes |
|---|---|---|
| 1 min | 38 | 38 |
| 2-5 min | 17 | 38 |
| 6-30 min | 3 | 51 |
| 31-60 min | 4 | 161 |
| 61-180 min | 2 | 153 |
| 181 min-1 day | 1 | 891 |
| > 1 day | 6 | 24647 |

Longest missing runs:
| start | end | minutes | hours |
|---|---|---|---|
| 2010-08-17 21:02 | 2010-08-22 21:27 | 7226 | 120.4 |
| 2010-09-25 03:56 | 2010-09-28 19:12 | 5237 | 87.3 |
| 2007-04-28 00:21 | 2007-04-30 14:23 | 3723 | 62 |
| 2009-06-13 00:30 | 2009-06-15 07:34 | 3305 | 55.1 |
| 2010-01-12 14:53 | 2010-01-14 19:01 | 3129 | 52.1 |
| 2010-03-20 03:52 | 2010-03-21 13:38 | 2027 | 33.8 |
| 2009-08-13 05:00 | 2009-08-13 19:50 | 891 | 14.8 |
| 2007-07-15 16:49 | 2007-07-15 18:11 | 83 | 1.4 |
| 2008-12-10 10:48 | 2008-12-10 11:57 | 70 | 1.2 |
| 2007-07-15 18:21 | 2007-07-15 19:07 | 47 | 0.8 |
| 2008-10-25 10:28 | 2008-10-25 11:10 | 43 | 0.7 |
| 2009-02-01 16:29 | 2009-02-01 17:06 | 38 | 0.6 |
| 2007-06-09 17:59 | 2007-06-09 18:31 | 33 | 0.6 |
| 2009-02-17 10:06 | 2009-02-17 10:29 | 24 | 0.4 |
| 2007-08-01 08:12 | 2007-08-01 08:32 | 21 | 0.3 |

Months with the highest share of missing minutes (%):
| month | missing % |
|---|---|
| 2010-08 | 16.19 |
| 2010-09 | 12.12 |
| 2007-04 | 8.62 |
| 2009-06 | 7.65 |
| 2010-01 | 7.01 |
| 2010-03 | 4.54 |
| 2009-08 | 2 |
| 2007-07 | 0.29 |
| 2008-12 | 0.16 |
| 2009-02 | 0.16 |
| 2007-06 | 0.1 |
| 2008-10 | 0.1 |

## 6. Descriptive statistics
| column | unit | count | mean | std | min | p1 | p25 | p50 | p75 | p99 | max | skewness |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Global_active_power | kW | 2049280 | 1.092 | 1.057 | 0.076 | 0.11 | 0.308 | 0.602 | 1.528 | 4.85 | 11.12 | 1.786 |
| Global_reactive_power | kW | 2049280 | 0.1237 | 0.1127 | 0 | 0 | 0.048 | 0.1 | 0.194 | 0.478 | 1.39 | 1.262 |
| Voltage | V | 2049280 | 240.8 | 3.24 | 223.2 | 232.1 | 239 | 241 | 242.9 | 248.3 | 254.2 | -0.3267 |
| Global_intensity | A | 2049280 | 4.628 | 4.444 | 0.2 | 0.6 | 1.4 | 2.6 | 6.4 | 20.6 | 48.4 | 1.849 |
| Sub_metering_1 | Wh | 2049280 | 1.122 | 6.153 | 0 | 0 | 0 | 0 | 0 | 38 | 88 | 5.945 |
| Sub_metering_2 | Wh | 2049280 | 1.299 | 5.822 | 0 | 0 | 0 | 0 | 1 | 36 | 80 | 7.091 |
| Sub_metering_3 | Wh | 2049280 | 6.458 | 8.437 | 0 | 0 | 0 | 1 | 17 | 20 | 31 | 0.7247 |

## 7. Value checks
- Negative values: {'Global_active_power': 0, 'Global_reactive_power': 0, 'Voltage': 0, 'Global_intensity': 0, 'Sub_metering_1': 0, 'Sub_metering_2': 0, 'Sub_metering_3': 0}
- Zero load (Global_active_power = 0): **0** minutes
- Near-zero load (0 < load < 0.05 kW): **0** minutes
- Smallest positive load: 0.076 kW

### Statistical outliers (descriptive; load is right-skewed, so these are not errors by themselves)
| column | iqr_1.5_low | iqr_1.5_high | iqr_3_high | robust_z_gt_3.5 | fence_high_1.5 |
|---|---|---|---|---|---|
| Global_active_power | 0 | 94907 | 14376 | 171076 | 3.358 |
| Global_reactive_power | 0 | 40420 | 3899 | 8594 | 0.413 |
| Voltage | 37187 | 13880 | 0 | 10707 | 248.7 |
| Global_intensity | 0 | 100961 | 16466 | 147067 | 13.9 |
| Sub_metering_1 | 0 | 169105 | 169105 | 0 | 0 |
| Sub_metering_2 | 0 | 77151 | 64224 | 0 | 2.5 |
| Sub_metering_3 | 0 | 0 | 0 | 715610 | 42.5 |

Ten highest load minutes:
| timestamp | kw |
|---|---|
| 2009-02-22 17:09 | 11.12 |
| 2007-03-04 19:34 | 10.67 |
| 2007-03-04 19:33 | 10.65 |
| 2009-02-22 17:08 | 10.54 |
| 2008-11-30 20:19 | 10.35 |
| 2008-10-19 01:24 | 10.29 |
| 2008-01-27 19:24 | 10.16 |
| 2007-03-04 19:32 | 10.15 |
| 2008-11-30 20:17 | 10.07 |
| 2008-10-19 01:25 | 10.06 |

## 8. Physical plausibility and consistency
| check | result |
|---|---|
| sub-meters > total active energy (1 Wh tolerance) | 33 rows (0.0016%), worst -2.40 Wh |
| unmetered energy (Wh/min): mean / min / max | 9.31 / -2.40 / 124.83 |
| sqrt(P^2+Q^2) vs V*I differ > 15 % (rows with V*I > 0.5 kVA) | 12151 of 1,133,937 (1.0716%), median rel. diff 0.0109 |
| voltage < 207 V / > 253 V | 0 / 57 |
| identical consecutive load readings >= 60 min | 1 runs |

Longest runs of identical load readings:
| start | minutes | value_kw |
|---|---|---|
| 2008-10-06 10:09 | 401 | 0.36 |

## 9. Calendar coverage and hourly preview
- Days in span: 1442; complete days (1440 valid minutes): 1358;
  partial days: 75; days without data: 9
- First day valid minutes: 396; last day: 1263
- Rows per year: {'2006': 21996, '2007': 525600, '2008': 527040, '2009': 525600, '2010': 475023}
- Hourly preview (hours with >= 30 valid minutes, no filling; Step 2 defines the final rule): 34,589 hours;
  hours with fewer valid minutes than: {'<60_valid_minutes': 504, '<45_valid_minutes': 438, '<30_valid_minutes': 432, '<1_valid_minutes': 421};
  hourly mean range 0.124-6.561 kW;
  hourly means below 0.05 kW: 0;
  below 0.1 kW: 0

## 10. Findings requiring a decision
The decision and justification columns are filled in during the Step 1 review.

| id | issue | evidence | affects | decision | justification |
|---|---|---|---|---|---|
| F1 | Missing load minutes | 25979 minutes (1.2518%) in 71 runs; longest 120.4 h | Step 2 coverage and forward-fill limit |  |  |
| F8 | Statistical outliers in load (high side) | 94907 minutes above Q3+1.5 IQR (3.358 kW); max 11.122 kW | keep or cap (load is right-skewed) |  |  |
| F9 | Sub-meters exceed total active energy | 33 rows (worst -2.4 Wh) | use of sub-meter features |  |  |
| F10 | Voltage outside 230 V +/-10 % | {'low': 0, 'high': 57} | voltage is not a model input |  |  |
| F11 | Identical consecutive load readings >= 60 min | 1 runs; longest 401 min | possible sensor freeze |  |  |
| F12 | Partial first/last day | first 396, last 1263 valid minutes | Step 3 split boundaries |  |  |

## 11. Configuration
`{"near_zero_kw": 0.05, "missing_tokens": ["", "?"], "voltage_band_v": [207, 253], "submeter_tolerance_wh": 1.0, "apparent_power_tolerance": 0.15, "stuck_run_min_minutes": 60}`
