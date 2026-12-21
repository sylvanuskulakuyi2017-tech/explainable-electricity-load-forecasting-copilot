# Step 1: data-quality decisions

**Dataset:** G. Hebrail, A. Berard, *Individual Household Electric Power Consumption*,
UCI Machine Learning Repository, 2006, DOI 10.24432/C58K54, CC BY 4.0.
**Audit:** `scripts/audit_dataset.py` v1.0.0, run 2026-12-21T06:37:42Z.
Full output is in `audit_report.md`, `audit_results.json` and `audit_summary.txt` in this folder.
**Decided:** 2026-12-21 by Kulakunyi sylvanus. Interpretation and proposals were drafted with Claude
(`claude-opus-5-5`); the student made the final decision on each item (see `AI_USE_LOG.md`).

## Reference checksums
UCI publishes no checksum. These values, from the audited download, are the project's reference
and are checked again in Step 2 (`--expected-sha256`).

| file | bytes | SHA-256 |
|---|---|---|
| `household_power_consumption.zip` | 20,640,916 | `9f84b46ade8a2d8e1286ec4b2b6c2987a45a755c59f263be3b3b3d10dfbda3ff` |
| `household_power_consumption.txt` (inside the zip) | 132,960,755 | `4259c9d7ece5dbee9ab8d53682baac68d791c864f0f64a52b4043cb3b90894b7` |

## Agreement with the documentation
Rows (2,075,259), columns (9), column names, period (Dec 2006 to Nov 2010) and the share of rows
with missing values (1.2518%, documented as about 1.25%) all match the UCI dataset page.

## Decisions on the audit findings

| id | finding | evidence | decision | justification |
|---|---|---|---|---|
| F1 | Missing load minutes | 25,979 minutes (1.25%) in 71 runs. 7 runs of 14.8–120.4 h hold 25,538 of them; 55 runs are 5 minutes or shorter. | No filling at minute level. A minute marked missing stays missing. Hourly handling follows rules R3–R6 below. | Short gaps vanish in the hourly mean. Long outages can't be reconstructed without inventing data. |
| F8 | High statistical outliers | 94,907 minutes above Q3 + 1.5 IQR (3.358 kW); maximum 11.122 kW; highest hourly mean 6.561 kW | **Keep** all values; no capping. | Load is right-skewed (skewness 1.79), and peaks are real appliance use. The forecaster must learn peaks, not remove them. |
| F9 | Sub-meters exceed total active energy | 33 rows (0.0016%), at most 2.40 Wh over | **Keep** the raw values. When energy shares are computed (Step 7), negative unmetered energy is set to 0. | The excess is small enough to be rounding or timing between meters. Sub-meters are not LSTM inputs. |
| F10 | Voltage above 253 V (230 V +10%) | 57 minutes; maximum 254.2 V; none below 207 V | **Keep.** | A mild, physically possible excess. Voltage is not a model input. |
| F11 | Identical load readings for 401 minutes | 0.36 kW from 2008-10-06 10:09 to 16:49 (verification below) | **Set to missing**, reason `logger_freeze`. | All seven channels are frozen. Voltage, which normally changes almost every minute, has only 2 distinct values over 6.7 h, and current only 1. |
| F12 | Partial first and last day | first day 396 valid minutes (data starts 17:24); last day 1,263 (ends 21:02) | **Trim** to 2006-12-17 00:00 – 2010-11-25 23:59. | Daily forecast issue times then fall on complete days. Only 1,659 valid minutes are lost. |

Checks that passed and need no treatment:

| id | check | result |
|---|---|---|
| F2 | timestamps absent from the file | 0 gaps; every step is exactly 1 minute |
| F3 / F4 | duplicate timestamps / duplicate rows | 0 / 0 |
| F5 | time order | sorted, 0 backward steps |
| F6 | negative values | 0 in all columns |
| F7 | zero and near-zero load (< 0.05 kW) | 0 minutes; smallest load 0.076 kW; smallest hourly mean 0.124 kW |
| F13 | unparseable values or timestamps | 0 |
| – | partially missing rows | 0 (a row is either complete or entirely missing) |

### F11 verification
```
python -c "...; w = d[(d.t >= '2008-10-06 10:09') & (d.t < '2008-10-06 16:50')]; print(w.nunique())"
Global_active_power      1
Global_reactive_power    2
Voltage                  2
Global_intensity         1
Sub_metering_1           1
Sub_metering_2           1
Sub_metering_3           1
```

## Further observations
| id | observation | consequence |
|---|---|---|
| O1 | Missing values are written `?` in six columns but as an **empty field** in `Sub_metering_3`. | The parser treats both `?` and empty as missing (rule R1). |
| O2 | The clock does not change for summer time: no repeated hour in October and no skipped hour in March. | Timestamps are treated as a regular naive series. In summer, "hour of day" may be 1 h off local life; noted as a limitation. |
| O3 | No near-zero hours | The MAPE exclusion rule (Step 4, actual < 0.05 kW) is kept but currently excludes 0 hours; report this. |
| O4 | With a 70/15/15 split, the test period (from about late April 2010) contains the two longest outages (Aug 2010, 120.4 h; Sep 2010, 87.3 h). | Step 3 reports usable windows per split; the test period loses more windows. |
| O5 | Robust-z outlier counts are meaningless for the sub-meters, which are mostly zero. | Audit limitation; those counts are not used. |
| O6 | Line endings are CRLF. | Handled by the parser; no action. |

## Preprocessing rules for Step 2 (each is tested)
- **R1:** Parse with `?` and empty strings as missing, and timestamps as `%d/%m/%Y %H:%M:%S`. Check the zip's SHA-256 against the reference above before parsing.
- **R2:** Set 2008-10-06 10:09–16:49 to missing, with reason `logger_freeze` (F11).
- **R3:** Keep 2006-12-17 00:00 to 2010-11-25 23:59 (F12).
- **R4:** Hourly load = mean of the valid minutes in that hour, if there are **at least 45**. Otherwise the hour is missing. Store `valid_minutes` and a `missing` flag for every hour.
- **R5:** Never fill a missing hour in the stored hourly dataset. Filling happens only when model input windows are built (Step 3).
- **R6:** In the 168 h input window, a run of **at most 2** consecutive missing hours is filled with the last observed hour (forward fill only) and flagged. A longer run means the window is skipped. Any missing **target** hour means the window is skipped; targets are never filled.
- **R7:** No value is ever filled from a later reading: no interpolation and no backward fill.
