"""Step 8: read-only access to the verified Step 7 evidence records (used by the MCP server).

The store verifies the evidence manifest, the index and every record file against their
SHA-256 hashes when it is created, and refuses to serve if anything changed. It only
reads; there is no way to write, publish or retrain through it.
"""
from __future__ import annotations

import copy
import hashlib
import json
import re
from pathlib import Path

import pandas as pd


class EvidenceError(Exception):
    """A request the server rejects, with a message meant for the client."""


def _sha(p: Path) -> str:
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


DATE_RE = re.compile(r"^\s*(\d{4}-\d{2}-\d{2})(?:[ T](\d{1,2}):(\d{2})(?::(\d{2}))?)?\s*$")


class EvidenceStore:
    def __init__(self, evidence_dir: Path, expected_record_version: str | None = None,
                 frozen_sha_prefix: str | None = None):
        self.dir = Path(evidence_dir)
        man_p = self.dir / "manifest.json"
        if not man_p.exists():
            raise EvidenceError(f"evidence manifest not found: {man_p}")
        if _sha(man_p) != (self.dir / "manifest.json.sha256").read_text().split()[0]:
            raise EvidenceError("evidence manifest does not match its checksum; refusing to serve")
        self.manifest = json.loads(man_p.read_text())
        if _sha(self.dir / "index.csv") != self.manifest["index_sha256"]:
            raise EvidenceError("evidence index does not match the manifest; refusing to serve")
        self.index = pd.read_csv(self.dir / "index.csv", keep_default_na=False)
        bad = [r.file for r in self.index.itertuples() if _sha(self.dir / r.file) != r.sha256]
        if bad:
            raise EvidenceError(f"{len(bad)} evidence record(s) changed since Step 7 (e.g. {bad[0]}); refusing to serve")
        if expected_record_version and self.manifest["record_version"] != expected_record_version:
            raise EvidenceError(f"record version {self.manifest['record_version']} != expected {expected_record_version}")
        if frozen_sha_prefix and not self.manifest["model"]["frozen_json_sha256"].startswith(frozen_sha_prefix):
            raise EvidenceError("evidence was built with a different frozen model; refusing to serve")
        self.days = list(self.index["forecast_day"])
        self.first, self.last = self.days[0], self.days[-1]
        self._cache: dict[str, dict] = {}

    # ---------------------------------------------------------- validation
    def resolve_day(self, forecast_day: str, horizon_hours: int = 24) -> str:
        if horizon_hours != 24:
            raise EvidenceError(f"unsupported horizon {horizon_hours} h: forecasts cover exactly 24 hours (00:00-23:00)")
        m = DATE_RE.match(str(forecast_day))
        if not m:
            raise EvidenceError(f"'{forecast_day}' is not a date; use YYYY-MM-DD (forecasts are issued at 00:00)")
        day, hh, mm = m.group(1), m.group(2), m.group(3)
        try:
            pd.Timestamp(day)
        except ValueError:
            raise EvidenceError(f"'{day}' is not a valid calendar date")
        if hh is not None and (int(hh) != 0 or int(mm) != 0 or (m.group(4) not in (None, "00"))):
            raise EvidenceError(f"forecasts are issued at 00:00 only; '{forecast_day}' is not a midnight issue time")
        if day < self.first or day > self.last:
            raise EvidenceError(f"no forecast for {day}: forecasts are available from {self.first} to {self.last} (UCI test period)")
        if day not in self.days:
            raise EvidenceError(f"no forecast for {day}: its 168-hour input window or its target day is incomplete "
                                "(data outage), so no forecast was issued; see forecasts://available")
        return day

    def record(self, forecast_day: str, horizon_hours: int = 24) -> dict:
        day = self.resolve_day(forecast_day, horizon_hours)
        if day not in self._cache:
            self._cache[day] = json.loads((self.dir / "test" / f"{day}.json").read_text())
        return copy.deepcopy(self._cache[day])

    # --------------------------------------------------------------- views
    def _header(self, rec: dict, day: str) -> dict:
        row = self.index[self.index["forecast_day"] == day].iloc[0]
        return {"forecast_id": rec["forecast_id"], "forecast_day": rec["forecast_day"], "issue_time": rec["issue_time"],
                "information_cutoff": rec["information_cutoff"], "horizon_hours": rec["horizon_hours"],
                "model": rec["model"]["name"], "model_definition": rec["model"]["definition"],
                "record_version": rec["record_version"], "units": rec["units"],
                "source": {"file": f"evidence/{row.file}", "sha256": row.sha256}}

    def forecast(self, forecast_day: str, horizon_hours: int = 24) -> dict:
        rec = self.record(forecast_day, horizon_hours)
        return {**self._header(rec, rec["forecast_day"]), "forecast": rec["forecast"], "error_band": rec["error_band"],
                "flags": rec["flags"], "caveats": rec["caveats"]}

    def residuals(self, forecast_day: str) -> dict:
        rec = self.record(forecast_day)
        rel = [f for f in rec["flags"] if f.startswith("RESIDUAL_WINDOW") or f == "MISSING_FIELD"]
        return {**self._header(rec, rec["forecast_day"]), "historical_residuals": rec["historical_residuals"], "flags": rel}

    def feature_summaries(self, forecast_day: str, include_detail: bool = False) -> dict:
        rec = self.record(forecast_day)
        shap = rec["shap"]
        if not include_detail:
            shap = {k: v for k, v in shap.items() if k != "detail"}
            shap["detail"] = "omitted; call again with include_detail=true for the full 24 x 23 table"
        rel = [f for f in rec["flags"] if f in ("FILLED_INPUT_HOURS", "SENSITIVITY_UNAVAILABLE", "MISSING_FIELD")]
        return {**self._header(rec, rec["forecast_day"]), "recent_load": rec["recent_load"], "shap": shap,
                "sensitivity_test": rec["sensitivity_test"], "flags": rel,
                "caveats": [c for c in rec["caveats"] if "SHAP" in c or "cutoff" in c]}

    def model_card(self, project: dict | None = None) -> dict:
        m = self.manifest["model"]
        card = {"model": m["name"], "definition": m["definition"], "members": m["members"],
                "frozen_json_sha256": m["frozen_json_sha256"], "training_period": m["training_period"],
                "validation_mae_kw": m["validation_mae_kw"],
                "validation_period": "2009-09-20 to 2010-04-23 (forecasts issued at 00:00)",
                "issue_time": "00:00 daily", "horizon_hours": 24, "input_window_hours": 168,
                "features": 23, "explainability": "SHAP (CatBoost TreeSHAP, mean of the three members)",
                "dataset": "UCI Individual Household Electric Power Consumption (one household, Sceaux, France), DOI 10.24432/C58K54",
                "evidence_record_version": self.manifest["record_version"],
                "note": "Only information available before the forecast period is listed here; the test-period evaluation "
                        "(reports/test) is not part of the evidence for individual forecasts."}
        if project:
            card["publication_control"] = project.get("publication_control", {}).get("method")
            card["metrics"] = project.get("metrics")
        return card

    def available(self) -> dict:
        all_days = pd.date_range(self.first, self.last, freq="D").strftime("%Y-%m-%d")
        missing = [d for d in all_days if d not in self.days]
        return {"count": len(self.days), "first": self.first, "last": self.last, "issue_time": "00:00",
                "days": self.days, "days_without_forecast": missing,
                "reason_for_missing": "input window or target day incomplete because of data outages"}
