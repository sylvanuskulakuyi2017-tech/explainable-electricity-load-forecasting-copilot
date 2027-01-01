"""Tests for scripts/eval13_findings.py: it lists the same findings the Step 13 metric counts. SYNTHETIC evidence."""
import importlib.util
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tests"))
from test_eval13 import ev13, scripted, setup  # noqa: E402,F401
from test_copilot import env  # noqa: E402,F401
from test_evidence import built, evaluated, project  # noqa: E402,F401

spec = importlib.util.spec_from_file_location("eval13_findings", ROOT / "scripts" / "eval13_findings.py")
ef = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ef)


def test_findings_match_the_metric(setup):
    b, st, p, tmp = setup
    r = ev13.write_manifest(b, p)
    days = [c["forecast_day"] for c in r["manifest"]["cases"]]
    ev13.run(b, p, client=scripted(st, days), ledger_path=tmp / "l.jsonl", cache_dir=tmp / "c",
             dotenv_path=tmp / "none", log=lambda *a: None)
    res = ev13.report(b, p)
    for lab in ("haiku", "sonnet"):
        nnu = ef.reviewer_findings(b, p, lab)
        assert len(nnu) == res["reviewer_non_numeric_unsupported"][lab]["non_numeric_unsupported"] == 1
        assert nnu[0]["category"] == "unsupported_causality" and nnu[0]["in_draft"] == "yes"
        assert "cooking" in nnu[0]["claim"]
        every = ef.reviewer_findings(b, p, lab, only_nnu=False)
        assert len(every) == res["reviewer_non_numeric_unsupported"][lab]["findings"] == 2
