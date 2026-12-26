"""Step 8: the project's own MCP server (stdio). Read-only; no publish or retrain tool.

    python mcp_server/server.py                       # serves evidence/ (verified at start-up)
    python mcp_server/server.py --evidence evidence --project-config config/project.json

Tools
  forecast(forecast_day, horizon_hours=24)            forecast block of the evidence record
  get_residuals(forecast_day)                         historical residuals (last 7 and 28 days)
  get_feature_summaries(forecast_day, include_detail=False)
                                                      recent load, SHAP summary, sensitivity test
Resources
  model://card                                        model metadata (validation-period facts only)
  forecasts://available                               the 192 forecast days and the days without one
Prompt
  forecast_report(forecast_day)                       report request in the forecast-report Agent Skill format

Every response carries the record's source file and SHA-256, so an explanation can be
traced back to the exact evidence it used. Invalid requests return clear errors.

Claude Desktop / Claude Code (stdio):
  {"command": "<repo>/.venv/bin/python", "args": ["<repo>/mcp_server/server.py", "--root", "<repo>"]}
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from mcp.server.fastmcp import FastMCP  # noqa: E402
from mcp.server.fastmcp.exceptions import ToolError  # noqa: E402

from loadcast.serving import EvidenceError, EvidenceStore  # noqa: E402

SERVER_NAME = "elec-copilot-forecasts"


def build_server(evidence_dir: Path, project_config: Path) -> FastMCP:
    project = json.loads(Path(project_config).read_text())
    store = EvidenceStore(evidence_dir, frozen_sha_prefix=project["frozen_models"]["catboost"]["sha256_prefix"])
    mcp = FastMCP(SERVER_NAME, instructions=(
        "Read-only access to verified evidence records of day-ahead household electricity-load forecasts "
        "(CatBoost 3-seed ensemble, issued at 00:00, 24 hours). Use only values returned by these tools. "
        "SHAP values are model sensitivities, not real-world causes. Reports are drafts: publication requires human approval."))

    def guard(fn, *args, **kwargs):
        try:
            return fn(*args, **kwargs)
        except EvidenceError as e:
            raise ToolError(str(e)) from None

    @mcp.tool()
    def forecast(forecast_day: str, horizon_hours: int = 24) -> dict:
        """Day-ahead forecast issued at 00:00 of `forecast_day` (YYYY-MM-DD, 2010-04-24 to 2010-11-25):
        24 hourly loads (kW) with the 10-90% validation error band, mean, minimum, peak with times,
        sum of hourly forecasts (kWh), flags and caveats. Only horizon_hours=24 is supported."""
        return guard(store.forecast, forecast_day, horizon_hours)

    @mcp.tool()
    def get_residuals(forecast_day: str) -> dict:
        """Historical residuals (actual minus predicted, kW) of the model's earlier forecasts over the
        last 7 and last 28 days before `forecast_day`, using only outcomes observed before 00:00."""
        return guard(store.residuals, forecast_day)

    @mcp.tool()
    def get_feature_summaries(forecast_day: str, include_detail: bool = False) -> dict:
        """Input summaries for `forecast_day`: recent load (the 168 input hours), SHAP attribution
        (base value, daily contributions of the 23 features, top 5, 5 groups, peak hour) and the
        sensitivity test. Set include_detail=true for the full 24 x 23 SHAP table."""
        return guard(store.feature_summaries, forecast_day, include_detail)

    @mcp.resource("model://card")
    def model_card() -> str:
        """Model metadata: definition, frozen hash, training and validation periods, validation MAE."""
        return json.dumps(store.model_card(project), indent=1)

    @mcp.resource("forecasts://available")
    def available() -> str:
        """The forecast days that have an evidence record, and the days without one (data outages)."""
        return json.dumps(store.available(), indent=1)

    @mcp.prompt()
    def forecast_report(forecast_day: str) -> str:
        """Request a forecast explanation report for one day."""
        return (f"Write a forecast explanation report for the forecast issued at 00:00 on {forecast_day}.\n"
                "1. Call forecast, get_residuals and get_feature_summaries for this day.\n"
                "2. Use only numbers, times and statements contained in the tool results; copy numbers exactly.\n"
                "3. Follow the report format of the forecast-report Agent Skill (skills/forecast-report/SKILL.md).\n"
                "4. Describe SHAP values as how the model used its inputs, not as real-world causes.\n"
                "5. State every flag and the relevant caveats; if evidence is missing, say so.\n"
                "6. Mark the report as a DRAFT awaiting human approval; do not publish it.")

    mcp._evidence_store = store  # for tests and diagnostics
    return mcp


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", type=Path, default=ROOT, help="repository root")
    ap.add_argument("--evidence", type=Path, default=None, help="evidence folder (default <root>/evidence)")
    ap.add_argument("--project-config", type=Path, default=None, help="default <root>/config/project.json")
    a = ap.parse_args()
    ev = a.evidence or a.root / "evidence"
    pc = a.project_config or a.root / "config" / "project.json"
    try:
        server = build_server(ev, pc)
    except EvidenceError as e:
        print(f"MCP server not started: {e}", file=sys.stderr)
        return 1
    server.run("stdio")
    return 0


if __name__ == "__main__":
    sys.exit(main())
