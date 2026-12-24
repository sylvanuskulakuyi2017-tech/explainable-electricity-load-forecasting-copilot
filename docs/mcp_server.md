# Step 8 — Project MCP server

`mcp_server/server.py` is a read-only MCP server (stdio, MCP Python SDK v1 / FastMCP). It serves the
verified Step 7 evidence records; it does not recompute forecasts, and it has no publish, write or
retrain tool.

## Start-up integrity
The server refuses to start (exit code 1, reason on stderr) unless:
1. `evidence/manifest.json` matches `manifest.json.sha256`;
2. `evidence/index.csv` matches the SHA-256 in the manifest;
3. every record file matches its SHA-256 in the index;
4. the manifest's frozen-model hash starts with the prefix in `config/project.json`.

## Interface
| Kind | Name | Returns |
|---|---|---|
| tool | `forecast(forecast_day, horizon_hours=24)` | forecast block (24 hourly kW, 10–90% band, mean, min, peak and times, sum of hourly forecasts), error band, flags, caveats |
| tool | `get_residuals(forecast_day)` | residuals of earlier forecasts over the last 7 and 28 days |
| tool | `get_feature_summaries(forecast_day, include_detail=False)` | recent load, SHAP summary (full 24 × 23 table only with `include_detail=true`), sensitivity test |
| resource | `model://card` | model definition, frozen hash, training period, **validation** MAE (no test metrics) |
| resource | `forecasts://available` | the forecast days, and the days without a forecast |
| prompt | `forecast_report(forecast_day)` | report request; output is a DRAFT for human approval (format set in Step 10) |

Every tool result has `forecast_id` and `source` (file and SHA-256) for traceability.

## Errors (returned as MCP tool errors)
Not a date · invalid calendar date · non-midnight issue time ("issued at 00:00 only") · date outside
2010-04-24..2010-11-25 · day without a forecast (data outage) · horizon other than 24.

## Running
```bash
python mcp_server/server.py --root .           # waits for an MCP client on stdin/stdout
npx @modelcontextprotocol/inspector .venv/bin/python mcp_server/server.py --root .   # optional, interactive check
```
Claude Desktop / Claude Code configuration (absolute paths):
```json
{"mcpServers": {"elec-copilot": {"command": "/ABS/PATH/elec-copilot/.venv/bin/python",
  "args": ["/ABS/PATH/elec-copilot/mcp_server/server.py", "--root", "/ABS/PATH/elec-copilot"]}}}
```

## Tests
`tests/test_mcp_server.py` (14 tests, synthetic evidence): store blocks equal the record files; the
error cases; changed evidence refused (store and server start-up); model card has no test metrics; a
real stdio `ClientSession` lists exactly the 3 tools (none that publishes or retrains), the 2
resources and the prompt; tool results through MCP equal the direct Python output; errors come back
with `isError`.
