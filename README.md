# Explainable Electricity-Load Forecasting Copilot

Final project for Special Topics in AI. An LSTM forecasts hourly household
electricity load (UCI Individual Household Electric Power Consumption). A
project-specific MCP server exposes the forecasts to Claude, which writes
explanations that are checked automatically and published only after a
human approves them.

The workflow is in `docs/Project_Workflow_Steps_0-17.docx`.
**Status:** Step 0, project setup.

## Setup (Ubuntu, NVIDIA GTX 1060)

```bash
git clone <repo-url> elec-copilot && cd elec-copilot
python3 -m venv .venv && source .venv/bin/activate
python -m pip install --upgrade pip

# PyTorch first: the GTX 1060 (Pascal, sm_61) needs the CUDA 12.6 build.
# CUDA 12.8+ builds of PyTorch no longer include Pascal kernels.
pip install torch==2.14.0 --index-url https://download.pytorch.org/whl/cu126

pip install -r requirements.txt
cp .env.example .env          # then put your own API key into .env
python scripts/check_env.py   # add --cpu-ok on a machine without a GPU
```

Requires an NVIDIA driver recent enough for CUDA 12.6 (check with `nvidia-smi`).

## Repository layout (grows step by step)

| Path | Content |
|---|---|
| `docs/` | project workflow (Steps 0–17) |
| `scripts/check_env.py` | environment and secret-handling check |
| `AI_USE_LOG.md` | log of all AI assistance |

## Data, APIs, libraries and external sources

Updated as they are added.

- Dataset: G. Hebrail, A. Berard, *Individual Household Electric Power Consumption*,
  UCI Machine Learning Repository, 2006, DOI 10.24432/C58K54 (CC BY 4.0). Added in Step 1.
- API: Anthropic Claude Messages API. Added in Step 9.
- Libraries: PyTorch, NumPy, pandas, anthropic, mcp, python-dotenv, pytest.
- External source code: none.
