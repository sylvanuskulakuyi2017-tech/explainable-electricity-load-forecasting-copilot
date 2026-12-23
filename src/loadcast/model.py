"""Step 5 LSTM forecaster: direct 24-hour output.

    X_seq (B,168,7) -> LSTM -> last hidden state h (B,H)
    [h, flatten(X_fut) (B,24*7), X_ctx (B,2)] -> Dense -> ReLU -> Dropout -> Linear -> (B,24)

Outputs are z-scores of load_kw (Step 3 scaler); convert with y*std + mean.
The head sees the 24 h and 168 h lag values of every target hour, so the
network mainly has to learn corrections to the daily and weekly patterns.
"""
from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
import torch
from torch import nn


class LSTMForecaster(nn.Module):
    def __init__(self, n_seq: int = 7, n_fut: int = 7, n_ctx: int = 2, horizon: int = 24,
                 lstm_layers: int = 1, hidden: int = 32, dense: int = 32,
                 lstm_dropout: float = 0.0, head_dropout: float = 0.1):
        super().__init__()
        self.hparams = dict(n_seq=n_seq, n_fut=n_fut, n_ctx=n_ctx, horizon=horizon, lstm_layers=lstm_layers,
                            hidden=hidden, dense=dense, lstm_dropout=lstm_dropout, head_dropout=head_dropout)
        self.lstm = nn.LSTM(n_seq, hidden, num_layers=lstm_layers, batch_first=True,
                            dropout=lstm_dropout if lstm_layers > 1 else 0.0)
        self.head = nn.Sequential(nn.Linear(hidden + horizon * n_fut + n_ctx, dense), nn.ReLU(),
                                  nn.Dropout(head_dropout), nn.Linear(dense, horizon))

    def forward(self, x_seq, x_fut, x_ctx):
        _, (h, _) = self.lstm(x_seq)
        return self.head(torch.cat([h[-1], x_fut.flatten(1), x_ctx], dim=1))


def n_params(model: nn.Module) -> int:
    return int(sum(p.numel() for p in model.parameters() if p.requires_grad))


def to_tensors(a: dict, device) -> tuple:
    return tuple(torch.as_tensor(a[k], dtype=torch.float32, device=device) for k in ("X_seq", "X_fut", "X_ctx", "y_z"))


@torch.no_grad()
def predict_z(model: nn.Module, x_seq, x_fut, x_ctx, batch: int = 2048) -> np.ndarray:
    model.eval()
    out = [model(x_seq[i:i + batch], x_fut[i:i + batch], x_ctx[i:i + batch]).cpu()
           for i in range(0, len(x_seq), batch)]
    return torch.cat(out).numpy().astype(np.float64)


def save_checkpoint(path: Path, model: LSTMForecaster, meta: dict) -> str:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    state = {k: v.detach().cpu() for k, v in model.state_dict().items()}
    torch.save({"hparams": model.hparams, "state_dict": state, "meta": meta}, path)
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_checkpoint(path: Path, device="cpu") -> tuple[LSTMForecaster, dict]:
    ck = torch.load(Path(path), map_location=device, weights_only=False)
    m = LSTMForecaster(**ck["hparams"]).to(device)
    m.load_state_dict(ck["state_dict"])
    m.eval()
    return m, ck["meta"]


def ensemble_predict_kw(models: list[nn.Module], tensors: tuple, scaler: dict) -> np.ndarray:
    """Equal-weight mean of the members' forecasts, in kW."""
    preds = [predict_z(m, *tensors[:3]) * scaler["std"] + scaler["mean"] for m in models]
    return np.mean(preds, axis=0)
