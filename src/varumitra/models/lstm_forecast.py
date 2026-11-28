"""Encoder-decoder LSTM for 72-hour (3-day) river discharge forecasting.

Design (matches the SIC build spec: "LSTM sequence model fusing
rainfall + river gauge signals"):

  * Encoder LSTM (2 layers, hidden 64) reads the last 30 days of
    [rainfall, discharge, seasonal sin/cos]
  * Decoder LSTM unrolls 3 steps, autoregressive with teacher forcing
    during training (ground-truth discharge fed back 50% of the time),
    feeding only its own prediction at inference
  * All values are log1p-stabilized then standardized; checkpoints
    persist the normalization statistics for serving
  * Loss: MSE in normalized space, reported in m3/s after inversion
"""

from __future__ import annotations

import torch
import torch.nn as nn


class ForecastLSTM(nn.Module):
    """Seq2seq discharge forecaster (teacher-forcing capable)."""

    def __init__(self, n_features: int = 4, hidden: int = 64,
                 layers: int = 2, horizon: int = 3, dropout: float = 0.2):
        super().__init__()
        self.horizon = horizon
        self.encoder = nn.LSTM(n_features, hidden, num_layers=layers,
                               batch_first=True, dropout=dropout)
        self.decoder = nn.LSTM(n_features, hidden, num_layers=layers,
                               batch_first=True, dropout=dropout)
        self.head = nn.Linear(hidden, 1)
        self.start_token = nn.Parameter(torch.zeros(1, 1, n_features))

    def encode(self, x):
        _, (h, c) = self.encoder(x)
        return h, c

    def _decoder_input(self, batch, device, last_known):
        """First decoder step consumes a learned start token + the last
        observed discharge channel."""
        tok = self.start_token.expand(batch, 1, -1).to(device)
        tok = tok.clone()
        tok[:, :, 1] = last_known.reshape(batch, 1)   # discharge channel
        return tok

    def forward(self, x, y_teacher=None, teacher_ratio=0.0):
        device = x.device
        batch = x.size(0)
        h, c = self.encode(x)
        last_known = x[:, -1, 1]                      # (B,)
        inp = self._decoder_input(batch, device, last_known)
        outputs = []
        for t in range(self.horizon):
            out, (h, c) = self.decoder(inp, (h, c))
            y_t = self.head(out).reshape(batch)         # (B,)
            outputs.append(y_t)
            nxt = torch.zeros(batch, 1, x.size(2), device=device)
            nxt[:, 0, 1] = y_t                          # feed prediction back
            if y_teacher is not None and self.training and torch.rand(()) < teacher_ratio:
                nxt[:, 0, 1] = y_teacher[:, t]          # teacher forcing
            inp = nxt
        return torch.stack(outputs, dim=1)               # (B, H)
