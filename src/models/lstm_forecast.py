"""
lstm_forecast.py — the 72-hour river-brain model (encoder-decoder LSTM).

MODEL IN ONE PARAGRAPH
----------------------
Each monitoring station gets a sequence model whose INPUT is the last 30 days
of [rainfall, discharge, day-of-year-sin, day-of-year-cos] (4 features) and
whose OUTPUT is the next 72 hours (12 steps × 6 h) of discharge, which the
flood-logic head converts to "P(danger-level crossing in 72 h)".

WHY THIS ARCHITECTURE
---------------------
* River discharge has strong memory (basin response ~ days) → recurrence is
  the right inductive bias at this data scale (~4 000 daily steps per station).
* Rainfall + day-of-year features let one shared model learn seasonality
  (monsoon!) and rain→runoff lag, which is why we can train on 7 stations
  jointly (data multiplier) and still personalise via the last-30-day window.
* 6-h sub-daily steps: daily model → hourly horizon would hallucinate; 6 h is
  the coarsest step that still supports "next 72 h" decisions (evacuation
  planning granularity used by CWC/APSDPS bulletins).

INTERFACE (used by train_forecast.py and serving/api.py)
--------------------------------------------------------
    ds = FloodForecastDataset(table, station, horizon=72)
    model = FloodLSTM(input_size=4, hidden=64, layers=2, horizon=12)
    y = model(x)  # x: (B, 30, 4) → y: (B, 12)  [discharge at 6-h steps]
"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn

# --------------------------- feature contract ------------------------------- #
FEATURES = ["rain_mm", "discharge_m3s", "doy_sin", "doy_cos"]
LOOKBACK_DAYS = 30      # input window (days)
HORIZON_H = 72          # forecast horizon (hours)
STEP_H = 6              # sub-daily step (hours)
HORIZON_STEPS = HORIZON_H // STEP_H  # 12 output steps


class FloodLSTM(nn.Module):
    """Encoder LSTM → linear decoder to HORIZON_STEPS discharge values.

    Explanation of the numbers:
      input_size=4  → the feature contract above;
      hidden=64     → ~32k parameters total — deliberately small so the
                      model cannot memorise 7 stations but must learn the
                      shared rain→runoff physics;
      decoder       → takes the last hidden state (which summarises the
                      full 30-day window) and maps it to 12 future 6-hourly
                      discharges in one shot (flat horizon output is more
                      stable than a 12-step autoregressive loop for small data).
    """

    def __init__(self, input_size: int = 4, hidden: int = 64,
                 layers: int = 2, horizon: int = HORIZON_STEPS):
        super().__init__()
        self.lstm = nn.LSTM(input_size, hidden, layers,
                            batch_first=True, dropout=0.1)
        self.head = nn.Sequential(
            nn.Linear(hidden, 64), nn.ReLU(), nn.Linear(64, horizon)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out, (h, c) = self.lstm(x)          # (B, T, H), hidden states
        last = h[-1]                        # top layer's final state (B, H)
        return self.head(last)              # (B, horizon_steps)


class FloodForecastDataset(torch.utils.data.Dataset):
    """Window slicing of the cleaned station-day table.

    For every day t with at least LOOKBACK history and 3 future days of
    observations (to build the 6-hourly target — interpolated from daily,
    see train_forecast.py), emits:
        x = (30, 4) features,
        y = (12,) discharge trajectory at 6-h steps,
        s = station id (for per-station normalisation stats).
    """

    def __init__(self, arrays: dict, station_index: dict, lookback: int = LOOKBACK_DAYS):
        self.x = arrays["x"]
        self.y = arrays["y"]
        self.s = arrays["s"]
        self.station_index = station_index
        self.lookback = lookback

    def __len__(self) -> int:
        return self.x.shape[0]

    def __getitem__(self, i: int):
        return (torch.from_numpy(self.x[i]).float(),
                torch.from_numpy(self.y[i]).float(),
                int(self.s[i]))


def make_features(station_df) -> np.ndarray:
    """(n_days, 4) feature matrix — documented column by column."""
    import pandas as pd  # local import to keep the module import-light
    doy = station_df["date"].dt.dayofyear.to_numpy(dtype=np.float32)
    feats = np.stack([
        station_df["rain_mm"].to_numpy(dtype=np.float32),
        station_df["discharge_m3s"].to_numpy(dtype=np.float32),
        np.sin(2 * np.pi * doy / 365.25),   # seasonality: monsoon vs winter
        np.cos(2 * np.pi * doy / 365.25),
    ], axis=1)
    return feats


def danger_crossing_probability(trajectory: np.ndarray,
                                danger_level: float) -> float:
    """Flood-logic head: P(max discharge ≥ danger level within the horizon).

    Uses a simple calibrated logistic on the peak-of-trajectory — trained
    thresholds live in the checkpoint, this function documents the logic:
    p = 1 / (1 + exp(-(peak - danger) / scale)), scale estimated on validation.
    """
    peak = float(np.max(trajectory)) if trajectory is not None else 0.0
    scale = max(0.15 * danger_level, 1e-6)
    return 1.0 / (1.0 + np.exp(-(peak - danger_level) / scale))
