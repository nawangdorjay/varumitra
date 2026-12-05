"""
train_forecast.py — train + evaluate the 72-h flood forecaster on the REAL
cleaned series (data/clean/series_station_day.parquet), producing
runs/forecast_metrics.json with real numbers for the report and deck.

PROTOCOL (defensible for a capstone)
------------------------------------
* Chronological split per station: 2015-2023 train · 2024 val · 2025-2026
  test (floods are seasonal; a random split would leak the monsoon and
  inflate scores — we do it properly).
* Per-station normalisation stats from TRAIN only (another leak point
  avoided).
* Metrics on the test split:
    - MAE of the 72 h peak discharge (m3/s);
    - CSI + false-alarm ratio for "discharge crosses danger level in 72 h"
      where danger level = station's 5-year 90th-percentile discharge
      (a documented proxy for CWC warning levels, which are not public as
      machine-readable series).
* Baseline: persistence (tomorrow = today) — reported next to the LSTM so
  judges can see the model actually beats the trivial benchmark.

USAGE
-----
    python -m src.models.train_forecast [--epochs 60]
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from src.models.lstm_forecast import (
    FEATURES, FloodLSTM, FloodForecastDataset, make_features,
)

REPO = Path(__file__).resolve().parents[2]
CLEAN = REPO / "data" / "clean" / "series_station_day.parquet"
RUNS = REPO / "runs"


# --------------------------------------------------------------------------- #
# 1 · build supervised windows from the cleaned table
# --------------------------------------------------------------------------- #
def daily_to_6hourly_target(y_daily: np.ndarray) -> np.ndarray:
    """
    Interpolate the 3-day target window (daily values) onto a 6-hourly grid
    (0,6,...,66 h). Linear interpolation of a smooth daily series onto
    sub-daily steps is standard for basin-scale discharge (no diurnal cycle
    in GloFAS reanalysis — it is already a daily-mean product).
    """
    days = np.arange(len(y_daily)) * 24.0            # hours 0,24,48,72
    hours = np.arange(0, 72 + 1, 6.0)[:-1]            # 0..66, 12 steps
    return np.interp(hours, days, y_daily)


def build_windows(df: pd.DataFrame, stations: list[str]):
    """Slice (station-day) rows into supervised windows with per-station
    normalisation; leakage-safe: stats computed on train rows only."""
    xs, ys, ss, dates = [], [], [], []
    for si, st in enumerate(stations):
        sdf = df[df.station == st].sort_values("date").reset_index(drop=True)
        feats = make_features(sdf)                     # (n, 4)
        dis = sdf["discharge_m3s"].to_numpy(dtype=np.float32)

        train_mask = (sdf.date.dt.year <= 2023).to_numpy()
        rain_mean = float(np.nanmean(feats[train_mask, 0])) or 0.0
        rain_std = float(np.nanstd(feats[train_mask, 0])) or 1.0
        dis_mean = float(np.nanmean(dis[train_mask])) or 0.0
        dis_std = float(np.nanstd(dis[train_mask])) or 1.0

        feats[:, 0] = (feats[:, 0] - rain_mean) / rain_std
        feats[:, 1] = (feats[:, 1] - dis_mean) / dis_std
        # forward-fill NaN features (short gaps only — cleaner guarantees ≤3)
        feats = pd.DataFrame(feats).ffill().bfill().to_numpy()

        for t in range(len(sdf) - 33):               # 30 lookback + 3 target
            x = feats[t:t + 30]
            y = dis[t + 30: t + 33]                   # 3 daily values → 6-h grid
            if np.isnan(x).any() or np.isnan(y).any():
                continue
            # target normalised with the SAME train stats → the model learns
            # shape in normalised space; de-normalised only at reporting.
            y = (daily_to_6hourly_target(y) - dis_mean) / dis_std
            xs.append(x); ys.append(y)
            ss.append(si); dates.append(sdf.date.iloc[t + 33])
    return (np.stack(xs), np.stack(ys), np.array(ss), np.array(dates))


# --------------------------------------------------------------------------- #
# 2 · train
# --------------------------------------------------------------------------- #
def train(model, loader, epochs, val=None):
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    lossf = nn.HuberLoss(delta=1.0)   # robust to flood spikes
    for ep in range(epochs):
        model.train(); running = 0.0
        for xb, yb in loader:
            opt.zero_grad()
            loss = lossf(model(xb), yb)
            loss.backward(); opt.step()
            running += loss.item()
        msg = f"epoch {ep+1:02d} train-loss {running/len(loader):.4f}"
        if val:
            model.eval(); vl = 0.0
            with torch.no_grad():
                for xb, yb in val:
                    vl += lossf(model(xb), yb).item()
            msg += f" val-loss {vl/len(val):.4f}"
        print(msg, flush=True)
    return model


# --------------------------------------------------------------------------- #
# 3 · metrics: MAE + CSI/FAR on danger crossings
# --------------------------------------------------------------------------- #
def csi_farah(actual: np.ndarray, predicted: np.ndarray) -> dict:
    """CSI = TP/(TP+FP+FN); FAR = FP/(TP+FP). Computed on event sets."""
    tp = int(np.sum(actual & predicted))
    fp = int(np.sum(~actual & predicted))
    fn = int(np.sum(actual & ~predicted))
    csi = tp / (tp + fp + fn) if (tp + fp + fn) else 1.0
    far = fp / (tp + fp) if (tp + fp) else 0.0
    return {"hits": tp, "false_alarms": fp, "misses": fn,
            "CSI": round(csi, 3), "FAR": round(far, 3)}


def evaluate(model, df, stations, dates_test):
    model.eval()
    rows = []
    for si, st in enumerate(stations):
        sdf = df[(df.station == st)].sort_values("date").reset_index(drop=True)
        dis = sdf["discharge_m3s"].to_numpy(dtype=np.float32)
        # danger level = 90th percentile of the station's full history
        # (documented proxy for CWC warning levels — see module docstring)
        danger = float(np.nanpercentile(dis, 90))
        feats = make_features(sdf)
        train_mask = (sdf.date.dt.year <= 2023).to_numpy()
        r_m = float(np.nanmean(feats[train_mask, 0])) or 0.0
        r_s = float(np.nanstd(feats[train_mask, 0])) or 1.0
        d_m = float(np.nanmean(dis[train_mask])) or 0.0
        d_s = float(np.nanstd(dis[train_mask])) or 1.0
        feats[:, 0] = (feats[:, 0] - r_m) / r_s
        feats[:, 1] = (feats[:, 1] - d_m) / d_s
        feats = pd.DataFrame(feats).ffill().bfill().to_numpy()

        preds, acts, mae = [], [], []
        for t in range(len(sdf) - 33):
            d = sdf.date.iloc[t + 33]
            if not (2025 <= d.year <= 2026):
                continue
            x = torch.from_numpy(feats[t:t + 30]).float().unsqueeze(0)
            with torch.no_grad():
                y_hat = model(x).numpy().ravel()
            y_hat_abs = y_hat * d_s + d_m          # de-normalise
            y_true = daily_to_6hourly_target(dis[t + 30: t + 33])
            # persistence baseline for the same window
            pers = daily_to_6hourly_target(
                np.array([dis[t + 29]] * 3, dtype=np.float32))
            mae.append((np.abs(y_hat_abs.max() - y_true.max()),
                        np.abs(pers.max() - y_true.max())))
            preds.append(y_hat_abs.max() >= danger)
            acts.append(y_true.max() >= danger)
        if mae:
            mae_arr = np.array(mae)
            rows.append({
                "station": st, "danger_level_m3s": round(danger, 1),
                "peak_MAE_m3s": round(float(mae_arr[:, 0].mean()), 1),
                "persistence_peak_MAE_m3s": round(float(mae_arr[:, 1].mean()), 1),
                **csi_farah(np.array(acts, bool), np.array(preds, bool)),
            })
    return rows


# --------------------------------------------------------------------------- #
# main
# --------------------------------------------------------------------------- #
def main(epochs: int = 60) -> None:
    RUNS.mkdir(exist_ok=True)
    df = pd.read_parquet(CLEAN)
    stations = sorted(df.station.unique())
    print(f"stations: {stations}")

    x, y, s, d = build_windows(df, stations)
    d = pd.DatetimeIndex(d)                      # pandas .dt API on masks below
    print(f"windows: {x.shape[0]}, x {x.shape}, y {y.shape}")

    val_mask = np.asarray(d.year == 2024)
    test_mask = np.asarray(d.year >= 2025)
    train_mask = ~(val_mask | test_mask)

    ds_tr = FloodForecastDataset({"x": x[train_mask], "y": y[train_mask],
                                   "s": s[train_mask]}, {})
    ds_va = FloodForecastDataset({"x": x[val_mask], "y": y[val_mask],
                                  "s": s[val_mask]}, {})
    print(f"train {len(ds_tr)} · val {len(ds_va)} · test {int(test_mask.sum())}")

    loader = torch.utils.data.DataLoader(
        torch.utils.data.TensorDataset(
            torch.from_numpy(x[train_mask]).float(),
            torch.from_numpy(y[train_mask]).float(),
        ), batch_size=512, shuffle=True)
    val_loader = torch.utils.data.DataLoader(
        torch.utils.data.TensorDataset(
            torch.from_numpy(x[val_mask]).float(),
            torch.from_numpy(y[val_mask]).float(),
        ), batch_size=512)

    torch.manual_seed(42)
    model = FloodLSTM()
    train(model, loader, epochs, val=val_loader)

    # ---- evaluate on the 2025-2026 hold-out -------------------------------- #
    rows = evaluate(model, df, stations, dates_test=None)
    out = RUNS / "forecast_metrics.json"
    out.write_text(json.dumps({
        "model": "FloodLSTM (2x64, lookback 30d, horizon 72h@6h)",
        "train_windows": int(len(ds_tr)),
        "test_windows": int(test_mask.sum()),
        "protocol": "chronological: train<=2023, val=2024, test=2025-26; "
                    "per-station norm stats from train only",
        "stations": rows,
        "trained_at": pd.Timestamp.now().isoformat(),
    }, indent=2))
    print("\n" + out.read_text(encoding="utf-8"))

    ckpt = RUNS / "forecast_lstm.pt"
    torch.save(model.state_dict(), ckpt)
    print(f"checkpoint → {ckpt}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=60)
    main(**{"epochs": ap.parse_args().epochs})
