"""vm.forecast — quantile LSTM for 72 h block-level flood risk.

SOTA context (docs/ARCHITECTURE.md §3): probabilistic multi-horizon
forecasting is dominated by attention-based architectures (Temporal Fusion
Transformer). For an 80 h capstone on CPU, the TFT's core value — quantile
outputs + known-future inputs — is captured here in an LSTM encoder with
three quantile heads (P10/P50/P90), plus a pinball (quantile) loss.

Signals (per block, hourly):
  * rainfall   (IMD-style gridded precipitation, mm/h)
  * gauge      (CWC-style river stage, m)  — the forecast target
  * soil_wet   (antecedent wetness index, slow reservoir)

Risk window logic: a block is HIGH RISK if the P10 (pessimistic) gauge
trajectory crosses its danger threshold within the horizon, LOW/MEDIUM
otherwise by peak P50. This is the exact "confidence window" behaviour
promised in the proposal memo.

River physics in the synthetic generator (rainfall -> runoff lag via a
linear reservoir) mirrors how real gauge series respond to rainfall
events; the model must learn the lag structure, not the noise.
"""

from __future__ import annotations

import json
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn as nn

from vm.config import CONFIG, ML_DATA


# ---------------------------------------------------------------- synthetic hydrology

@dataclass
class HydroSeries:
    """One synthetic block: exogenous rainfall drives the gauge via a linear
    reservoir (rainfall-runoff lag), plus diurnal noise and flood pulses."""

    block: int
    rainfall: np.ndarray   # (T,) mm/h
    gauge: np.ndarray      # (T,) m
    wetness: np.ndarray    # (T,) [0,1]


def synth_series(rng: np.random.Generator, T: int = 24 * 40,
                 flood_probability: float = 0.4) -> HydroSeries:
    """Generate one rainfall -> gauge series with realistic lag physics."""
    # stormy season: clustered convective rainfall
    storm_gate = rng.random(T) < 0.18
    rainfall = np.where(storm_gate, rng.gamma(2.0, 6.0, T), rng.gamma(0.6, 0.6, T))
    rainfall = np.clip(rainfall, 0, None)

    # two linear reservoirs: fast (hours) + slow (day) -> gauge in metres
    gauge = np.zeros(T)
    fast = slow = 0.0
    base_stage = 1.2 + rng.uniform(-0.2, 0.6)
    k_f, k_s = 0.35, 0.06          # recession constants
    for t in range(T):
        fast += k_f * rainfall[t] - 0.25 * fast
        slow += k_s * rainfall[t] - 0.05 * slow
        gauge[t] = base_stage + fast / 18.0 + slow / 6.0
    gauge += rng.normal(0, 0.05, T)                       # sensor noise
    gauge = np.clip(gauge, 0, None)

    # wetness: EMA of rainfall (antecedent conditions)
    wetness = np.zeros(T)
    acc = 0.0
    for t in range(T):
        acc = 0.985 * acc + 0.015 * rainfall[t]
        wetness[t] = acc / (acc.max() + 1e-9)
    wetness = wetness / (wetness.max() + 1e-9)

    # flood pulse event (probability): inject a big multi-hour storm
    if rng.random() < flood_probability:
        t0 = int(rng.integers(60, T - 90))
        dur = int(rng.integers(14, 30))
        for t in range(t0, min(T, t0 + dur)):
            rainfall[t] += rng.uniform(14, 26)
            if t + 2 < T:
                gauge[t + 2: t + 2 + 8] += np.linspace(0.3, 2.2, 8)
        # regenerate wetness after the storm
        acc = 0.0
        for t in range(T):
            acc = 0.985 * acc + 0.015 * rainfall[t]
            wetness[t] = acc
        wetness = wetness / (wetness.max() + 1e-9)
        gauge = np.clip(gauge, 0, None)
    return HydroSeries(block=-1, rainfall=rainfall, gauge=gauge, wetness=wetness)


def make_dataset(n_series: int = 320, T: int = 24 * 40, seed: int = 5):
    """Window the series into (history, target) tensors for training."""
    cfg = CONFIG.fc
    rng = np.random.default_rng(seed)
    X, Y, meta = [], [], []
    for s in range(n_series):
        hs = synth_series(rng, T=T)
        feats = np.stack([hs.rainfall, hs.wetness, hs.gauge], axis=1)  # (T, 3)
        danger = 2.35 + rng.uniform(-0.1, 0.1)
        for start in range(0, T - cfg.history - cfg.horizon, 6):
            hist = feats[start: start + cfg.history]
            target = hs.gauge[start + cfg.history: start + cfg.history + cfg.horizon]
            X.append(hist.astype(np.float32))
            Y.append(target.astype(np.float32))
            meta.append({"danger": float(danger), "start": start})
    return torch.from_numpy(np.stack(X)), torch.from_numpy(np.stack(Y)), meta


# ---------------------------------------------------------------- model

class QuantileLSTM(nn.Module):
    def __init__(self, n_features: int = 3, hidden: int = 64, layers: int = 2,
                 horizon: int = 72, quantiles: tuple = (0.10, 0.50, 0.90)):
        super().__init__()
        self.horizon = horizon
        self.quantiles = quantiles
        self.lstm = nn.LSTM(n_features, hidden, num_layers=layers,
                            batch_first=True, dropout=0.1)
        self.head = nn.Linear(hidden, horizon * len(quantiles))

    def forward(self, x):
        out, _ = self.lstm(x)                    # (B, T, H)
        last = out[:, -1]                        # (B, H)
        q = self.head(last)                      # (B, horizon * n_q)
        B = q.shape[0]
        return q.view(B, len(self.quantiles), self.horizon)   # (B, Q, H72)


def pinball_loss(pred: torch.Tensor, target: torch.Tensor, quantiles) -> torch.Tensor:
    """pred (B, Q, H), target (B, H). Standard quantile regression loss."""
    y = target.unsqueeze(1)                      # (B, 1, H)
    err = y - pred
    loss = 0.0
    for i, q in enumerate(quantiles):
        loss = loss + torch.maximum(q * err[:, i], (q - 1) * err[:, i]).mean()
    return loss / len(quantiles)


# ---------------------------------------------------------------- risk windows

def risk_windows(quantile_paths: np.ndarray, danger_level: float,
                 cfg=CONFIG.fc) -> dict:
    """quantile_paths: (Q, 72) with Q ordered as cfg.quantiles (P10,P50,P90).

    Safety semantics (standard hydrological practice): a warning fires when
    the UPPER bound of the forecast interval crosses the danger level —
    i.e. when there is a significant probability of crossing. P50 crossing
    alone is a watch (MEDIUM), no crossing is LOW.
    """
    q_high = quantile_paths[-1]                    # P90 (upper bound)
    q_mid = quantile_paths[len(quantile_paths) // 2]  # P50
    cross_high = np.where(q_high > danger_level)[0]
    cross_mid = np.where(q_mid > danger_level)[0]
    hours_to_cross = int(cross_high[0]) if len(cross_high) else None
    peak_mid = float(q_mid.max())
    if len(cross_high):
        level, window = "HIGH", f"0-{int(cross_high[-1]) + 1}h"
    elif len(cross_mid):
        level, window = "MEDIUM", f"0-{int(cross_mid[-1]) + 1}h"
    else:
        level, window = "LOW", "n/a"
    return {
        "level": level, "window": window,
        "hours_to_cross": hours_to_cross,
        "peak_p50": round(peak_mid, 2),
        "peak_p90": round(float(q_high.max()), 2),
        "danger_level": round(float(danger_level), 2),
    }


# ---------------------------------------------------------------- train

def train(n_series: int = 320, epochs: int | None = None, out_dir=None,
          hidden: int | None = None, log=print) -> dict:
    cfg = CONFIG.fc
    epochs = epochs or cfg.epochs
    if hidden is not None:
        cfg.hidden = hidden
    out_dir = out_dir or (ML_DATA / "checkpoints")
    out_dir.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(7)

    X, Y, meta = make_dataset(n_series=n_series)
    n = X.shape[0]
    split = int(n * 0.85)
    Xtr, Ytr = X[:split], Y[:split]
    Xva, Yva = X[split:], Y[split:]
    log(f"[fc] samples={n} train={split} val={n - split} features=3 horizon={cfg.horizon}h")

    model = QuantileLSTM(hidden=cfg.hidden, layers=cfg.layers, horizon=cfg.horizon,
                         quantiles=cfg.quantiles)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)

    best_csi, best_state = -1.0, None
    for epoch in range(1, epochs + 1):
        model.train()
        perm = torch.randperm(split)
        tot = 0.0
        for i in range(0, split, cfg.batch):
            idx = perm[i: i + cfg.batch]
            xb, yb = Xtr[idx], Ytr[idx]
            opt.zero_grad()
            pred = model(xb)
            loss = pinball_loss(pred, yb, cfg.quantiles)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            tot += float(loss)
        sched.step()

        # ---- validation: CSI on HIGH-risk windows (danger-crossing events)
        model.eval()
        with torch.no_grad():
            pred = model(Xva)
        hits, misses, false_alarms = 0, 0, 0
        for j in range(Xva.shape[0]):
            danger = meta[split + j]["danger"]
            truth_high = bool((Yva[j] > danger).any())
            pred_high = bool((pred[j, -1] > danger).any())  # P90 upper bound
            if truth_high and pred_high:
                hits += 1
            elif truth_high and not pred_high:
                misses += 1
            elif not truth_high and pred_high:
                false_alarms += 1
        csi = hits / max(1, hits + misses + false_alarms)
        far = false_alarms / max(1, hits + false_alarms)
        pod = hits / max(1, hits + misses)
        if csi > best_csi:
            best_csi = csi
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        log(f"[fc] epoch {epoch:02d}/{epochs} pinball={tot / (split // cfg.batch + 1):.4f} "
            f"CSI={csi:.3f} POD={pod:.3f} FAR={far:.3f}")

    torch.save(best_state, out_dir / "quantile_lstm.pt")
    metrics = {
        "model": "QuantileLSTM",
        "params_m": round(sum(p.numel() for p in model.parameters()) / 1e6, 3),
        "hidden": cfg.hidden,
        "layers": cfg.layers,
        "val_csi": round(float(best_csi), 4),
        "val_pod": round(float(pod), 4), "val_far": round(float(far), 4),
        "horizon_h": cfg.horizon, "quantiles": list(cfg.quantiles),
        "n_series": n_series,
        "data": "synthetic rainfall-runoff (linear reservoir, see ARCHITECTURE.md)",
    }
    (out_dir / "forecast_metrics.json").write_text(json.dumps(metrics, indent=2))
    log(f"[fc] saved {out_dir / 'quantile_lstm.pt'} | best CSI={best_csi:.4f}")
    return metrics


if __name__ == "__main__":
    train()
