"""Train the encoder-decoder LSTM for 72h river discharge forecasting.

Run:  PYTHONPATH=src python3 -m varumitra.models.train_forecast \
          --config configs/dhemaji.yaml

Outputs (from the real run):
  models_registry/forecast/checkpoint.pt    state + normalization stats
  results/forecast_metrics.json              MAE/RMSE + CSI/POD/FAR per horizon
  figures/fig_forecast.png                  observed vs 72h-ahead forecast
  figures/fig_training_curves.png           train/val loss curves
"""

from __future__ import annotations

import argparse
import json

import numpy as np
import torch
from torch.utils.data import DataLoader

from ..config import load_config as _load_config
from .datasets import HydroSequenceDataset
from .lstm_forecast import ForecastLSTM
from .metrics import csi_pod_far, regression

SEED = 42


def _denorm_discharge(norm_vals, stats):
    log_vals = norm_vals * stats["d_std"] + stats["d_mean"]
    return np.expm1(log_vals)


def _predict(model, loader, device):
    """Predictions + targets in normalized space, aligned per window."""
    model.eval()
    preds, obs = [], []
    with torch.no_grad():
        for x, y in loader:
            x = x.to(device)
            out = model(x)
            preds.append(out.cpu().numpy())
            obs.append(y.numpy())
    return np.concatenate(preds), np.concatenate(obs)


def _horizon_metrics(preds, obs, stats, threshold_m3s):
    """Metrics per horizon step (1/2/3 days ahead) on real m3/s values."""
    out = {}
    for h, hours in enumerate((24, 48, 72)):
        p = _denorm_discharge(preds[:, h], stats)
        o = _denorm_discharge(obs[:, h], stats)
        reg = regression(o, p)
        events = csi_pod_far(o > threshold_m3s, p > threshold_m3s)
        out[f"h{hours}h"] = {"mae_m3s": round(reg["mae"], 2),
                             "rmse_m3s": round(reg["rmse"], 2),
                             "bias_m3s": round(reg["bias"], 2),
                             "csi": round(events["csi"], 4),
                             "pod": round(events["pod"], 4),
                             "far": round(events["far"], 4)}
    return out


def run(cfg, epochs: int = 60, batch: int = 64, lr: float = 2e-3) -> dict:
    torch.manual_seed(SEED)
    np.random.seed(SEED)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    merged = cfg.paths.clean / "hydro" / "merged_daily.csv"
    train_ds = HydroSequenceDataset(merged, "train")
    val_ds = HydroSequenceDataset(merged, "val", stats=train_ds.stats)
    test_ds = HydroSequenceDataset(merged, "test", stats=train_ds.stats)
    train_loader = DataLoader(train_ds, batch_size=batch, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=batch)
    test_loader = DataLoader(test_ds, batch_size=batch)

    # flood warning threshold: 90th percentile of observed (real) discharge
    train_disc = np.expm1(train_ds.discharge)
    threshold = float(np.percentile(train_disc, 90))
    model = ForecastLSTM().to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    lossf = torch.nn.MSELoss()
    print(f"train windows={len(train_ds)} val={len(val_ds)} test={len(test_ds)} "
          f"flood threshold(Q90)={threshold:.1f} m3/s device={device.type}")

    history = {"train_loss": [], "val_loss": []}
    best_val, best_state = float("inf"), None
    for epoch in range(epochs):
        model.train()
        losses = []
        for x, y in train_loader:
            x, y = x.to(device), y.to(device)
            pred = model(x, y_teacher=y, teacher_ratio=0.5)
            loss = lossf(pred, y)
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            losses.append(loss.item())
        model.eval()
        with torch.no_grad():
            vpred, vobs = _predict(model, val_loader, device)
            val_loss = float(((vpred - vobs) ** 2).mean())
        history["train_loss"].append(round(float(np.mean(losses)), 5))
        history["val_loss"].append(round(val_loss, 5))
        sched.step()
        marker = ""
        if val_loss < best_val:
            best_val, marker = val_loss, " *"
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        if (epoch + 1) % 5 == 0 or epoch == 0:
            print(f"epoch {epoch + 1:02d}/{epochs}  loss={np.mean(losses):.4f}  "
                  f"val_loss={val_loss:.4f}{marker}")
    if best_state:
        model.load_state_dict(best_state)

    preds, obs = _predict(model, test_loader, device)
    horizons = _horizon_metrics(preds, obs, train_ds.stats, threshold)
    reg72 = horizons["h72h"]

    registry = cfg.paths.registry / "forecast"
    registry.mkdir(parents=True, exist_ok=True)
    torch.save({"state_dict": model.state_dict(), "stats": train_ds.stats,
                "seq_len": HydroSequenceDataset.SEQ_LEN,
                "horizon": HydroSequenceDataset.HORIZON, "seed": SEED},
               registry / "checkpoint.pt")
    metrics = {
        "task": "discharge_forecast_72h",
        "model": "encoder_decoder_lstm",
        "data": "NASA POWER rainfall + GloFAS discharge, Dhemaji 2015-2025 (daily, real)",
        "train/val/test_windows": [len(train_ds), len(val_ds), len(test_ds)],
        "epochs": epochs, "device": device.type,
        "flood_threshold_m3s": round(threshold, 2),
        "horizons": horizons,
        "csi_72h": reg72["csi"], "pod_72h": reg72["pod"], "far_72h": reg72["far"],
        "mae_72h_m3s": reg72["mae_m3s"], "rmse_72h_m3s": reg72["rmse_m3s"],
        "history": history,
    }
    cfg.paths.results.mkdir(parents=True, exist_ok=True)
    (cfg.paths.results / "forecast_metrics.json").write_text(json.dumps(metrics, indent=2))
    print(f"TEST 72h: MAE={reg72['mae_m3s']:.2f} m3/s  CSI={reg72['csi']:.3f}  "
          f"POD={reg72['pod']:.3f}  FAR={reg72['far']:.3f}  -> results/forecast_metrics.json")

    _make_figures(cfg, model, test_ds, test_loader, device, train_ds.stats,
                  threshold, history)
    return metrics


def _make_figures(cfg, model, test_ds, test_loader, device, stats, threshold, history):
    """Forecast + training-curve figures (English labels, 300 dpi)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fm = plt.rcParams.copy()
    plt.rcParams["font.family"] = "DejaVu Sans"

    preds, obs = _predict(model, test_loader, device)
    p72 = _denorm_discharge(preds[:, 2], stats)
    o72 = _denorm_discharge(obs[:, 2], stats)
    n = len(p72)

    fig, ax = plt.subplots(figsize=(11, 4.2), constrained_layout=True)
    idx = np.arange(n)
    ax.plot(idx, o72, lw=1.0, color="#243447", label="observed discharge")
    ax.plot(idx, p72, lw=1.0, color="#2885b4", ls="--", label="72h-ahead forecast")
    ax.axhline(threshold, color="#C6866A", lw=1.2, ls=":",
               label=f"flood threshold Q90 = {threshold:.0f} m3/s")
    ax.fill_between(idx, threshold, o72, where=o72 > threshold,
                    color="#C6866A", alpha=0.25, linewidth=0)
    ax.set_xlabel(f"test days (last {n} windows, chronological)")
    ax.set_ylabel("river discharge (m3/s)")
    ax.set_title("VaruMitra 72-hour discharge forecast - held-out test, Dhemaji")
    ax.legend(loc="upper left", frameon=False, fontsize=9)
    ax.spines[["top", "right"]].set_visible(False)
    cfg.paths.figures.mkdir(parents=True, exist_ok=True)
    fig.savefig(cfg.paths.figures / "fig_forecast.png", dpi=300)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(7, 3.6), constrained_layout=True)
    ep = np.arange(1, len(history["train_loss"]) + 1)
    ax.plot(ep, history["train_loss"], color="#243447", lw=1.4, label="train MSE")
    ax.plot(ep, history["val_loss"], color="#2885b4", lw=1.4, ls="--", label="val MSE")
    ax.set_xlabel("epoch")
    ax.set_ylabel("loss (normalized space)")
    ax.set_yscale("log")
    ax.set_title("Forecast LSTM training curves")
    ax.legend(loc="upper right", frameon=False, fontsize=9)
    ax.spines[["top", "right"]].set_visible(False)
    fig.savefig(cfg.paths.figures / "fig_training_curves.png", dpi=300)
    plt.close(fig)
    plt.rcParams.update(fm)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(prog="varumitra-train-forecast")
    parser.add_argument("--config", default=None)
    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument("--batch", type=int, default=64)
    parser.add_argument("--lr", type=float, default=2e-3)
    args = parser.parse_args(argv)
    cfg = _load_config(args.config)
    run(cfg, epochs=args.epochs, batch=args.batch, lr=args.lr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
