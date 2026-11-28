"""vm.segmentation.train — training loop for the flood U-Net.

Practices aligned with modern segmentation stacks:
  * cosine annealing LR schedule with warmup
  * best-checkpoint selection on validation IoU (never train loss)
  * gradient clipping (norm 1.0)
  * mixed precision when CUDA is available (config.seg.amp)
  * deterministic seeds; epoch metrics logged as JSON for the eval harness

Usage (demo basin):
    python -m vm.segmentation.train --epochs 12 --out ml_data/checkpoints
"""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from vm.config import CONFIG, ML_DATA
from vm.segmentation.dataset import DemoTileDataset
from vm.segmentation.model import BCEDiceLoss, FloodUNet, iou_score, precision_recall


def warmup_cosine(step: int, total: int, warmup: int = 40, base: float = 1.0) -> float:
    if step < warmup:
        return step / max(1, warmup)
    t = (step - warmup) / max(1, total - warmup)
    return 0.5 * (1 + math.cos(math.pi * min(t, 1.0))) * base


def train(epochs: int | None = None, out_dir: Path | None = None,
          n_train: int = 900, n_val: int = 220, base: int | None = None,
          batch: int | None = None, log: print = print) -> dict:
    cfg = CONFIG.seg
    epochs = epochs or cfg.epochs
    if base is not None:
        cfg.base = base
    if batch is not None:
        cfg.batch = batch
    out_dir = out_dir or (ML_DATA / "checkpoints")
    out_dir.mkdir(parents=True, exist_ok=True)

    torch.manual_seed(7)
    np.random.seed(7)

    train_ds = DemoTileDataset(n_train, seed0=1000, augment=True)
    val_ds = DemoTileDataset(n_val, seed0=90000, augment=False)
    train_dl = DataLoader(train_ds, batch_size=cfg.batch, shuffle=True, num_workers=0)
    val_dl = DataLoader(val_ds, batch_size=cfg.batch, shuffle=False, num_workers=0)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = FloodUNet(cfg.in_channels, cfg.base).to(device)
    n_params = sum(p.numel() for p in model.parameters()) / 1e6
    log(f"[seg] device={device} params={n_params:.2f}M train={n_train} val={n_val}")

    loss_fn = BCEDiceLoss()
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=1e-4)
    steps_per_epoch = len(train_dl)
    total_steps = steps_per_epoch * epochs

    amp_ctx = torch.autocast("cuda") if (device == "cuda" and cfg.amp) else None
    scaler = torch.amp.GradScaler("cuda") if (device == "cuda" and cfg.amp) else None

    best_iou, best_state, history = -1.0, None, []
    step = 0
    for epoch in range(1, epochs + 1):
        t0 = time.time()
        model.train()
        running = 0.0
        for x, y in train_dl:
            x, y = x.to(device), y.to(device)
            lr = cfg.lr * warmup_cosine(step, total_steps)
            for g in opt.param_groups:
                g["lr"] = lr
            opt.zero_grad()
            if amp_ctx is not None:
                with amp_ctx:
                    prob, aux = model(x)
                    loss = loss_fn(prob, y, aux, y)
                if scaler is not None:
                    scaler.scale(loss).backward()
                    scaler.unscale_(opt)
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    scaler.step(opt)
                    scaler.update()
            else:
                prob, aux = model(x)
                loss = loss_fn(prob, y, aux, y)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
            running += loss.item()
            step += 1

        # ---- validation IoU
        model.eval()
        ious, ious_10, prec, rec = [], [], [], []
        with torch.no_grad():
            for x, y in val_dl:
                x, y = x.to(device), y.to(device)
                prob, _ = model(x)
                if cfg.tta_flip:  # horizontal flip TTA
                    prob_f, _ = model(torch.flip(x, [-1]))
                    prob = 0.5 * (prob + torch.flip(prob_f, [-1]))
                ious.append(iou_score(prob, y))
                p, r = precision_recall(prob, y)
                prec.append(p)
                rec.append(r)
        v_iou = float(np.mean(ious))
        running_prec = float(np.mean(prec))
        running_rec = float(np.mean(rec))
        epoch_log = {
            "epoch": epoch, "train_loss": round(running / max(1, steps_per_epoch), 4),
            "val_iou": round(v_iou, 4), "precision": round(running_prec, 4),
            "recall": round(running_rec, 4), "lr": round(lr, 5),
            "seconds": round(time.time() - t0, 1),
        }
        history.append(epoch_log)
        log(f"[seg] epoch {epoch:02d}/{epochs} loss={epoch_log['train_loss']:.4f} "
            f"IoU={v_iou:.4f} P={running_prec:.3f} R={running_rec:.3f} ({epoch_log['seconds']}s)")
        if v_iou > best_iou:
            best_iou = v_iou
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    torch.save(best_state, out_dir / "flood_unet.pt")
    metrics = {
        "model": "FloodUNet",
        "params_m": round(n_params, 3),
        "base": cfg.base,
        "in_channels": cfg.in_channels,
        "val_iou": round(best_iou, 4),
        "precision": round(running_prec, 4),
        "recall": round(running_rec, 4),
        "epochs": epochs, "n_train": n_train, "n_val": n_val,
        "threshold": cfg.threshold, "tta_flip": cfg.tta_flip,
        "data": "synthetic demo basin (see ARCHITECTURE.md for real-data path)",
        "history": history,
    }
    (out_dir / "seg_metrics.json").write_text(json.dumps(metrics, indent=2))
    log(f"[seg] saved {out_dir / 'flood_unet.pt'} | best IoU={best_iou:.4f}")
    return metrics


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=None)
    ap.add_argument("--out", type=str, default=None)
    ap.add_argument("--n-train", type=int, default=900)
    ap.add_argument("--n-val", type=int, default=220)
    ap.add_argument("--base", type=int, default=None)
    ap.add_argument("--batch", type=int, default=None)
    args = ap.parse_args()
    train(epochs=args.epochs, out_dir=Path(args.out) if args.out else None,
          n_train=args.n_train, n_val=args.n_val, base=args.base, batch=args.batch)
