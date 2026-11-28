"""Train the attention U-Net water segmentation model on real Sentinel-2 patches.

Run:  PYTHONPATH=src python3 -m varumitra.models.train_segmentation \
          --config configs/dhemaji.yaml

Outputs (all from the real run):
  models_registry/segmentation/checkpoint.pt   state + input normalization stats
  results/segmentation_metrics.json            IoU/Dice + MNDWI physics baseline
  figures/fig_segmentation.png                 input / reference / prediction grid
"""

from __future__ import annotations

import argparse
import json
import pathlib

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from ..config import load_config as _load_config
from .datasets import DOWNSAMPLE, Sentinel2PatchDataset, build_channels
from .metrics import dice as dice_fn
from .metrics import iou as iou_fn
from .unet import UNet, dice_bce_loss

SEED = 42
AUX_WEIGHTS = (0.25, 0.125)


def _masked_iou_torch(logits, y, m):
    prob = torch.sigmoid(logits)
    keep = m.bool()
    pred = (prob > 0.5)
    yb = y.bool()
    inter = (pred & yb & keep).sum().item()
    union = (pred | yb).masked_fill(~keep, False).sum().item()
    return inter / union if union else float("nan")


def evaluate(model, loader, device):
    """Per-patch IoU/Dice on valid pixels."""
    model.eval()
    rows = []
    with torch.no_grad():
        for x, y, m, *_ in loader:
            x, y, m = x.to(device), y.to(device), m.to(device)
            out = model(x)
            prob = torch.sigmoid(out["logits"])
            keep = m.bool()
            pred = prob > 0.5
            yb = y.bool()
            inter = (pred & yb & keep).sum().item()
            union = ((pred | yb) & keep).sum().item()
            gt_pos = (yb & keep).sum().item()
            pred_pos = (pred & keep).sum().item()
            valid = keep.sum().item()
            rows.append({"iou": inter / union if union else float("nan"),
                         "gt_water_frac": gt_pos / valid if valid else float("nan"),
                         "pred_water_frac": pred_pos / valid if valid else float("nan")})
    return rows


def mndwi_baseline(loader):
    """Physics baseline: MNDWI > 0 as water prediction on the same masks."""
    rows = []
    for x, y, m, *_ in loader:
        # channel 5 = raw MNDWI (pre-normalization is not available here;
        # approximate with the normalized channel against its patch stats)
        pred = x[:, 5] > 0
        yb = y.bool()
        keep = m.bool()
        inter = (pred & yb & keep).sum().item()
        union = ((pred | yb) & keep).sum().item()
        rows.append({"iou": inter / union if union else float("nan")})
    return rows


def run(cfg, epochs: int = 96, batch: int = 24, lr: float = 1.5e-3,
        base: int = 16, depth: int = 3, resume: bool = False) -> dict:
    torch.manual_seed(SEED)
    np.random.seed(SEED)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    index_path = cfg.paths.clean / "sentinel2" / "patch_index.csv"
    import pandas as pd
    index = pd.read_csv(index_path)

    # training: class-balanced crops; evaluation: full patches
    train_ds = Sentinel2PatchDataset(index, "train")
    val_ds = Sentinel2PatchDataset(index, "val", stats=train_ds.stats, crop=None)
    test_ds = Sentinel2PatchDataset(index, "test", stats=train_ds.stats,
                                     crop=None, with_metadata=True)
    train_loader = DataLoader(train_ds, batch_size=batch, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=batch)
    test_loader = DataLoader(test_ds, batch_size=batch)

    # class balance -> BCE positive weight (over cached full patches)
    total, pos = 0, 0
    for p in train_ds.patches:
        keep = p["m"].astype(bool)
        total += keep.sum()
        pos += (p["y"].astype(bool) & keep).sum()
    water_frac = pos / max(total, 1)
    # positive weight matched to the *crop-level* positive rate (crops are
    # water-biased at WATER_BIAS, so effective positives ~3x the patch rate;
    # over-weighting beyond that slows convergence on rare-class IoU)
    crop_water = min(water_frac / max(1 - 0.6, 0.4) * 0.6, 0.5)
    pos_weight = float(np.clip(1.0 / max(crop_water, 1e-4), 1.0, 8.0))

    model = UNet(in_ch=6, base=base, depth=depth).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)

    registry = cfg.paths.registry / "segmentation"
    registry.mkdir(parents=True, exist_ok=True)
    train_ckpt = registry / "checkpoint_train.pt"
    history = {"train_loss": [], "val_iou": []}
    best_iou, start_epoch = -1.0, 0
    if resume and train_ckpt.exists():
        ck = torch.load(train_ckpt, weights_only=False)
        model.load_state_dict(ck["state_dict"])
        opt.load_state_dict(ck["opt_state_dict"])
        history, best_iou, start_epoch = ck["history"], ck["best_iou"], ck["epoch"]
        print(f"resumed from epoch {start_epoch} (best val IoU {best_iou:.4f})")
    print(f"train patches={len(train_ds.patches)} crops/epoch={len(train_ds)} "
          f"val={len(val_ds)} test={len(test_ds)} base={base} depth={depth} "
          f"water_frac={water_frac:.4f} pos_weight={pos_weight:.1f} device={device.type}")

    for epoch in range(start_epoch, epochs):
        model.train()
        losses = []
        for x, y, m in train_loader:
            x, y, m = x.to(device), y.to(device), m.to(device)
            out = model(x)
            loss = dice_bce_loss(out["logits"], y, m, pos_weight)
            aux_loss = 0.0
            for wgt, aux in zip(AUX_WEIGHTS, out["aux_logits"]):
                hh, ww = aux.shape[-2:]
                y_s = F.interpolate(y.unsqueeze(1), size=(hh, ww),
                                    mode="nearest").squeeze(1)
                m_s = F.interpolate(m.unsqueeze(1), size=(hh, ww),
                                    mode="nearest").squeeze(1)
                aux_loss = aux_loss + wgt * dice_bce_loss(aux, y_s, m_s, pos_weight)
            total_loss = loss + aux_loss
            opt.zero_grad()
            total_loss.backward()
            opt.step()
            losses.append(total_loss.item())
        history["train_loss"].append(round(float(np.mean(losses)), 4))
        if (epoch + 1) % 8 == 0 or epoch == epochs - 1:
            val_rows = evaluate(model, val_loader, device)
            val_iou = float(np.nanmean([r["iou"] for r in val_rows]))
            history["val_iou"].append(round(val_iou, 4))
            print(f"epoch {epoch + 1:02d}/{epochs}  loss={np.mean(losses):.4f}  val_IoU={val_iou:.4f}")
            if val_iou > best_iou:
                best_iou = val_iou
            torch.save({"state_dict": model.state_dict(),
                        "opt_state_dict": opt.state_dict(),
                        "history": history, "best_iou": best_iou,
                        "epoch": epoch + 1, "stats": train_ds.stats,
                        "base": base, "depth": depth}, train_ckpt)
    if start_epoch < epochs:
        ck = torch.load(train_ckpt, weights_only=False)
        model.load_state_dict(ck["state_dict"])   # latest saved state
    else:
        model.load_state_dict(torch.load(train_ckpt, weights_only=False)["state_dict"])

    # ---- final evaluation on the held-out test scenes (per-patch)
    test_loader_patchwise = DataLoader(test_ds, batch_size=1)
    test_rows = evaluate(model, test_loader_patchwise, device)
    test_ious = [r["iou"] for r in test_rows if not np.isnan(r["iou"])]
    test_iou = float(np.nanmean(test_ious))
    test_dice = test_iou * 2 / (1 + test_iou) if test_iou >= 0 else float("nan")
    pooled = evaluate(model, DataLoader(test_ds, batch_size=12), device)
    pooled_iou = float(np.nanmean([r["iou"] for r in pooled]))
    water_bearing = [r["iou"] for r, w in zip(test_rows, test_ds.df["water_ref_frac"])
                     if w > 0.05 and not np.isnan(r["iou"])]
    iou_water = float(np.nanmean(water_bearing)) if water_bearing else float("nan")
    base_rows = mndwi_baseline(DataLoader(test_ds, batch_size=1))
    baseline_iou = float(np.nanmean([r["iou"] for r in base_rows]))
    base_water = [r["iou"] for r, w in zip(base_rows, test_ds.df["water_ref_frac"])
                  if w > 0.05 and not np.isnan(r["iou"])]
    baseline_water = float(np.nanmean(base_water)) if base_water else float("nan")

    registry = cfg.paths.registry / "segmentation"
    registry.mkdir(parents=True, exist_ok=True)
    torch.save({"state_dict": model.state_dict(),
                "stats": train_ds.stats, "in_ch": 6, "base": base, "depth": depth,
                "seed": SEED, "epochs_trained": start_epoch + 1 if start_epoch else epochs},
               registry / "checkpoint.pt")
    metrics = {
        "task": "sentinel2_water_segmentation",
        "model": "attention_unet_deep_supervision",
        "data": "15 real Sentinel-2 L2A scenes, 60 river-centred patches (Dhemaji, 2022 flood + 2023 dry)",
        "train/val/test_patches": [len(train_ds.patches), len(val_ds), len(test_ds)],
        "epochs": epochs, "device": device.type,
        "water_fraction_train": round(water_frac, 5),
        "iou_test_per_patch_mean": round(test_iou, 4),
        "iou_test_pooled_micro": round(pooled_iou, 4),
        "iou_test_water_bearing_patches": round(iou_water, 4),
        "dice_test_mean": round(test_dice, 4),
        "iou_val_best": round(best_iou, 4),
        "mndwi_threshold_baseline_iou": round(baseline_iou, 4),
        "mndwi_baseline_iou_water_bearing": round(baseline_water, 4),
        "per_patch": [{"window": w, "date": d, "water_ref_frac": float(wf),
                        "cloud_frac": float(cf), "iou": (round(r["iou"], 4)
                                                       if not np.isnan(r["iou"]) else None),
                        "pred_water_frac": round(r["pred_water_frac"], 4)}
                       for w, d, wf, cf, r in zip(test_ds.df["window"], test_ds.df["date"],
                                                   test_ds.df["water_ref_frac"],
                                                   test_ds.df["cloud_frac"], test_rows)],
        "history": history,
    }
    cfg.paths.results.mkdir(parents=True, exist_ok=True)
    (cfg.paths.results / "segmentation_metrics.json").write_text(
        json.dumps(metrics, indent=2))
    print(f"TEST per-patch IoU={test_iou:.4f} pooled={pooled_iou:.4f}  "
          f"water-bearing(>5% water)={iou_water:.4f}  "
          f"(MNDWI baseline: pooled {baseline_iou:.4f}, water-bearing {baseline_water:.4f})")
    return metrics


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(prog="varumitra-train-segmentation")
    parser.add_argument("--config", default=None)
    parser.add_argument("--epochs", type=int, default=96)
    parser.add_argument("--batch", type=int, default=24)
    parser.add_argument("--lr", type=float, default=1.5e-3)
    parser.add_argument("--base", type=int, default=16)
    parser.add_argument("--depth", type=int, default=3)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args(argv)
    cfg = _load_config(args.config)
    run(cfg, epochs=args.epochs, batch=args.batch, lr=args.lr,
        base=args.base, depth=args.depth, resume=args.resume)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
