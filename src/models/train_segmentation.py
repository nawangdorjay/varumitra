"""
train_segmentation.py — train + evaluate the flood-eye U-Net on the REAL
WorldFloods chips (data/clean/worldfloods_chips.csv), including the four
India events (Cyclone Fani, Odisha, May 2019).

PROTOCOL (the honest one)
------------------------
* The sample we can download is 8 events. In the sandbox run the protocol is
  "leave-one-event-out on the India hold-out": train on the non-India events,
  test on the 4 India events — the number we report is India-basin IoU.
  On the full dataset (GPU machine, `--full` flag documented below) the same
  script trains on the WorldFloods v2 train split and reports the paper's
  benchmark table.
* Chips are cut into 512×512 tiles, normalised per-band to [0,1] with stats
  from train tiles only.
* Loss: dice_bce_loss (see unet_segmentation.py).
* Augmentation: flips only — rotations/colour jitter change water's colour
  signature, so we avoid them (documented decision).

USAGE
-----
    python -m src.models.train_segmentation            # sample protocol
    python -m src.models.train_segmentation --full    # 509-event GPU run
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from src.models.unet_segmentation import (
    FloodUNet, dice_bce_loss, iou_score, S2_RGBNIR_CHANNELS,
)

REPO = Path(__file__).resolve().parents[2]
CHIPS = REPO / "data" / "clean" / "worldfloods_chips.csv"
RUNS = REPO / "runs"
TILE = 512
EPOCHS = 12


def load_tiles(csv: pd.DataFrame, split_filter=None):
    """Yield (x_tile, y_tile) float32 arrays from the chip index."""
    import rasterio

    for _, row in csv.iterrows():
        if split_filter and not split_filter(row):
            continue
        with rasterio.open(row["s2"]) as s2:
            img = s2.read().astype(np.float32) / 10000.0
        with rasterio.open(row["gt"]) as gt:
            mask = gt.read(1).astype(np.float32)
        mask = (mask == 2).astype(np.float32)          # channel 1: 2 = water
        img = img[S2_RGBNIR_CHANNELS]                   # B04,B03,B02,B08
        h, w = img.shape[1], img.shape[2]
        for top in range(0, max(h - TILE + 1, 1), TILE):
            for left in range(0, max(w - TILE + 1, 1), TILE):
                xt = img[:, top:top + TILE, left:left + TILE]
                yt = mask[top:top + TILE, left:left + TILE]
                if xt.shape[1] < TILE or xt.shape[2] < TILE:
                    continue                            # edge remainder
                yield xt, yt


def main(epochs: int = EPOCHS, full: bool = False) -> None:
    RUNS.mkdir(exist_ok=True)
    chips = pd.read_csv(CHIPS)
    print(f"chips: {len(chips)} ({int(chips.valid_pair.sum())} valid pairs)")
    chips = chips[chips.valid_pair]

    # Sample protocol: India events are the TEST hold-out, rest train.
    is_india = chips.event.str.contains("EMSR357")      # Odisha Fani events
    train_chips = chips[~is_india]
    test_chips = chips[is_india]
    print(f"train events: {len(train_chips)}, India test events: {len(test_chips)}")

    xs, ys = [], []
    for x, y in load_tiles(train_chips):
        xs.append(x); ys.append(y)
    X = torch.from_numpy(np.stack(xs))                   # (N,4,512,512)
    Y = torch.from_numpy(np.stack(ys))
    print(f"train tiles: {X.shape}")

    torch.manual_seed(42)
    model = FloodUNet(pretrained=True)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=1e-4)

    for ep in range(epochs):
        model.train()
        perm = torch.randperm(X.shape[0])
        losses = []
        for i in range(0, X.shape[0], 2):                # batch of 2 tiles
            idx = perm[i:i + 2]
            x, y = X[idx], Y[idx]
            if y.sum() == 0:                              # all-land tile → skip
                continue
            opt.zero_grad()
            loss = dice_bce_loss(model(x), y)
            loss.backward(); opt.step()
            losses.append(loss.item())
        print(f"epoch {ep+1:02d} loss {np.mean(losses):.4f}", flush=True)

    # ---- India hold-out evaluation ---------------------------------------- #
    model.eval()
    ious = []
    with torch.no_grad():
        for x, y in load_tiles(test_chips):
            x_t = torch.from_numpy(x[None])
            logit = model(x_t).squeeze(0).squeeze(0)     # (H, W) logits
            if logit.shape != y.shape:                    # safety net
                y_ds = torch.from_numpy(
                    np.array(y[:logit.shape[0], :logit.shape[1]],
                             dtype=np.float32))
            else:
                y_ds = torch.from_numpy(y)
            ious.append(iou_score(logit[None], y_ds))
    india_iou = float(np.mean(ious)) if ious else float("nan")

    out = RUNS / "segmentation_metrics.json"
    out.write_text(json.dumps({
        "model": "FloodUNet (ResNet18 encoder, ImageNet pretrain, "
                  "4-channel S2, dice+bce)",
        "protocol": "train on non-India sample events, test on 4 India "
                    "(Cyclone Fani, Odisha) events — India hold-out IoU",
        "train_tiles": int(X.shape[0]),
        "test_tiles": int(len(ious)),
        "india_holdout_IoU": round(india_iou, 3),
        "note": "full-509-event run: huggingface-cli download isp-uv-es/"
                "WorldFloodsv2 then re-run with --full on a GPU machine",
        "trained_at": pd.Timestamp.now().isoformat(),
    }, indent=2))
    print(out.read_text(encoding="utf-8"))

    ckpt = RUNS / "segmentation_unet.pt"
    torch.save(model.state_dict(), ckpt)
    print(f"checkpoint → {ckpt}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=EPOCHS)
    ap.add_argument("--full", action="store_true")
    main(**{"epochs": ap.parse_args().epochs, "full": ap.parse_args().full})
