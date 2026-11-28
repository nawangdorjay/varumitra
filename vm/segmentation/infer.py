"""vm.segmentation.infer — basin-scale water mapping from the trained U-Net.

Two granularities:
  * tile inference: (6,H,W) tile -> probability map (used by eval + API)
  * full-basin inference: tiles the whole district raster with TTA, stitches
    the probabilities, and returns the district water mask — this is the
    artifact the exposure layer and the dashboard consume.
"""

from __future__ import annotations

import numpy as np
import torch

from vm.config import CONFIG
from vm.data.basin import DemoBasin, build_demo_basin
from vm.segmentation.model import FloodUNet


def load_model(ckpt_path, in_channels: int = 6, base: int = 32, device: str | None = None):
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    model = FloodUNet(in_channels, base).to(device)
    sd = torch.load(ckpt_path, map_location=device)
    model.load_state_dict(sd)
    model.eval()
    return model


def predict_tile(model, tile: np.ndarray, threshold: float = 0.5,
                 tta_flip: bool = True) -> tuple[np.ndarray, np.ndarray]:
    """tile: (6,H,W) float32 in [0,1] -> (prob, mask) each (H,W)."""
    device = next(model.parameters()).device
    x = torch.from_numpy(tile).float().unsqueeze(0).to(device)
    with torch.no_grad():
        prob, _ = model(x)
        if tta_flip:
            prob_f, _ = model(torch.flip(x, [-1]))
            prob = 0.5 * (prob + torch.flip(prob_f, [-1]))
    prob = prob.squeeze(0).squeeze(0).cpu().numpy()
    return prob, (prob > threshold).astype(np.uint8)


def predict_basin(model, basin: DemoBasin, level: float, chip: int = 128,
                  threshold: float = 0.5, clouds: float = 0.0,
                  seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    """Full-district water map: tiled inference with overlap stitching.

    Returns (prob, mask) at basin resolution (256x256). Tiles are drawn on a
    2x2 non-overlapping grid with one-pixel overlap; probabilities are max-
    blended at seams (standard stitching for small models on big rasters).
    """
    h, w = basin.cfg.grid_h, basin.cfg.grid_w
    prob_out = np.zeros((h, w), dtype=np.float32)
    cover = np.zeros((h, w), dtype=np.float32)
    half = chip // 2
    rng = np.random.default_rng(seed)
    for cy in range(half, h + half - 1, half):
        for cx in range(half, w + half - 1, half):
            cy = min(cy, h - half)
            cx = min(cx, w - half)
            tile, _ = _tile_at(basin, level, cx, cy, chip, clouds, rng)
            prob, _mask = predict_tile(model, tile, threshold=threshold)
            prob_out[cy - half: cy + half, cx - half: cx + half] = np.maximum(
                prob_out[cy - half: cy + half, cx - half: cx + half], prob)
            cover[cy - half: cy + half, cx - half: cx + half] += 1
    mask = (prob_out > threshold).astype(np.uint8)
    return prob_out, mask


def _tile_at(basin: DemoBasin, level: float, cx: int, cy: int, chip: int,
             clouds: float, rng: np.random.Generator):
    """Rebuild the optical tile centred exactly at (cx, cy)."""
    half = chip // 2
    water = basin.water_mask(level)[cy - half: cy + half, cx - half: cx + half]
    dem = basin.dem[cy - half: cy + half, cx - half: cx + half]
    veg = np.clip(dem * 1.6 + rng.normal(0, 0.05, dem.shape), 0, 1)
    soil = np.clip(1.1 - dem * 0.8 + rng.normal(0, 0.04, dem.shape), 0, 1)
    tile = np.stack([
        0.10 + 0.05 * (1 - veg),
        0.14 + 0.20 * veg,
        0.12 + 0.14 * soil,
        0.06 + 0.55 * veg,
        0.08 + 0.38 * soil,
        0.07 + 0.30 * soil,
    ], axis=0).astype(np.float32)
    for b in (3, 4, 5):
        tile[b] = np.where(water, 0.03 + 0.002 * rng.random(dem.shape), tile[b])
    if clouds > 0:
        cl = np.random.default_rng(cx).random(dem.shape) < clouds
        for b in range(6):
            tile[b] = np.where(cl, 0.5 + 0.1 * rng.random(dem.shape), tile[b])
    return tile, water.astype(np.uint8)


def basin_water_mask(ckpt_path, level: float, basin: DemoBasin | None = None):
    """Convenience: checkpoint + level -> (model, prob, mask)."""
    basin = basin or build_demo_basin()
    model = load_model(ckpt_path, CONFIG.seg.in_channels, CONFIG.seg.base)
    prob, mask = predict_basin(model, basin, level)
    return model, prob, mask
