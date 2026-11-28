"""vm.data.basin — synthetic floodplain district generator.

Produces a *fully synthetic but hydrologically plausible* demo district:
a smooth elevation field, a meandering river carved into it, a road
network, block boundaries, villages (population + cattle), candidate
shelters and a set of flood events parameterised by peak water level.

Why synthetic: the capstone demo must run offline and reproducibly in the
sandbox; the loaders for real inputs (WorldFloods tiles, IMD gridded
rainfall, CWC gauge bulletins, OSM roads) sit beside it in this package
and are enabled by config, not code changes. Nothing here pretends to be
real geography; docs/ARCHITECTURE.md marks the swap-in path.
"""

from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path

import numpy as np

from vm.config import CONFIG, ML_DATA

# ---------------------------------------------------------------- util

def _smooth_noise(rng: np.random.Generator, w: int, h: int, octaves: int = 5) -> np.ndarray:
    """Fractal noise field (value-noise pyramid), normalised to [0, 1]."""
    acc = np.zeros((h, w), dtype=np.float64)
    amp = 1.0
    for _ in range(octaves):
        g = rng.random((max(2, h // 16), max(2, w // 16)))
        # upsample via repeated bilinear-ish zoom
        field = np.kron(g, np.ones((16, 16)))[:h, :w]
        if field.shape != (h, w):
            field = field[: h, : w]
        acc += amp * field
        amp *= 0.5
    acc -= acc.min()
    acc /= max(acc.max(), 1e-9)
    return acc


def _river_centerline(w: int, h: int, meanders: int, rng: np.random.Generator) -> np.ndarray:
    """Meandering centerline from top to bottom of the grid."""
    ys = np.linspace(0, h - 1, h)
    # build smooth sinusoid + random phases (stable, reproducible shape)
    xs = np.zeros(h)
    for k in range(1, meanders + 1):
        phase = rng.uniform(0, 2 * np.pi)
        amp = w / (10 + 4 * k)
        xs += amp * np.sin(2 * np.pi * k * ys / h + phase)
    xs += w * 0.5
    return np.stack([ys, xs], axis=1)  # (h, 2)


# ---------------------------------------------------------------- generator

class DemoBasin:
    """The synthetic district: elevation, river, villages, roads, shelters."""

    def __init__(self, cfg=CONFIG.basin, seed: int | None = None):
        self.cfg = cfg
        rng = np.random.default_rng(cfg.seed if seed is None else seed)
        self.rng = rng
        w, h = cfg.grid_w, cfg.grid_h

        # elevation: valley walls on the east/west, river plain in the middle
        base = _smooth_noise(rng, w, h, octaves=6)
        x_norm = np.linspace(-1, 1, w)[None, :].repeat(h, axis=0)
        valley = 0.35 * x_norm ** 2                       # U-shaped valley
        self.dem = (0.55 * base + valley).astype(np.float32)
        self.dem /= self.dem.max()

        # river carved into the lowest cells
        self.centerline = _river_centerline(w, h, cfg.river_meanders, rng)
        ys = np.arange(h)
        river_x = np.interp(ys, self.centerline[:, 0], self.centerline[:, 1])
        yy, xx = np.mgrid[0:h, 0:w]
        dist = np.abs(xx - river_x[ys][:, None])
        river_bed = np.clip(cfg.river_width - dist, 0, None) / max(cfg.river_width, 1e-6)
        self.dem -= 0.10 * river_bed                      # carve
        self.dem -= 0.04 * np.clip(dist / (0.25 * w), 0, 1)  # gentle floodplain slope
        self.dem = np.clip(self.dem, 0, None)
        self.dem /= self.dem.max()
        self.river_x = river_x

        # ---- blocks: 20 zones in a 5 x 4 grid over the basin
        self.blocks = self._make_blocks()

        # ---- villages, biased toward the river (where floods are)
        self.villages = self._make_villages()

        # ---- shelters: high-elevation sites, one per block
        self.shelters = self._make_shelters()

        # ---- road network: grid roads + a highway along the valley
        self.roads = self._make_roads()

    # ------------------------------------------------------------ parts

    def _make_blocks(self) -> list[dict]:
        bw, bh = self.cfg.grid_w // 5, self.cfg.grid_h // 4
        blocks = []
        for by in range(4):
            for bx in range(5):
                blocks.append({
                    "id": len(blocks),
                    "name": f"BK-{len(blocks):02d}",
                    "x0": int(bx * bw), "y0": int(by * bh),
                    "x1": int((bx + 1) * bw), "y1": int((by + 1) * bh),
                })
        return blocks

    def block_of(self, x: int, y: int) -> int:
        bx = min(4, max(0, x // (self.cfg.grid_w // 5)))
        by = min(3, max(0, y // (self.cfg.grid_h // 4)))
        return by * 5 + bx

    def _make_villages(self) -> list[dict]:
        rng = self.rng
        villages = []
        while len(villages) < self.cfg.n_villages:
            x = int(rng.integers(4, self.cfg.grid_w - 4))
            y = int(rng.integers(4, self.cfg.grid_h - 4))
            if rng.random() < self.cfg.river_bias:
                x = int(np.clip(self.river_x[y] + rng.normal(0, 18), 4, self.cfg.grid_w - 5))
            pop = int(rng.integers(320, 4200))
            cattle = int(pop * rng.uniform(0.25, 1.15))
            villages.append({
                "id": len(villages),
                "name": f"V-{len(villages) + 1:03d}",
                "x": x, "y": y,
                "block": self.block_of(x, y),
                "pop": pop,
                "cattle": cattle,
                "elev": float(self.dem[y, x]),
            })
        return villages

    def _make_shelters(self) -> list[dict]:
        rng = self.rng
        shelters = []
        per_block = max(1, self.cfg.n_shelters // self.cfg.n_blocks)
        for b in self.blocks:
            in_block = [v for v in self.villages if v["block"] == b["id"]]
            in_block.sort(key=lambda v: -v["elev"])
            picks = in_block[:per_block] or in_block[:1]
            for v in picks:
                shelters.append({
                    "id": len(shelters),
                    "name": f"S-{len(shelters) + 1:02d}",
                    "x": v["x"], "y": v["y"],
                    "block": b["id"],
                    "capacity": 140,
                    "host_village": v["id"],
                })
        return shelters

    def _make_roads(self) -> list[dict]:
        """Grid road network (segments between adjacent crossings)."""
        roads = []
        step = 16
        for x in range(0, self.cfg.grid_w, step):
            for y in range(0, self.cfg.grid_h - step, step):
                roads.append({"x0": x, "y0": y, "x1": x, "y1": y + step, "cls": 1})
        for y in range(0, self.cfg.grid_h, step):
            for x in range(0, self.cfg.grid_w - step, step):
                roads.append({"x0": x, "y0": y, "x1": x + step, "y1": y, "cls": 1})
        # valley highway (class 2) following the river with offset
        ys = np.arange(0, self.cfg.grid_h, step)
        xs = np.clip(self.river_x[ys] + 26, 2, self.cfg.grid_w - 3)
        for i in range(len(ys) - 1):
            roads.append({
                "x0": int(xs[i]), "y0": int(ys[i]),
                "x1": int(xs[i + 1]), "y1": int(ys[i + 1]), "cls": 2,
            })
        return roads

    # ------------------------------------------------------------ floods

    def water_mask(self, level: float, noise: float = 0.012) -> np.ndarray:
        """Binary water extent for a river level in [0, 1].

        Water = DEM below (level * depth_scale) OR inside carved channel.
        Add per-event texture so events differ; keep it learnable but not
        trivially thresholdable (cloud-free optical case).
        """
        rng = np.random.default_rng(int(level * 1e4) + 7)
        texture = _smooth_noise(rng, self.cfg.grid_w, self.cfg.grid_h, 3) * noise
        threshold = level * 0.45 + 0.02
        mask = (self.dem + texture) < threshold
        # river is always wet above this level
        wet_channel = self.dem < (0.06 + 0.10 * level)
        return (mask | wet_channel).astype(np.uint8)

    def optical_tile(self, level: float, chip: int = 128, n_bands: int = 6,
                     clouds: float = 0.0, seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
        """Simulated Sentinel-2-like reflectance + water mask for one tile.

        Band semantics (real-data mapping is 1:1 in loaders):
          0 B02 blue, 1 B03 green, 2 B04 red, 3 B08 NIR,
          4 B11 SWIR1, 5 B12 SWIR2
        Water absorbs NIR/SWIR (dark); vegetation bright in NIR; bare soil
        bright SWIR. Clouds = bright in all bands.
        """
        rng = np.random.default_rng(seed)
        pad = chip // 2
        cx = int(rng.integers(pad, self.cfg.grid_w - pad))
        cy = int(rng.integers(pad, self.cfg.grid_h - pad))
        dem = self.dem[cy - pad: cy + pad, cx - pad: cx + pad]
        water = self.water_mask(level)[cy - pad: cy + pad, cx - pad: cx + pad]

        veg = np.clip(dem * 1.6 + rng.normal(0, 0.05, dem.shape), 0, 1)
        soil = np.clip(1.1 - dem * 0.8 + rng.normal(0, 0.04, dem.shape), 0, 1)
        tile = np.stack([
            0.10 + 0.05 * (1 - veg),        # blue
            0.14 + 0.20 * veg,               # green
            0.12 + 0.14 * soil,             # red
            0.06 + 0.55 * veg,              # NIR: water dark
            0.08 + 0.38 * soil,             # SWIR1
            0.07 + 0.30 * soil,             # SWIR2
        ], axis=0).astype(np.float32)
        # water darkening across IR bands
        for b in (3, 4, 5):
            tile[b] = np.where(water, 0.03 + 0.02 * rng.random(dem.shape) * 0.1, tile[b])
        if clouds > 0:
            cl = _smooth_noise(rng, chip, chip, 4) < clouds
            for b in range(n_bands):
                tile[b] = np.where(cl, 0.5 + 0.1 * rng.random(dem.shape), tile[b])
        return tile, water.astype(np.uint8)

    # ------------------------------------------------------------ persist

    def to_json(self) -> dict:
        return {
            "config": asdict(self.cfg),
            "dem_stats": {
                "min": float(self.dem.min()), "max": float(self.dem.max()),
                "mean": float(self.dem.mean()),
            },
            "blocks": self.blocks,
            "villages": self.villages,
            "shelters": self.shelters,
            "roads": self.roads,
        }

    def save(self, path: Path | None = None) -> Path:
        path = path or (ML_DATA / "basin.json")
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self.to_json()))
        np.save(path.with_suffix(".npy").with_name("dem.npy"), self.dem)
        return path


def build_demo_basin() -> DemoBasin:
    return DemoBasin()
