"""vm.segmentation.dataset — tile datasets for water-extent segmentation.

Two sources behind one interface:

  DemoTileDataset    tiles generated on the fly from the synthetic basin
                     (deterministic seeds -> reproducible train/val split).

  Sentinel2TileDataset  loader for real WorldFloods-style chips
                     (geotiff chips + water masks on disk, band-selected
                     and normalised to [0,1]; contract documented for the
                     real-data swap-in documented in ARCHITECTURE.md).
"""

from __future__ import annotations

import numpy as np
import torch
from torch.utils.data import Dataset

from vm.config import CONFIG
from vm.data.basin import DemoBasin, build_demo_basin


class DemoTileDataset(Dataset):
    """Deterministic synthetic tiles: (6, H, W) reflectance + (H, W) mask."""

    def __init__(self, n: int, basin: DemoBasin | None = None, levels=(0.15, 0.85),
                 chip: int | None = None, seed0: int = 1000, clouds: float = 0.06,
                 augment: bool = False):
        self.n = n
        self.basin = basin or build_demo_basin()
        self.chip = chip or CONFIG.seg.tile
        self.levels = levels
        self.seed0 = seed0
        self.clouds = clouds
        self.augment = augment

    def __len__(self):
        return self.n

    def __getitem__(self, i):
        rng = np.random.default_rng(self.seed0 + i)
        level = float(rng.uniform(*self.levels))
        tile, mask = self.basin.optical_tile(
            level, chip=self.chip, clouds=self.clouds, seed=int(self.seed0 + i))
        x = torch.from_numpy(tile).float()
        y = torch.from_numpy(mask).float().unsqueeze(0)
        if self.augment:
            if rng.random() < 0.5:
                x, y = torch.flip(x, [-1]), torch.flip(y, [-1])
            if rng.random() < 0.5:
                x, y = torch.flip(x, [-2]), torch.flip(y, [-2])
        return x, y


class Sentinel2TileDataset(Dataset):
    """Real-data loader contract (WorldFloods chips on disk).

    Expected layout:
        root/
          images/*.npy   (C, H, W) float32 reflectance in [0, 1]
          masks/*.npy    (H, W) uint8 {0, 1}
    Band order must be (B02, B03, B04, B08, B11, B12) — the same six used
    by the demo stack, so the model class needs no changes.
    """

    def __init__(self, root: str, file_list: list[str], augment: bool = False):
        self.root = root
        self.files = file_list
        self.augment = augment

    def __len__(self):
        return len(self.files)

    def __getitem__(self, i):
        x = np.load(f"{self.root}/images/{self.files[i]}.npy").astype(np.float32)
        y = np.load(f"{self.root}/masks/{self.files[i]}.npy").astype(np.float32)
        x, y = torch.from_numpy(x), torch.from_numpy(y).unsqueeze(0)
        if self.augment and torch.rand(1).item() < 0.5:
            x, y = torch.flip(x, [-1]), torch.flip(y, [-1])
        return x, y
