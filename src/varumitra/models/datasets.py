"""PyTorch datasets for segmentation patches and hydro sequences."""

from __future__ import annotations

import pathlib

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

# SCL classes that are not valid surface observations
INVALID_SCL = (0, 1, 8, 9, 10, 11)   # nodata, saturated, clouds, cirrus, snow
WATER_SCL = 6
DOWNSAMPLE = 2                        # 512 -> 256 to keep CPU training tractable
CROP = 96                            # training crop size (on the 256 grid)
CROPS_PER_PATCH = 6                   # random crops drawn per patch per epoch
WATER_BIAS = 0.6                      # fraction of crops centred on water pixels


def build_channels(x: np.ndarray) -> np.ndarray:
    """6-channel physics-informed input from 4 reflectance bands.

    red, green, NIR, SWIR16 + NDWI (G,NIR) + MNDWI (G,SWIR): the two
    normalized-difference indices are classic water indices; giving
    them to the network as inputs is cheap feature engineering that
    substantially helps rare-class segmentation.
    """
    red, green, nir, swir = x[..., 0], x[..., 1], x[..., 2], x[..., 3]
    eps = 1e-6
    ndwi = (green - nir) / (green + nir + eps)
    mndwi = (green - swir) / (green + swir + eps)
    return np.stack([red, green, nir, swir, ndwi, mndwi], axis=-1)


def _load_patch(path: str) -> dict:
    """Decompress one .npz once; arrays stay in RAM for the whole run."""
    z = np.load(path)
    feats = build_channels(z["x"])[::DOWNSAMPLE, ::DOWNSAMPLE]
    scl = z["scl"][::DOWNSAMPLE, ::DOWNSAMPLE]
    y = (scl == WATER_SCL).astype(np.float32)
    m = (~np.isin(scl, INVALID_SCL)).astype(np.float32)
    return {"feats": feats, "y": y, "m": m,
            "water_yx": np.argwhere(scl == WATER_SCL),
            "meta": (str(z["scene_id"]), str(z["date"]), str(z["window_id"]))}


class Sentinel2PatchDataset(Dataset):
    """Water segmentation dataset over the cleaned patch index.

    Training uses class-balanced random crops: half the crops are
    centred on a random water pixel (rare-class oversampling), half are
    uniformly placed - with ~1-20% water per patch this is what makes
    CPU-scale training converge at all. Evaluation (crop=None) scores
    full 256x256 patches, masked to valid pixels.
    """

    def __init__(self, index: pd.DataFrame, split: str, stats: dict | None = None,
                 with_metadata: bool = False, crop: int | None = CROP,
                 crops_per_patch: int = CROPS_PER_PATCH, water_bias: float = WATER_BIAS):
        self.df = index[index["split"] == split].reset_index(drop=True)
        self.with_metadata = with_metadata
        self.crop = crop
        self.crops_per_patch = crops_per_patch
        self.water_bias = water_bias
        self.patches = [_load_patch(p) for p in self.df["patch_file"]]
        if stats is None:
            flat = np.concatenate([p["feats"].reshape(-1, 6) for p in self.patches])
            stats = {"mean": flat.mean(0).astype(np.float32),
                     "std": (flat.std(0) + 1e-6).astype(np.float32)}
        self.stats = stats
        self.rng = np.random.RandomState(42)

    def __len__(self) -> int:
        if self.crop is None:
            return len(self.patches)
        return len(self.patches) * self.crops_per_patch

    def _crop_window(self, p: dict) -> tuple:
        H = p["feats"].shape[0]
        c = self.crop
        if p["water_yx"].size and self.rng.rand() < self.water_bias:
            wy, wx = p["water_yx"][self.rng.randint(len(p["water_yx"]))]
            ty = int(np.clip(wy - self.rng.randint(c // 4, 3 * c // 4), 0, H - c))
            tx = int(np.clip(wx - self.rng.randint(c // 4, 3 * c // 4), 0, H - c))
        else:
            ty, tx = self.rng.randint(0, H - c + 1, size=2)
        return ty, tx, ty + c, tx + c

    def __getitem__(self, i: int):
        if self.crop is None:
            p = self.patches[i]
            feats, y, m = p["feats"], p["y"], p["m"]
        else:
            p = self.patches[i // self.crops_per_patch]
            ty, tx, ty2, tx2 = self._crop_window(p)
            feats = p["feats"][ty:ty2, tx:tx2]
            y = p["y"][ty:ty2, tx:tx2]
            m = p["m"][ty:ty2, tx:tx2]
        feats = ((feats - self.stats["mean"]) / self.stats["std"]).astype(np.float32)
        x = torch.from_numpy(feats.transpose(2, 0, 1))
        if self.with_metadata:
            scene, date, window = self.patches[i if self.crop is None
                                                else i // self.crops_per_patch]["meta"]
            return (x, torch.from_numpy(y), torch.from_numpy(m), f"{scene}|{date}|{window}")
        return (x, torch.from_numpy(y), torch.from_numpy(m))


class HydroSequenceDataset(Dataset):
    """Sliding-window supervised sequences for the 72h discharge forecast.

    features per day : rainfall (log1p), discharge (log1p), seasonal
                       sin/cos of day-of-year (4 inputs)
    target           : next H days of log-discharge (H=3 -> 72h)
    temporal split   : train/val/test are cut on date, never shuffled
    """

    SEQ_LEN = 30
    HORIZON = 3

    def __init__(self, merged_csv: pathlib.Path, split: str,
                 stats: dict | None = None):
        df = pd.read_csv(merged_csv, parse_dates=["date"]).reset_index(drop=True)
        n = len(df)
        # chronological split: 70/15/15
        i_train, i_val = int(n * 0.70), int(n * 0.85)
        if split == "train":
            df = df.iloc[:i_train]
        elif split == "val":
            df = df.iloc[i_train:i_val]
        else:
            df = df.iloc[i_val:]
        rain = np.log1p(df["rainfall_mm"].to_numpy(dtype=float))
        disc = np.log1p(df["discharge_m3s"].to_numpy(dtype=float))
        doy = df["date"].dt.dayofyear.to_numpy()
        self.features = np.stack([rain, disc,
                                  np.sin(2 * np.pi * doy / 365.25),
                                  np.cos(2 * np.pi * doy / 365.25)], axis=1)
        self.discharge = disc
        self.dates = df["date"].dt.strftime("%Y-%m-%d").tolist()
        if stats is None:
            stats = {"f_mean": self.features.mean(0), "f_std": self.features.std(0) + 1e-6,
                     "d_mean": float(disc.mean()), "d_std": float(disc.std() + 1e-6)}
        self.stats = stats
        self.norm_features = (self.features - stats["f_mean"]) / stats["f_std"]
        self.norm_disc = (disc - stats["d_mean"]) / stats["d_std"]

    def __len__(self) -> int:
        return max(0, len(self.norm_features) - self.SEQ_LEN - self.HORIZON + 1)

    def __getitem__(self, i: int):
        x = self.norm_features[i: i + self.SEQ_LEN]
        y = self.norm_disc[i + self.SEQ_LEN: i + self.SEQ_LEN + self.HORIZON]
        return torch.from_numpy(x.astype(np.float32)), torch.from_numpy(y.astype(np.float32))
