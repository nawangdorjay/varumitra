"""Central configuration for VaruMitra.

Everything is config-driven so the demo basin can be swapped for a real
district (e.g. a Barak-valley AOI with WorldFloods tiles, IMD gridded
rainfall and CWC gauge bulletins) without touching code paths.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
ML_DATA = ROOT / "ml_data"
TILE_DIR = ML_DATA / "tiles"
SERIES_DIR = ML_DATA / "series"
GOLD_DIR = ML_DATA / "gold"
ASSETS = ROOT / "assets"
CHECKPOINTS = ML_DATA / "checkpoints"


@dataclass
class BasinConfig:
    """Geometry of the (synthetic) demo district.

    For a real district, replace with an AOI polygon + real vectors; every
    downstream consumer reads only these fields.
    """

    name: str = "VaruMitra Demo District"
    grid_w: int = 256          # basin raster width  (px)
    grid_h: int = 256          # basin raster height (px)
    n_blocks: int = 20
    n_villages: int = 184
    n_shelters: int = 24
    river_meanders: int = 5    # river sinuosity knob
    river_width: float = 9.0
    seed: int = 11
    # a coarse "village density" gradient: more villages near the river
    river_bias: float = 0.72


@dataclass
class SegmentationConfig:
    """U-Net water-extent segmentation.

    SOTA notes: flood-extent literature (WorldFloods / ML4Floods) standardises
    on U-Net with ImageNet backbones over 12-13 band Sentinel-2 stacks; we add
    attention gates and a compound BCE+Dice loss. The synthetic dev basin uses
    6 simulated reflectance channels; the real-data loader maps the same model
    to S2 L1C bands (B02,B03,B04,B08,B11,B12).
    """

    in_channels: int = 6
    base: int = 32
    tile: int = 128
    epochs: int = 12
    batch: int = 16
    lr: float = 3e-3
    loss: str = "bce_dice"
    tta_flip: bool = True
    threshold: float = 0.5
    amp: bool = False          # enable on GPU; CPU smoke runs keep it off


@dataclass
class ForecastConfig:
    """Quantile LSTM 72 h block-level risk.

    SOTA notes: probabilistic multi-horizon forecasting (Temporal Fusion
    Transformer family) is the current state of the art; we implement an LSTM
    encoder with quantile heads (P10/P50/P90) which is the lightweight
    curriculum step toward TFT and fits the 80 h capstone budget.
    """

    history: int = 48          # hours of history per sample
    horizon: int = 72          # hours ahead
    hidden: int = 64
    layers: int = 2
    quantiles: tuple = (0.10, 0.50, 0.90)
    epochs: int = 40
    batch: int = 64
    lr: float = 2e-3
    high_risk_quantile: float = 0.10   # P10 crossing threshold = high risk


@dataclass
class RoutingConfig:
    shelter_capacity: int = 140          # persons per shelter
    relief_vehicle_capacity: int = 60
    max_route_minutes: int = 55


@dataclass
class AppConfig:
    basin: BasinConfig = field(default_factory=BasinConfig)
    seg: SegmentationConfig = field(default_factory=SegmentationConfig)
    fc: ForecastConfig = field(default_factory=ForecastConfig)
    route: RoutingConfig = field(default_factory=RoutingConfig)

    replay_ticks: int = 9               # replay hours per demo event step
    replay_dt_hours: int = 8             # hours between replay steps


CONFIG = AppConfig()
