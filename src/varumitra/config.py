"""Typed configuration loader.

The whole pipeline is driven by a single YAML file per district
(``configs/dhemaji.yaml``). Every module receives an ``AppConfig``
instance - no module reads configuration from the environment or
from hard-coded constants, which keeps runs reproducible and makes
the district swappable (Dhemaji today, Lakhimpur or Morigaon next).
"""

from __future__ import annotations

import pathlib
from dataclasses import dataclass, field
from typing import Any, Dict, List, Tuple

import yaml

CONFIG_DIR = pathlib.Path(__file__).resolve().parents[2] / "configs"
DEFAULT_CONFIG = CONFIG_DIR / "dhemaji.yaml"


# ------------------------------------------------------------------ types
@dataclass(frozen=True)
class Point:
    id: str
    lat: float
    lon: float


@dataclass(frozen=True)
class District:
    name: str
    state: str
    country: str
    bbox: Tuple[float, float, float, float]
    focus_bbox: Tuple[float, float, float, float]
    centroid: Tuple[float, float]

    @property
    def label(self) -> str:
        return f"{self.name}, {self.state}"


@dataclass(frozen=True)
class Hydro:
    rainfall_provider: str
    rainfall_parameter: str
    rainfall_start: str
    rainfall_end: str
    rainfall_points: Tuple[Point, ...]
    discharge_provider: str
    discharge_start: str
    discharge_end: str
    discharge_points: Tuple[Point, ...]


@dataclass(frozen=True)
class PatchWindow:
    id: str
    bounds: Tuple[float, float, float, float]


@dataclass(frozen=True)
class Satellite:
    collection: str
    stac_endpoint: str
    flood_window: str
    dry_window: str
    max_cloud: float
    bands: Tuple[str, ...]
    out_shape: Tuple[int, int]
    patch_windows: Tuple[PatchWindow, ...]


@dataclass(frozen=True)
class Osm:
    bbox: Tuple[float, float, float, float]
    cell_deg: float
    request_pause_s: float


@dataclass(frozen=True)
class Shelter:
    id: str
    name: str
    lat: float
    lon: float
    capacity: int


@dataclass(frozen=True)
class Routing:
    road_classes: Tuple[str, ...]
    speed_kph: Dict[str, float]
    shelters: Tuple[Shelter, ...]


@dataclass(frozen=True)
class Voice:
    languages: Tuple[str, ...]
    primary: str


@dataclass(frozen=True)
class Paths:
    raw: pathlib.Path
    clean: pathlib.Path
    catalog: pathlib.Path
    results: pathlib.Path
    figures: pathlib.Path
    registry: pathlib.Path


@dataclass(frozen=True)
class AppConfig:
    district: District
    hydro: Hydro
    satellite: Satellite
    osm: Osm
    routing: Routing
    voice: Voice
    paths: Paths
    raw: Dict[str, Any] = field(default_factory=dict)


# ------------------------------------------------------------------ loader
def _points(items: List[dict]) -> Tuple[Point, ...]:
    return tuple(Point(id=p["id"], lat=float(p["lat"]), lon=float(p["lon"])) for p in items)


def load_config(path: str | pathlib.Path | None = None) -> AppConfig:
    """Load and validate a district YAML into an immutable AppConfig."""
    cfg_path = pathlib.Path(path) if path else DEFAULT_CONFIG
    with open(cfg_path, "r", encoding="utf-8") as fh:
        raw = yaml.safe_load(fh)

    d = raw["district"]
    district = District(
        name=d["name"], state=d["state"], country=d["country"],
        bbox=tuple(d["bbox"]), focus_bbox=tuple(d["focus_bbox"]),
        centroid=tuple(d["centroid"]),
    )

    h = raw["hydro"]
    hydro = Hydro(
        rainfall_provider=h["rainfall"]["provider"],
        rainfall_parameter=h["rainfall"]["parameter"],
        rainfall_start=h["rainfall"]["start"], rainfall_end=h["rainfall"]["end"],
        rainfall_points=_points(h["rainfall"]["points"]),
        discharge_provider=h["discharge"]["provider"],
        discharge_start=h["discharge"]["start"], discharge_end=h["discharge"]["end"],
        discharge_points=_points(h["discharge"]["points"]),
    )

    s = raw["satellite"]
    satellite = Satellite(
        collection=s["collection"], stac_endpoint=s["stac_endpoint"],
        flood_window=s["flood_window"], dry_window=s["dry_window"],
        max_cloud=float(s["max_cloud"]), bands=tuple(s["bands"]),
        out_shape=tuple(s["out_shape"]),
        patch_windows=tuple(
            PatchWindow(id=w["id"], bounds=tuple(w["bounds"])) for w in s["patch_windows"]
        ),
    )

    o = raw["osm"]
    osm = Osm(bbox=tuple(o["bbox"]), cell_deg=float(o["cell_deg"]),
              request_pause_s=float(o["request_pause_s"]))

    r = raw["routing"]
    routing = Routing(
        road_classes=tuple(r["road_classes"]),
        speed_kph={k: float(v) for k, v in r["speed_kph"].items()},
        shelters=tuple(
            Shelter(id=x["id"], name=x["name"], lat=float(x["lat"]),
                    lon=float(x["lon"]), capacity=int(x["capacity"]))
            for x in r["shelters"]
        ),
    )

    v = raw["voice"]
    voice = Voice(languages=tuple(v["languages"]), primary=v["primary"])

    p = raw["paths"]
    root = cfg_path.parent.parent
    paths = Paths(
        raw=root / p["raw"], clean=root / p["clean"], catalog=root / p["catalog"],
        results=root / p["results"], figures=root / p["figures"], registry=root / p["registry"],
    )

    cfg = AppConfig(district=district, hydro=hydro, satellite=satellite, osm=osm,
                    routing=routing, voice=voice, paths=paths, raw=raw)
    return cfg


if __name__ == "__main__":  # pragma: no cover
    c = load_config()
    print(f"{c.district.label} | rainfall points: {len(c.hydro.rainfall_points)} | "
          f"discharge points: {len(c.hydro.discharge_points)} | shelters: {len(c.routing.shelters)}")
