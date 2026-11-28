"""Collect real Sentinel-2 L2A data over the district via STAC + COG.

Catalog : element84 earth-search STAC API (free, keyless).
Pixels  : sentinel-cogs public COGs read with HTTP range requests
          (rasterio window reads - only the required bytes are fetched).

For every scene that matches the flood or dry window under the cloud
ceiling, each configured patch window is read at 512x512 for 4
reflectance bands (red, green, nir, swir16) plus the ESA scene
classification layer (SCL, band 6 = water) - the latter serving as a
physics/ESA-derived reference mask for pipeline validation (the
production model is trained on WorldFloods event labels; see the
handbook for the honest label-provenance discussion).
"""

from __future__ import annotations

import json
import pathlib

import numpy as np
import pandas as pd
import rasterio
from pyproj import Transformer
from rasterio.enums import Resampling
from rasterio.windows import from_bounds

from .net import download, get_json, new_session, write_manifest

BAND_ASSETS = {"red": "red", "green": "green", "nir": "nir", "swir16": "swir16"}
CLOUD_CLASSES = (8, 9, 10)  # SCL: cloud medium / high / thin cirrus
WATER_CLASS = 6             # SCL: water


def search_stac(session, endpoint: str, bbox: list, interval: str,
                max_cloud: float, limit: int = 20) -> list:
    """STAC search over one datetime interval, ascending by date."""
    body = {
        "collections": ["sentinel-2-l2a"],
        "bbox": bbox,
        "datetime": interval,
        "query": {"eo:cloud_cover": {"lt": max_cloud}},
        "limit": limit,
        "sortby": [{"field": "properties.datetime", "direction": "asc"}],
    }
    resp = get_json(session, endpoint, method="POST", json_body=body, timeout=90)
    return resp.get("features", [])


def read_band_windows(href: str, window_bounds: list, out_shape: tuple,
                     resampling: Resampling) -> list:
    """Read several lon/lat windows from one remote COG band.

    The COG is in its native UTM CRS; each configured patch window
    (lon/lat) is projected into that CRS with pyproj and read as a
    straight COG window at a fixed output shape. One open per band
    keeps the HTTP + GDAL overhead minimal.
    """
    with rasterio.open(href) as src:
        transformer = Transformer.from_crs("EPSG:4326", src.crs, always_xy=True)
        arrays = []
        for bounds in window_bounds:
            x0, y0 = transformer.transform(bounds[0], bounds[1])
            x1, y1 = transformer.transform(bounds[2], bounds[3])
            window = from_bounds(min(x0, x1), min(y0, y1), max(x0, x1), max(y0, y1),
                                 transform=src.transform)
            arr = src.read(1, window=window, out_shape=out_shape,
                           resampling=resampling, boundless=True, fill_value=0)
            arrays.append(arr)
    return arrays


def collect_scene(session, item: dict, windows: list, out_shape: tuple,
                  out_dir: pathlib.Path, bands: tuple) -> list:
    """Read all patch windows for one STAC item; save .npz patches."""
    scene_id, props = item["id"], item["properties"]
    date = props["datetime"][:10]
    assets = item["assets"]
    out_dir.mkdir(parents=True, exist_ok=True)
    rows = []

    window_bounds = [w.bounds for w in windows]
    # per band: one remote open, all window reads through it
    refl_stack = {w.id: [] for w in windows}
    for band in bands:
        if band == "scl":
            continue
        arrs = read_band_windows(assets[BAND_ASSETS[band]]["href"], window_bounds,
                                 out_shape, Resampling.bilinear)
        for w, arr in zip(windows, arrs):
            arr = arr.astype(np.float32) / 10000.0 if arr.dtype == np.uint16 else arr.astype(np.float32)
            refl_stack[w.id].append(arr)
    scl_arrs = read_band_windows(assets["scl"]["href"], window_bounds,
                                 out_shape, Resampling.nearest)

    for i, w in enumerate(windows):
        x = np.stack(refl_stack[w.id], axis=-1).astype(np.float32)
        scl = scl_arrs[i].astype(np.uint8)
        dest = out_dir / f"{scene_id}_{w.id}.npz"
        np.savez_compressed(dest, x=x, scl=scl,
                            bounds=np.asarray(w.bounds, dtype=np.float64),
                            scene_id=scene_id, date=date, window_id=w.id)
        rows.append({"scene": scene_id, "date": date, "window": w.id,
                     "cloud_pct": round(float(props.get("eo:cloud_cover", -1)), 2),
                     "platform": props.get("platform", ""),
                     "patch_file": str(dest),
                     "water_ref_frac": float((scl == WATER_CLASS).mean().round(6)),
                     "cloud_frac": float(np.isin(scl, CLOUD_CLASSES).mean().round(6))})

    thumb = out_dir / "thumbs" / f"{scene_id}.jpg"
    if "thumbnail" in assets and not thumb.exists():
        download(session, assets["thumbnail"]["href"], thumb)
        write_manifest(thumb, source=assets["thumbnail"]["href"],
                        license="Copernicus Sentinel data 2022/2023 (ESA) via element84 sentinel-cogs")
    return rows


def run(cfg, force: bool = False, max_flood_scenes: int = 10,
        max_dry_scenes: int = 5) -> dict:
    """Collect Sentinel-2 flood + dry-season scenes for the district."""
    session = new_session()
    out_dir = cfg.paths.raw / "sentinel2"
    out_dir.mkdir(parents=True, exist_ok=True)

    b = cfg.satellite.patch_windows
    search_bbox = [min(w.bounds[0] for w in b), min(w.bounds[1] for w in b),
                   max(w.bounds[2] for w in b), max(w.bounds[3] for w in b)]

    features = search_stac(session, cfg.satellite.stac_endpoint, search_bbox,
                           cfg.satellite.flood_window, cfg.satellite.max_cloud)
    dry = search_stac(session, cfg.satellite.stac_endpoint, search_bbox,
                      cfg.satellite.dry_window, cfg.satellite.max_cloud)
    features = features[:max_flood_scenes]
    dry = dry[:max_dry_scenes]
    print(f"STAC: {len(features)} flood-window scenes, {len(dry)} dry-window scenes "
          f"under {cfg.satellite.max_cloud}% cloud")

    rows = []
    for item in features + dry:
        if (out_dir / f"{item['id']}_{b[0].id}.npz").exists() and not force:
            print(f"  skip existing scene {item['id']}")
            continue
        print(f"  collecting {item['id']} ({item['properties']['datetime'][:10]}, "
              f"{round(item['properties']['eo:cloud_cover'], 1)}% cloud)")
        rows += collect_scene(session, item, cfg.satellite.patch_windows,
                              cfg.satellite.out_shape, out_dir, cfg.satellite.bands)

    catalog_path = cfg.paths.catalog / "s2_catalog.csv"
    catalog_path.parent.mkdir(parents=True, exist_ok=True)
    if rows:
        pd.DataFrame(rows).to_csv(catalog_path, index=False)
        write_manifest(catalog_path, stac_endpoint=cfg.satellite.stac_endpoint,
                       license="Copernicus Sentinel-2 L2A (ESA) via element84 earth-search")
    print(json.dumps({"s2_scenes_collected": len(set(r['scene'] for r in rows)) if rows else 0,
                      "patches": len(rows), "catalog": str(catalog_path)}, indent=2))
    return {"scenes": sorted(set(r["scene"] for r in rows)) if rows else [],
            "patches": len(rows), "catalog": str(catalog_path)}
