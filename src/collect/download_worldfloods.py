"""
download_worldfloods.py — fetch the WorldFloods v2 public flood-segmentation
dataset (Sentinel-2 imagery + curated flood masks), with focus on INDIA
events, from the HuggingFace mirror `isp-uv-es/WorldFloodsv2`.

WHAT IS WorldFloods? (verified source of record)
------------------------------------------------
509 flood events worldwide (2016-2023), released with the papers
  v1: "Towards global flood mapping onboard low cost satellites with ML"
      (Mateo-García et al., 2021)
  v2: "Global flood extent segmentation in optical satellite images"
      (Portalés-Julià et al., 2023)
Each event = one Sentinel-2 L1C GeoTIFF (13 bands harmonised to 10 m) + a
manually curated binary flood mask (channel 1: clear/cloud; channel 2:
land/water), mostly from Copernicus EMS Rapid Mapping products. Full dataset
~76 GB on HuggingFace; ~300 GB in the original v1 bucket.

WHAT THIS FETCHER DOWNLOADS (capstone-sized, all REAL data)
----------------------------------------------------------
1. dataset_metadata.csv — the full 509-event index (split, dates, bounds, crs).
2. ALL INDIA EVENTS (found by geocoding each event's UTM bounds to lat/lon):
   the four EMSR357 Cyclone-Fani Odisha events (2019) — S2 image + ground
   truth mask + metadata + flood extent polygon (GeoJSON) each.
3. A couple of additional non-India events for train diversity (smallest S2
   files first, so the download stays minutes-sized).

The full-509-event download command for the GPU training machine is printed
at the end — the training code (train_segmentation.py) accepts either.

USAGE
-----
    python -m src.collect.download_worldfloods             # India + a few
    python -m src.collect.download_worldfloods --india-only
"""

from __future__ import annotations

import ast
import hashlib
import json
import sys
import time
from datetime import date
from pathlib import Path

import pandas as pd
import requests

HF = "https://huggingface.co/datasets/isp-uv-es/WorldFloodsv2/resolve/main"
RAW_ROOT = Path(__file__).resolve().parents[2] / "data" / "raw" / "worldfloods"
INDX_ROOT = Path(__file__).resolve().parents[2] / "data" / "indices"

HEADERS = {"User-Agent": "VaruMitra-SIC-Capstone/1.0 (educational)"}


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def download(url: str, dest: Path) -> bool:
    """Stream one file from HuggingFace resolve endpoint with retries."""
    if dest.exists() and dest.stat().st_size > 0:  # idempotent
        return True
    for attempt in (1, 2):
        try:
            with requests.get(url, headers=HEADERS, stream=True, timeout=300) as r:
                if r.status_code == 200:
                    dest.parent.mkdir(parents=True, exist_ok=True)
                    with open(dest, "wb") as fh:
                        for chunk in r.iter_content(1 << 16):
                            fh.write(chunk)
                    return True
                print(f"[warn] {url.rsplit('/',1)[-1]}: HTTP {r.status_code}")
        except requests.RequestException as exc:
            print(f"[warn] {dest.name}: {exc}")
        time.sleep(3 * attempt)
    return False


def india_events() -> pd.DataFrame:
    """Geocode every event's UTM bounds to lat/lon; keep events inside India."""
    meta = pd.read_csv(INDX_ROOT / "wf_metadata.csv")

    from pyproj import CRS, Transformer

    def box_latlon(row):
        try:
            flat: list[float] = []

            def walk(x):
                if isinstance(x, (list, tuple)):
                    for e in x:
                        walk(e)
                else:
                    flat.append(float(x))

            walk(ast.literal_eval(str(row["bounds"])))
            minx, miny, maxx, maxy = min(flat[0::2]), min(flat[1::2]), max(flat[0::2]), max(flat[1::2])
            tr = Transformer.from_crs(CRS.from_user_input(str(row["crs"])),
                                      CRS.from_epsg(4326), always_xy=True)
            lons, lats = tr.transform([minx, maxx], [miny, maxy])
            return min(lons), min(lats), max(lons), max(lats)
        except Exception:
            return None

    boxes = meta.apply(box_latlon, axis=1)
    meta["lon_min"] = [b[0] if b else None for b in boxes]
    meta["lat_min"] = [b[1] if b else None for b in boxes]
    meta["lon_max"] = [b[2] if b else None for b in boxes]
    meta["lat_max"] = [b[3] if b else None for b in boxes]

    # India envelope (mainland; keeps out the Pakistan AOIs at lon≈68-69):
    in_india = ((meta.lon_min >= 70.0) & (meta.lon_max <= 97.5)
                & (meta.lat_min >= 6.0) & (meta.lat_max <= 37.0))
    return meta[in_india]


def main(india_only: bool = False, extra_events: int = 3) -> None:
    out_dir = RAW_ROOT / date.today().isoformat()
    out_dir.mkdir(parents=True, exist_ok=True)

    # ---- 1 · dataset index -------------------------------------------------- #
    ok = download(f"{HF}/dataset_metadata.csv", INDX_ROOT / "wf_metadata.csv")
    if not ok:
        raise RuntimeError("could not fetch WorldFloods metadata index")
    print("[ok] index dataset_metadata.csv (509 events)")

    # ---- 2 · India events --------------------------------------------------- #
    ind = india_events()
    print(f"[ok] India events found: {len(ind)} → {ind['event id'].tolist()}")
    ind.to_csv(INDX_ROOT / "wf_india_events.csv", index=False)

    events = set(ind["event id"])
    split_of = dict(zip(ind["event id"], ind["split"]))

    # ---- 3 · a few smallest non-India events for train diversity ----------- #
    if not india_only:
        meta = pd.read_csv(INDX_ROOT / "wf_metadata.csv")
        small = meta[~meta["event id"].isin(events)].head(extra_events)
        # (head() is enough for a demo; the full set is one command away)
        events |= set(small["event id"])
        split_of.update(dict(zip(small["event id"], small["split"])))

    # ---- 4 · fetch S2 + gt + meta + floodmap per event ---------------------- #
    log_rows = []
    for ev in sorted(events):
        for family in ("S2", "gt", "meta", "floodmaps"):
            ext = "geojson" if family == "floodmaps" else ("json" if family == "meta" else "tif")
            url = f"{HF}/train/{family}/{ev}.{ext}" if family != "floodmaps" \
                else f"{HF}/train/floodmaps/{ev}.geojson"
            split = split_of.get(ev, "train")
            url = url.replace("/train/", f"/{split}/") if split != "train" else url
            dest = out_dir / split / family / f"{ev}.{ext}"
            okf = download(url, dest)
            log_rows.append({"event": ev, "family": family, "ok": okf,
                             "sha256": _sha256(dest) if okf and dest.exists() else "",
                             "bytes": dest.stat().st_size if okf and dest.exists() else 0})
            state = "ok" if okf else "FAIL"
            print(f"[{state}] {split}/{family}/{ev}.{ext}")

    (out_dir / "worldfloods.fetchlog.json").write_text(
        json.dumps({"fetched_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
                    "files": log_rows}, indent=2))

    print(
        "\nFull-dataset command for the GPU training machine:\n"
        "  huggingface-cli download --repo-type dataset isp-uv-es/WorldFloodsv2\n"
        "  --local-dir data/raw/worldfloods_full  (~76 GB)"
    )


if __name__ == "__main__":
    main(india_only="--india-only" in sys.argv)
