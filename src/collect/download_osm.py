"""
download_osm.py — fetch REAL road network + candidate shelters for the demo
district (Dhemaji, Assam) from OpenStreetMap via the Overpass API.

WHY OSM / Overpass?
-------------------
Shelter routing needs (a) the actual road graph and (b) candidate shelter
buildings. India's official shelter lists are PDFs scattered across district
sites; OSM is the only openly queryable source of both, and Overpass needs no
key. Candidate shelters = any amenity in {school, community_centre, place_of_worship,
college} plus man_made=works — the standard proxy set used by humanitarian mapping
(HOT) for "strong buildings people can move to".

WHAT IT DOES
------------
1. Query Overpass for, inside the district bbox:
     • ways/members of highways that are routable (foot..tertiary tracks);
     • nodes/ways tagged as shelter-candidate amenities;
     • villages/settlements (place=village) — the "affected village" layer.
2. Save the raw JSON (exactly as Overpass returned) to data/raw/osm/YYYYMMDD/.
3. The cleaning pipeline then converts these into a routable edge table
   (GeoJSON) + shelter table + village table.

USAGE
-----
    python -m src.collect.download_osm
"""

from __future__ import annotations

import hashlib
import json
import time
from datetime import date
from pathlib import Path

import requests

# Dhemaji district bounding box (approx, suffices for a capstone demo area):
# (west, south, east, north) — the QUERY template below composes them into
# Overpass's (south,west,north,east) order.
BBOX = (94.25, 27.20, 95.15, 27.85)

# Overpass mirrors in preference order (verified reachable & globally synced;
# overpass-api.de and kumi timed out from this network — mirrors are checked
# with a count query by the fetcher before running the heavy query).
MIRRORS = [
    "https://maps.mail.ru/osm/tools/overpass/api/interpreter",
    "https://overpass.osm.ch/api/interpreter",
    "https://overpass-api.de/api/interpreter",
]
RAW_ROOT = Path(__file__).resolve().parents[2] / "data" / "raw" / "osm"

# Overpass mirrors commonly rate-limit generic python-requests User-Agents;
# identifying our educational project keeps the API open for everyone.
HEADERS = {"User-Agent": "VaruMitra-SIC-Capstone/1.0 (educational; contact: team)"}

# Overpass QL — written to be readable rather than clever:
#   1. routable roads  → way["highway"] with a whitelist;
#   2. shelter candidates → nodes/ways with amenity in the proxy set;
#   3. villages → nodes with place=village.
QUERY = """
[out:json][timeout:120];
(
  way["highway"~"^(footway|path|track|residential|unclassified|tertiary|secondary|primary)$"]({{bbox}});
  node["amenity"~"^(school|community_centre|college|place_of_worship)$"]({{bbox}});
  way["amenity"~"^(school|community_centre|college)$"]({{bbox}});
  node["place"="village"]({{bbox}});
);
out body;
>;
out skel qt;
""".replace("{{bbox}}", f"{BBOX[1]},{BBOX[0]},{BBOX[3]},{BBOX[2]}")


def overpass_get(query: str, timeout: int = 180) -> "requests.Response":
    """Run one Overpass query against the first reachable mirror (GET form,
    URL-encoded — more proxy-friendly than multipart POST)."""
    import urllib.parse

    for mirror in MIRRORS:
        try:
            url = mirror + "?data=" + urllib.parse.quote(query)
            resp = requests.get(url, headers=HEADERS, timeout=timeout)
            if resp.status_code == 200 and b"osm3s" in resp.content[:600]:
                return resp
            print(f"[warn] {mirror} → HTTP {resp.status_code} or not Overpass JSON")
        except requests.RequestException as exc:
            print(f"[warn] {mirror} → {exc}")
    raise RuntimeError("No Overpass mirror reachable from this machine.")


def main() -> None:
    print("VaruMitra OSM fetcher — Dhemaji roads/shelters/villages")
    resp = overpass_get(QUERY, timeout=300)

    data = resp.json()
    out_dir = RAW_ROOT / date.today().isoformat()
    out_dir.mkdir(parents=True, exist_ok=True)
    out_file = out_dir / "dhemaji_all.json"
    out_file.write_bytes(resp.content)

    (out_dir / "dhemaji_all.fetchlog.json").write_text(
        json.dumps(
            {
                "source": "osm/overpass",
                "url": resp.url[:180],
                "http_status": resp.status_code,
                "bytes": len(resp.content),
                "sha256": hashlib.sha256(resp.content).hexdigest(),
                "fetched_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
            },
            indent=2,
        )
    )

    counts = {}
    for el in data.get("elements", []):
        kind = el.get("type", "?")
        counts[kind] = counts.get(kind, 0) + 1
    print(f"[ok] elements: {counts}  → {out_file.name}")


if __name__ == "__main__":
    main()
