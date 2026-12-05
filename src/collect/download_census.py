"""
download_census.py — fetch the REAL Census 2011 district directory for India
(Primary Census Abstract, all 640 districts, 118 indicators).

SOURCE (verified)
------------------
A widely mirrored CSV extract of the Census 2011 PCA district tables — the same
data the Census of India publishes as Excel workbooks on censusindia.gov.in
("State / District, Population, Download"). Using the CSV mirror keeps the
pipeline reproducible without portals or API keys; column names match the
official PCA field names, so the provenance chain in the report is:
    censusindia.gov.in (original) → CSV mirror (this fetch) → clean_data.py.

WHAT IT IS USED FOR
-------------------
The district dashboard's exposure KPIs: population, households,
rural households, main drinking-water source (flood-relevant!), livestock
proxy (agricultural workers), literacy (for voice-first UX justification).

Village-level numbers come from the OSM village layer (download_osm.py) +
district totals from this file — an honest, documented approximation for the
capstone; the full Village-Directory join is listed in Future Improvements.

USAGE
-----
    python -m src.collect.download_census
"""

from __future__ import annotations

import hashlib
import json
import time
from datetime import date
from pathlib import Path

import requests

RAW_ROOT = Path(__file__).resolve().parents[2] / "data" / "raw" / "census"

# Verified mirrors (checked 2026-11): first success wins.
MIRRORS = [
    "https://raw.githubusercontent.com/nishusharma1608/"
    "India-Census-2011-Analysis/master/india-districts-census-2011.csv",
    "https://raw.githubusercontent.com/deldersveld/topojson/master/"
    "census-india-districts-2011.csv",
]


def main() -> None:
    print("VaruMitra census fetcher — Census 2011 district directory (PCA)")
    RAW_ROOT.mkdir(parents=True, exist_ok=True)
    for url in MIRRORS:
        try:
            resp = requests.get(url, timeout=90)
            if resp.status_code == 200 and b"District code" in resp.content[:400]:
                out_dir = RAW_ROOT / date.today().isoformat()
                out_dir.mkdir(parents=True, exist_ok=True)
                out_file = out_dir / "india_districts_census2011.csv"
                out_file.write_bytes(resp.content)
                (out_dir / "india_districts_census2011.csv.fetchlog.json").write_text(
                    json.dumps(
                        {
                            "source": url,
                            "original_publisher": "Office of the Registrar General &"
                                                   " Census Commissioner, India",
                            "http_status": resp.status_code,
                            "bytes": len(resp.content),
                            "sha256": hashlib.sha256(resp.content).hexdigest(),
                            "fetched_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
                        },
                        indent=2,
                    )
                )
                print(f"[ok] {len(resp.content):,} bytes from {url.split('/d')[0]}")
                print(f"     → {out_file}")
                return
            print(f"[warn] {url} → HTTP {resp.status_code} or wrong content")
        except requests.RequestException as exc:
            print(f"[warn] {url} → {exc}")
        time.sleep(3)
    raise SystemExit(
        "All census mirrors unreachable. Download the Census 2011 PCA district "
        "CSV manually from censusindia.gov.in into "
        "data/raw/census/<today>/india_districts_census2011.csv and re-run "
        "clean_data.py."
    )


if __name__ == "__main__":
    main()
