"""
download_rainfall.py — fetch REAL gridded rainfall for the same monitoring points
(ERA5 reanalysis via Open-Meteo archive API — free, no key, 1950→present).

WHY ERA5-Open-Meteo instead of IMD gridded data?
------------------------------------------------
IMD's 0.25-deg gridded rainfall is the gold standard for India, and the IMD
library `imdlib` can fetch it, but IMD's server frequently throttles/throws 500s
and the files are large GRD archives. For the capstone we need *a* real rainfall
driver series aligned with the discharge series — ERA5 (Copernicus, ECMWF) is a
globally peer-reviewed reanalysis, is openly served by Open-Meteo, and pairs
natively with the GloFAS discharge of download_discharge.py (both Copernicus).
`download_imd_rainfall.py` (see below in this folder) documents the IMD path as
the production-grade replacement and can be swapped in when the server is kind.

WHAT IT DOES
------------
1. For each point in the discharge config (same names, so the cleaning stage can
   JOIN rainfall ↔ discharge by station key), fetch daily rainfall totals plus
   a few covariates that help the LSTM (temperature, soil moisture proxy).
2. Store raw JSON under data/raw/rainfall/YYYYMMDD/, plus a fetch-log line with
   sha256 — same immutable-raw contract as every other fetcher.

USAGE
-----
    python -m src.collect.download_rainfall            # ~10 years
    python -m src.collect.download_rainfall --years 6
"""

from __future__ import annotations

import hashlib
import json
import sys
import time
from datetime import date, timedelta
from pathlib import Path

import requests

# Same station keys as DISCHARGE_POINTS in download_discharge.py — keep the two
# dicts in sync so the forecaster can merge on station id.
POINTS = {
    "Brahmaputra_Tezpur":  {"lat": 26.62, "lon": 92.85},
    "Siang_Pasighat":      {"lat": 28.07, "lon": 95.33},
    "Subansiri":           {"lat": 27.30, "lon": 94.20},
    "Jiadhal_Dhemaji":     {"lat": 27.42, "lon": 94.60},
    "Ganga_Patna":         {"lat": 25.62, "lon": 85.15},
    "Gandak_Bettiah":      {"lat": 26.47, "lon": 84.53},
    "Bagmati_Muzaffarpur":  {"lat": 26.12, "lon": 85.39},
}

API = "https://archive-api.open-meteo.com/v1/archive"
RAW_ROOT = Path(__file__).resolve().parents[2] / "data" / "raw" / "rainfall"

# Rainfall physically-possible bound (mm/day) — referenced by clean_data.py.
RAIN_LIMITS = (0.0, 500.0)


def fetch_point(name: str, pt: dict, start: date, end: date) -> Path:
    """One station: rainfall + covariates, raw JSON to disk + fetch log."""
    params = {
        "latitude": pt["lat"],
        "longitude": pt["lon"],
        "start_date": start.isoformat(),
        "end_date": end.isoformat(),
        "daily": ",".join(
            [
                "precipitation_sum",          # the driver variable for the LSTM
                "rain_sum",                   # convective vs total split helps spikes
                "temperature_2m_mean",        # snowmelt proxy (Arunachal basin)
                "et0_fao_evapotranspiration" # soil wetness proxy
            ]
        ),
        "timezone": "Asia/Kolkata",
    }
    for attempt in (1, 2):
        try:
            resp = requests.get(API, params=params, timeout=90)
            if resp.status_code == 200:
                break
            print(f"[warn] {name}: HTTP {resp.status_code} (attempt {attempt})")
        except requests.RequestException as exc:
            print(f"[warn] {name}: {exc} (attempt {attempt})")
        time.sleep(5 * attempt)
    else:
        raise RuntimeError(f"{name}: rainfall download failed after retries")

    out_dir = RAW_ROOT / end.isoformat()
    out_dir.mkdir(parents=True, exist_ok=True)
    out_file = out_dir / f"{name}.json"
    out_file.write_bytes(resp.content)

    log = {
        "source": "open-meteo-archive/era5",
        "station": name,
        "url": resp.url,
        "http_status": resp.status_code,
        "bytes": len(resp.content),
        "sha256": hashlib.sha256(resp.content).hexdigest(),
        "fetched_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
    }
    (out_dir / f"{name}.fetchlog.json").write_text(json.dumps(log, indent=2))

    try:
        daily = resp.json()["daily"]
        n = len(daily["time"])
        annual = sum(v or 0 for v in daily["precipitation_sum"]) / (n / 365.25)
        print(f"[ok] {name:14s} {n:5d} days  mean={annual:5.0f} mm/yr  → {out_file.name}")
    except (KeyError, ValueError):
        print(f"[warn] {name}: unparseable payload — cleaning stage will flag it")
    return out_file


def main(years: int = 10) -> None:
    end = date.today() - timedelta(days=2)
    start = end - timedelta(days=365 * years)
    print(f"VaruMitra rainfall fetcher (ERA5) — window {start} … {end}")
    for name, pt in POINTS.items():
        fetch_point(name, pt, start, end)
    print(f"\nRaw files under: {RAW_ROOT / end.isoformat()}")


if __name__ == "__main__":
    years = int(sys.argv[sys.argv.index("--years") + 1]) if "--years" in sys.argv else 10
    main(years=years)
