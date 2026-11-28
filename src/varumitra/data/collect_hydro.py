"""Collect real hydrology series for the district.

Rainfall  : NASA POWER daily precipitation (PRECTOTCORR, MERRA-2
            corrected) - free, keyless, 1981-present.
Discharge : GloFAS global reanalysis river discharge served by the
            Open-Meteo Flood API - free, keyless, 1992-present.

Both feeds are downloaded RAW: fill values (-999) and API nulls are
preserved as NaN and left for the cleaning pipeline (never silently
patched at collection time). Requests are chunked by ~5-year windows
with retry/backoff; every output CSV gets a provenance sidecar.
"""

from __future__ import annotations

import json
import pathlib

import pandas as pd

from .net import get_json, new_session, write_manifest

POWER_URL = "https://power.larc.nasa.gov/api/temporal/daily/point"
FLOOD_URL = "https://flood-api.open-meteo.com/v1/flood"

LICENSES = {
    "nasa_power": "NASA POWER (CC BY 4.0) - MERRA-2 reanalysis, NASA LARC",
    "open_meteo_flood": "Open-Meteo Flood API - GloFAS reanalysis (ECMWF) under CC-BY-4.0",
}


def _date_chunks(start: str, end: str, years: int = 5):
    """Split [start, end] into ~`years`-long ISO date pairs."""
    s, e = pd.Timestamp(start), pd.Timestamp(end)
    cursor = s
    while cursor < e:
        nxt = min(cursor + pd.DateOffset(years=years) - pd.Timedelta(days=1), e)
        yield cursor.date().isoformat(), nxt.date().isoformat()
        cursor = nxt + pd.Timedelta(days=1)


def collect_power_rainfall(session, point, start: str, end: str,
                           parameter: str = "PRECTOTCORR") -> pd.DataFrame:
    """NASA POWER daily precipitation for one grid point -> DataFrame."""
    frames = []
    for chunk_start, chunk_end in _date_chunks(start, end):
        params = {
            "parameters": parameter, "community": "re", "format": "json",
            "latitude": point.lat, "longitude": point.lon,
            "start": chunk_start.replace("-", ""),
            "end": chunk_end.replace("-", ""),
        }
        payload = get_json(session, POWER_URL, params=params, timeout=120)
        series = payload["properties"]["parameter"][parameter]
        rows = [(day, (val if val != -999.0 else None))
                for day, val in series.items()]
        frames.append(pd.DataFrame(rows, columns=["date", "rainfall_mm"]))
    out = pd.concat(frames, ignore_index=True)
    out["date"] = pd.to_datetime(out["date"], format="%Y%m%d", errors="coerce")
    return out.dropna(subset=["date"]).sort_values("date").reset_index(drop=True)


def collect_flood_discharge(session, point, start: str, end: str) -> pd.DataFrame:
    """Open-Meteo Flood API (GloFAS) daily river discharge for one point."""
    frames = []
    for chunk_start, chunk_end in _date_chunks(start, end):
        params = {
            "latitude": point.lat, "longitude": point.lon,
            "daily": "river_discharge",
            "start_date": chunk_start, "end_date": chunk_end,
        }
        payload = get_json(session, FLOOD_URL, params=params, timeout=120)
        daily = payload["daily"]
        rows = [(day, val) for day, val in zip(daily["time"], daily["river_discharge"])]
        frames.append(pd.DataFrame(rows, columns=["date", "discharge_m3s"]))
    out = pd.concat(frames, ignore_index=True)
    out["date"] = pd.to_datetime(out["date"], errors="coerce")
    out["discharge_m3s"] = pd.to_numeric(out["discharge_m3s"], errors="coerce")
    return out.dropna(subset=["date"]).sort_values("date").reset_index(drop=True)


def run(cfg, force: bool = False) -> dict:
    """Collect all hydro points for the configured district."""
    session = new_session()
    out_dir = cfg.paths.raw / "hydro"
    out_dir.mkdir(parents=True, exist_ok=True)
    catalog_rows, outputs = [], []

    for point in cfg.hydro.rainfall_points:
        dest = out_dir / f"rainfall_{point.id}.csv"
        if dest.exists() and not force:
            outputs.append((dest, "skipped (exists)"))
            continue
        df = collect_power_rainfall(session, point, cfg.hydro.rainfall_start,
                                     cfg.hydro.rainfall_end, cfg.hydro.rainfall_parameter)
        df.to_csv(dest, index=False)
        write_manifest(dest, source=POWER_URL, license=LICENSES["nasa_power"],
                       point=point.id, rows=len(df), variable="rainfall_mm")
        catalog_rows.append({"kind": "rainfall", "point": point.id, "file": str(dest),
                             "rows": len(df), "start": str(df.date.min().date()),
                             "end": str(df.date.max().date()),
                             "source": LICENSES["nasa_power"]})
        outputs.append((dest, f"{len(df)} rows"))

    for point in cfg.hydro.discharge_points:
        dest = out_dir / f"discharge_{point.id}.csv"
        if dest.exists() and not force:
            outputs.append((dest, "skipped (exists)"))
            continue
        df = collect_flood_discharge(session, point, cfg.hydro.discharge_start,
                                     cfg.hydro.discharge_end)
        df.to_csv(dest, index=False)
        write_manifest(dest, source=FLOOD_URL, license=LICENSES["open_meteo_flood"],
                       point=point.id, rows=len(df), variable="discharge_m3s")
        catalog_rows.append({"kind": "discharge", "point": point.id, "file": str(dest),
                             "rows": len(df), "start": str(df.date.min().date()),
                             "end": str(df.date.max().date()),
                             "source": LICENSES["open_meteo_flood"]})
        outputs.append((dest, f"{len(df)} rows"))

    catalog_path = cfg.paths.catalog / "hydro_catalog.csv"
    catalog_path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(catalog_rows).to_csv(catalog_path, index=False)
    print(json.dumps({"hydro_collected": outputs}, indent=2, default=str))
    return {"collected": outputs, "catalog": str(catalog_path)}
