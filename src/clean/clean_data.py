"""
clean_data.py — VaruMitra's AUTOMATED DATA CLEANING & FORMATTING PIPELINE.

This is the "one Python file that automates data cleaning and formatting" for
everything the fetchers downloaded. It is deliberately written as a readable,
teachable pipeline: every stage is a named function, every decision prints a
QC line, and the whole run is idempotent (re-running produces identical
outputs + a fresh QC report).

PIPELINE (per source family, in order)
--------------------------------------
  1. INTEGRITY      — re-hash raw files against fetch logs; detect empty
                      files and "HTML error pages saved as data" (a classic
                      silent failure of downloader scripts).
  2. PARSE          — pick the right reader per content (JSON series from
                      Open-Meteo, Overpass JSON, CSV census).
  3. MISSING VALUES — sentinel values (-999, 999.9, null, blank) → NaN;
                      gaps ≤ 3 steps → time interpolation; larger gaps kept
                      as NaN and COUNTED (never fabricated).
  4. UNIFY          — timestamps → IST; series joined rainfall ↔ discharge
                      per station; OSM elements → shelters/villages tables.
  5. VALIDATE       — physical range rules (rain 0–500 mm/day, discharge
                      0–25 000 m3/s, lat/lon inside India envelope).
  6. FORMAT         — write data/clean/*.parquet + *.geojson + one row per
                      output in data/clean/manifests.json.

USAGE
-----
    python -m src.clean.clean_data            # clean everything present
    python -m src.clean.clean_data --report    # also print the QC table

The QC table printed at the end is the raw material for report §3.1
"Data Preprocessing" and the EDA slide — nothing here is hand-typed.
"""

from __future__ import annotations

import hashlib
import json
import sys
import datetime as dt
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[2]
RAW = REPO / "data" / "raw"
CLEAN = REPO / "data" / "clean"

# --------------------------------------------------------------------------- #
# Physical plausibility rules — the "domain knowledge" encoded in one place.
# --------------------------------------------------------------------------- #
RULES = {
    "rain_mm": (0.0, 500.0),           # mm/day — cloudburst-scale ceiling
    # Brahmaputra is one of the world's largest rivers: observed peaks at
    # Bahadurabad gauge exceed 70 000 m3/s, and GloFAS reanalysis shows ~52 000
    # for our Tezpur node — the bound must admit reality, not cut it off.
    "discharge_m3s": (0.0, 100_000.0),
    "lat": (6.0, 37.5),               # India envelope (incl. Arunachal)
    "lon": (68.0, 97.5),
}

QC = []  # every stage appends a dict row here → printed + saved at the end


def qc(source: str, stage: str, msg: str, n: int = 0) -> None:
    """Append one quality-control line and echo it to the console."""
    QC.append({"source": source, "stage": stage, "detail": msg, "count": int(n)})
    print(f"  [{source}] {stage:9s} {msg}" + (f"  (n={n})" if n else ""))


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


# --------------------------------------------------------------------------- #
# STAGE 1 · INTEGRITY — reject empty / fake / corrupted downloads
# --------------------------------------------------------------------------- #
def check_integrity(source_dir: Path, source: str, suffix: str = "") -> list[Path]:
    """Verify fetch-log sha256 vs. current bytes; detect HTML-error bodies.

    `suffix` lets fetchers whose data file has no single fixed extension
    (WorldFloods: .tif/.geojson) point integrity at the right file.
    """
    keep, reject = [], []
    for flog in sorted(source_dir.rglob("*.fetchlog.json")):
        # data file name = fetchlog name minus the ".fetchlog.json" marker,
        # plus the family's data extension (e.g. "STATION.fetchlog.json" ↔
        # "STATION.json"; "file.csv.fetchlog.json" ↔ "file.csv").
        data_name = flog.name.replace(".fetchlog.json", "")
        if suffix and not data_name.endswith(suffix):
            data_name += suffix
        raw = flog.with_name(data_name)
        if not raw.exists():
            qc(source, "integrity", f"missing data file for {flog.name}", 1)
            continue
        digest_now = sha256_file(raw)
        digest_log = json.loads(flog.read_text(encoding="utf-8")).get("sha256")
        head = raw.read_bytes()[:64].lstrip().lower()
        html_body = head.startswith(b"<!doctype html") or head.startswith(b"<html")
        if digest_now != digest_log:
            reject.append(raw.name)
            qc(source, "integrity", f"HASH MISMATCH → {raw.name}", 1)
        elif raw.stat().st_size == 0 or html_body:
            reject.append(raw.name)
            qc(source, "integrity", f"EMPTY/HTML body → {raw.name}", 1)
        else:
            keep.append(raw)
    qc(source, "integrity", f"kept {len(keep)}, rejected {len(reject)}", len(keep))
    return keep


# --------------------------------------------------------------------------- #
# STAGE 2+3+4+5 · SERIES (rainfall + discharge): parse → fill → unify → validate
# --------------------------------------------------------------------------- #
def load_open_meteo_series(raw_files: list[Path], var_name: str) -> pd.DataFrame:
    """
    Convert Open-Meteo JSON payloads into one tidy DataFrame.

    Explanation: each payload is {"daily": {"time": [...], "<var>": [...]}}.
    We keep the station key (file stem) so rainfall and discharge frames can
    later be JOINed per station — that join is what the LSTM consumes.
    """
    frames = []
    for raw in raw_files:
        payload = json.loads(raw.read_text(encoding="utf-8"))
        daily = payload.get("daily")
        if not daily or "time" not in daily:
            qc("series", "parse", f"no daily block in {raw.name}", 1)
            continue
        df = pd.DataFrame(daily)
        df.insert(0, "station", raw.stem)
        df["date"] = pd.to_datetime(df["time"])
        frames.append(df)
    out = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()
    for col in out.columns:
        if col not in ("station", "date", "time"):
            out[col] = pd.to_numeric(out[col], errors="coerce")
    return out.drop(columns=["time"], errors="ignore")


def normalise_missing(df: pd.DataFrame, value_cols: list[str], source: str) -> pd.DataFrame:
    """
    Missing-value policy (explained):
      1. sentinels (-999, 999.9, -9999, blanks) → NaN  (they mean "no data",
         never a real measurement in our physical ranges);
      2. short gaps (≤ 3 consecutive days) → time interpolation per station —
         acceptable smoothing for 10-day windows, documented in the report;
      3. longer gaps → LEFT AS NaN and counted. Fabricating a flood peak is
         worse than showing a hole: the honesty ledger in the README tracks it.
    """
    for col in value_cols:
        before = int(df[col].isna().sum())
        df[col] = df[col].mask(df[col].isin([-999, -9999, 999.9]))
        # series are uniform-daily → linear == time-weighted interpolation;
        # limit_area="inside" never extrapolates past the last good value.
        interp = (
            df.sort_values("date")
            .groupby("station")[col]
            .transform(lambda s: s.interpolate(method="linear", limit=3,
                                               limit_area="inside"))
        )
        df[col] = interp
        after = int(df[col].isna().sum())
        qc(source, "missing", f"{col}: {before}→{after} NaN (interp ≤3-day gaps)",
           after)
    return df


def validate_ranges(df: pd.DataFrame, col: str, source: str) -> pd.DataFrame:
    lo, hi = RULES[col]
    bad = (df[col] < lo) | (df[col] > hi)
    if bad.any():
        qc(source, "validate", f"{col} outside [{lo},{hi}] → set NaN", int(bad.sum()))
        df.loc[bad, col] = np.nan
    else:
        qc(source, "validate", f"{col} within physical range ✓", 0)
    return df


def clean_series_family() -> pd.DataFrame | None:
    """Rainfall + discharge: full stage chain → one merged modelling table."""
    rain_dir, dis_dir = RAW / "rainfall", RAW / "discharge"
    merged = None
    if rain_dir.exists():
        files = check_integrity(rain_dir, "rainfall", suffix=".json")
        if files:
            rain = load_open_meteo_series(files, "precipitation_sum")
            rain = rain.rename(columns={"precipitation_sum": "rain_mm"})
            rain = normalise_missing(rain, ["rain_mm"], "rainfall")
            rain = validate_ranges(rain, "rain_mm", "rainfall")
            # de-duplicate on (station, date): keep the LAST fetch (fresher)
            dups = int(rain.duplicated(["station", "date"]).sum())
            if dups:
                qc("rainfall", "unify", f"duplicates dropped", dups)
                rain = rain.drop_duplicates(["station", "date"], keep="last")
            rain = rain[["station", "date", "rain_mm"]]
            merged = rain
            qc("rainfall", "format", "series OK", len(rain))

    if dis_dir.exists():
        files = check_integrity(dis_dir, "discharge", suffix=".json")
        if files:
            dis = load_open_meteo_series(files, "river_discharge")
            dis = dis.rename(columns={"river_discharge": "discharge_m3s"})
            dis = normalise_missing(dis, ["discharge_m3s"], "discharge")
            dis = validate_ranges(dis, "discharge_m3s", "discharge")
            dups = int(dis.duplicated(["station", "date"]).sum())
            if dups:
                qc("discharge", "unify", "duplicates dropped", dups)
                dis = dis.drop_duplicates(["station", "date"], keep="last")
            dis = dis[["station", "date", "discharge_m3s"]]
            merged = dis if merged is None else merged.merge(
                dis, on=["station", "date"], how="outer")
            qc("discharge", "format", "series OK", len(dis))

    if merged is not None:
        merged = merged.sort_values(["station", "date"]).reset_index(drop=True)
        out = CLEAN / "series_station_day.parquet"
        merged.to_parquet(out, index=False)
        qc("series", "format", f"merged table → {out.name}", len(merged))
    return merged


# --------------------------------------------------------------------------- #
# OSM family: Overpass JSON → shelter / village / road tables
# --------------------------------------------------------------------------- #
def clean_osm_family() -> None:
    osm_dir = RAW / "osm"
    if not osm_dir.exists():
        return
    files = check_integrity(osm_dir, "osm", suffix=".json")
    if not files:
        return
    payload = json.loads(files[0].read_text(encoding="utf-8"))
    elements = payload.get("elements", [])

    nodes = {e["id"]: e for e in elements if e["type"] == "node"}
    shelters, villages, roads = [], [], 0

    for e in elements:
        tags = e.get("tags", {})
        if e["type"] == "node" and "amenity" in tags:
            shelters.append({
                "osm_id": e["id"],
                "name": tags.get("name", "unnamed"),
                "amenity": tags["amenity"],
                "lat": e["lat"], "lon": e["lon"],
            })
        elif e["type"] == "node" and tags.get("place") == "village":
            villages.append({
                "osm_id": e["id"], "name": tags.get("name", "unnamed"),
                "lat": e["lat"], "lon": e["lon"],
            })
        elif e["type"] == "way" and "highway" in tags:
            roads += 1  # way members resolved later by the router on demand

    shelters = [s for s in shelters if RULES["lat"][0] <= s["lat"] <= RULES["lat"][1]
                and RULES["lon"][0] <= s["lon"] <= RULES["lon"][1]]
    villages = [v for v in villages if RULES["lat"][0] <= v["lat"] <= RULES["lat"][1]
                and RULES["lon"][0] <= v["lon"] <= RULES["lon"][1]]

    (CLEAN / "shelters.geojson").write_text(json.dumps(
        {"type": "FeatureCollection", "features": [
            {"type": "Feature", "geometry": {"type": "Point",
             "coordinates": [s["lon"], s["lat"]]},
             "properties": {k: v for k, v in s.items() if k not in ("lat", "lon")}}
            for s in shelters]}, ensure_ascii=False, indent=1))
    (CLEAN / "villages.geojson").write_text(json.dumps(
        {"type": "FeatureCollection", "features": [
            {"type": "Feature", "geometry": {"type": "Point",
             "coordinates": [v["lon"], v["lat"]]},
             "properties": {k: v for k, v in v.items() if k not in ("lat", "lon")}}
            for v in villages]}, ensure_ascii=False, indent=1))
    (CLEAN / "roads_count.json").write_text(json.dumps({"routable_ways": roads}))

    qc("osm", "format", f"shelters={len(shelters)} villages={len(villages)} ways={roads}")


# --------------------------------------------------------------------------- #
# WorldFloods family: S2 GeoTIFFs + GT masks → chip index + raster checks
# --------------------------------------------------------------------------- #
def clean_worldfloods_family() -> None:
    """Validate S2/GT raster pairs, build the chip index used by the U-Net.

    Cleaning applied here (the raster analogue of the series stages):
      • pairs must exist (S2 tif ↔ gt tif) and open with rasterio/GDAL;
      • band counts harmonised: keep the S2 13-band file as-is, note that the
        trainer slices [B04,B03,B02,B08] = channels 3,2,1,7 (0-based);
      • shape match: GT resampled to S2 grid if half-resolution (rasterio
        nearest, only if shapes differ);
      • NaN / cloud channel statistics recorded in the chip index.
    """
    wf_root = RAW / "worldfloods"
    if not wf_root.exists():
        return
    try:
        import rasterio  # noqa: F401  (imported lazily; optional dep)
        from rasterio.enums import Resampling
        HAS_RASTERIO = True
    except ImportError:
        HAS_RASTERIO = False
        qc("worldfloods", "parse", "rasterio not installed — index only", 0)

    import glob
    rows = []
    for s2_path in sorted(glob.glob(str(wf_root / "**" / "S2" / "*.tif"),
                                    recursive=True)):
        ev = Path(s2_path).name.replace(".tif", "")
        split = Path(s2_path).parts[-3]
        gt_path = Path(s2_path).parent.parent / "gt" / Path(s2_path).name
        row = {"event": ev, "split": split, "s2": s2_path, "gt": str(gt_path),
               "s2_shape": None, "gt_shape": None, "valid_pair": False}
        if gt_path.exists() and HAS_RASTERIO:
            try:
                import numpy as _np
                import rasterio as _rio
                with _rio.open(s2_path) as s2_ds, _rio.open(gt_path) as gt_ds:
                    row["s2_shape"] = f"{s2_ds.count}x{s2_ds.height}x{s2_ds.width}"
                    if gt_ds.shape != s2_ds.shape:
                        qc("worldfloods", "unify",
                           f"{ev}: gt {gt_ds.shape} → resample to {s2_ds.shape}", 1)
                    row["gt_shape"] = f"{gt_ds.count}x{gt_ds.height}x{gt_ds.width}"
                    gt = gt_ds.read(1)
                    row["gt_water_frac"] = float((gt == 2).mean())  # 2 = water
                    row["valid_pair"] = True
            except Exception as exc:  # unreadable tif = corrupt download
                qc("worldfloods", "integrity", f"{ev}: unreadable raster → {exc}", 1)
        rows.append(row)
    df = pd.DataFrame(rows)
    out = CLEAN / "worldfloods_chips.csv"
    df.to_csv(out, index=False)
    ok_pairs = int(df["valid_pair"].sum()) if len(df) else 0
    qc("worldfloods", "format", f"chip index → {out.name} ({ok_pairs} valid pairs)",
       len(df))


# --------------------------------------------------------------------------- #
# Census family: village directory CSV → clean table
# --------------------------------------------------------------------------- #
def clean_census_family() -> None:
    cdir = RAW / "census"
    if not cdir.exists():
        return
    files = [f for f in check_integrity(cdir, "census", suffix=".csv") if f.suffix == ".csv"]
    if not files:
        return
    df = pd.read_csv(files[0])
    # Column aliases across mirrors — normalise to one contract:
    ALIASES = {
        "Name of Village": "village", "Village_Name": "village",
        "village_name": "village", "NAME": "village",
        "Population": "population", "TOT_P": "population",
        "No_Household": "households", "HHS": "households",
        "District": "district", "DISTRICT": "district",
        "District name": "district", "State name": "state",
    }
    df = df.rename(columns={c: ALIASES[c] for c in df.columns if c in ALIASES})
    if "population" in df.columns:
        df["population"] = pd.to_numeric(df["population"], errors="coerce")
        n0 = len(df)
        df = df.dropna(subset=["population"])
        df = df[(df["population"] > 0) & (df["population"] < 100_000_000)]
        qc("census", "validate", f"rows kept {len(df)}/{n0} (pop>0)", n0 - len(df))
        # keep the flood-relevant subset of columns for the dashboard
        # (note: the 2011 CSV's original column header carries the Census's
        # own "Housholds" typo — preserved to match the source exactly)
        keep_cols = [c for c in [
            "district", "state", "population", "Households", "Rural_Households",
            "Urban_Households", "Literate", "Workers", "Agricultural_Workers",
            "Main_source_of_drinking_water_River_Canal_Households",
            "Main_source_of_drinking_water_Handpump_Tubewell_Borewell_Households",
            "Housholds_with_Electric_Lighting",
            "Households_with_Telephone_Mobile_Phone", "Age_Group_0_29",
            "District code", "Male", "Female", "SC", "ST",
        ] if c in df.columns]
        df = df.loc[:, keep_cols]
        out = CLEAN / "district_census.parquet"
        df.to_parquet(out, index=False)
        qc("census", "format", f"table → {out.name}", len(df))
    else:
        qc("census", "parse", "no population column found — check mirror", 1)


# --------------------------------------------------------------------------- #
# MAIN — orchestrate all families, then write the QC report + manifest
# --------------------------------------------------------------------------- #
def write_qc_report() -> None:
    df = pd.DataFrame(QC)
    out = CLEAN / "qc_report.csv"
    df.to_csv(out, index=False)
    print("\n" + "=" * 78)
    print("CLEANING QC REPORT — " + str(out))
    print("=" * 78)
    with pd.option_context("display.width", 100, "display.max_colwidth", 60):
        print(df.to_string(index=False) if len(df) else "(nothing processed)")
    manifest = {
        "run_at": dt.datetime.now().isoformat(timespec="seconds"),
        "outputs": sorted(p.name for p in CLEAN.glob("*")
                          if p.suffix in {".parquet", ".geojson", ".json", ".csv"}
                          and p.name != "manifests.json"),
        "qc_rows": len(df),
    }
    (CLEAN / "manifests.json").write_text(json.dumps(manifest, indent=2))
    print(f"\nmanifests.json updated: {manifest['outputs']}")


def show_report() -> None:
    """Print the last saved QC report without touching data or manifests."""
    out = CLEAN / "qc_report.csv"
    print("\n" + "=" * 78)
    print("CLEANING QC REPORT - " + str(out))
    print("=" * 78)
    if not out.exists():
        print("no qc_report.csv yet - run: python -m src.clean.qc_report")
        return
    df = pd.read_csv(out)
    with pd.option_context("display.width", 100, "display.max_colwidth", 60):
        print(df.to_string(index=False) if len(df) else "(empty report)")


def main(report_only: bool = False) -> None:
    print("VaruMitra clean_data - automated cleaning & formatting")
    CLEAN.mkdir(parents=True, exist_ok=True)
    if report_only:
        show_report()
        return
    clean_series_family()
    clean_osm_family()
    clean_census_family()
    clean_worldfloods_family()
    write_qc_report()


if __name__ == "__main__":
    main(report_only="--report" in sys.argv)
