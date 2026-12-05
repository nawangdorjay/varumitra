"""
qc_report.py - audit the shipped data/clean tables and write qc_report.csv.

This is the cheap, read-only counterpart of clean_data.py: it never rewrites
the cleaned tables, only the report + manifest metadata. Use it to refresh
the QC evidence on a machine that received data/clean without the raw files.

Run:  python -m src.clean.qc_report
"""

from __future__ import annotations

import datetime as dt
import json
from pathlib import Path

import pandas as pd

REPO = Path(__file__).resolve().parents[2]
CLEAN = REPO / "data" / "clean"

ROWS: list[dict] = []

RAIN_RANGE = (0.0, 500.0)          # mm/day, physical sanity band
DISCHARGE_RANGE = (0.0, 100_000.0)  # m3/s, physical sanity band


def add(source: str, stage: str, detail: str, count: int = 0) -> None:
    ROWS.append({"source": source, "stage": stage,
                 "detail": detail, "count": int(count)})
    print(f"  [{source}] {stage:9s} {detail}" + (f"  (n={count})" if count else ""))


def audit_series() -> None:
    path = CLEAN / "series_station_day.parquet"
    if not path.exists():
        add("series", "missing", "series_station_day.parquet absent", 1)
        return
    df = pd.read_parquet(path)
    add("series", "format",
        f"{len(df):,} rows across {df.station.nunique()} stations", len(df))
    add("series", "range",
        f"{df.date.min().date()} to {df.date.max().date()}", df.date.nunique())

    rain_bad = int((df.rain_mm.notna()
                    & ~df.rain_mm.between(*RAIN_RANGE)).sum())
    add("series", "validate", f"rain outside 0-500 mm/day: {rain_bad}", rain_bad)
    dis_bad = int((df.discharge_m3s.notna()
                   & ~df.discharge_m3s.between(*DISCHARGE_RANGE)).sum())
    add("series", "validate",
        f"discharge outside 0-100000 m3/s: {dis_bad}", dis_bad)

    missing = int(df[["rain_mm", "discharge_m3s"]].isna().sum().sum())
    add("series", "missing", f"NaN cells in rain/discharge: {missing}", missing)

    dups = int(df.duplicated(["station", "date"]).sum())
    add("series", "unify", f"duplicate station-day rows: {dups}", dups)


def audit_census() -> None:
    path = CLEAN / "district_census.parquet"
    if not path.exists():
        add("census", "missing", "district_census.parquet absent", 1)
        return
    df = pd.read_parquet(path)
    detail = f"{len(df):,} districts"
    row = df[df["district"].astype(str).str.lower() == "dhemaji"]
    if not row.empty:
        detail += f"; Dhemaji population {int(row.iloc[0]['population']):,}"
    add("census", "format", detail, len(df))


def audit_geo() -> None:
    for name, source in (("villages.geojson", "villages"),
                         ("shelters.geojson", "shelters")):
        path = CLEAN / name
        if not path.exists():
            add(source, "missing", f"{name} absent", 1)
            continue
        features = json.loads(path.read_text(encoding="utf-8"))["features"]
        bad = sum(1 for f in features
                  if not f.get("geometry", {}).get("coordinates"))
        add(source, "format", f"{len(features)} features with coordinates",
            len(features))
        if bad:
            add(source, "validate", f"features without coordinates: {bad}", bad)


def audit_roads() -> None:
    path = CLEAN / "roads_count.json"
    if not path.exists():
        add("osm", "missing", "roads_count.json absent", 1)
        return
    ways = int(json.loads(path.read_text(encoding="utf-8"))["routable_ways"])
    add("osm", "format", f"{ways:,} routable ways", ways)


def audit_chips() -> None:
    path = CLEAN / "worldfloods_chips.csv"
    if not path.exists():
        add("worldfloods", "missing", "worldfloods_chips.csv absent", 1)
        return
    df = pd.read_csv(path)
    add("worldfloods", "format", f"{len(df)} chip pairs indexed", len(df))
    if "valid_pair" in df.columns:
        valid = int(df["valid_pair"].sum())
        add("worldfloods", "validate", f"valid S2/GT pairs: {valid}/{len(df)}",
            valid)


def write_report() -> None:
    df = pd.DataFrame(ROWS, columns=["source", "stage", "detail", "count"])
    out = CLEAN / "qc_report.csv"
    df.to_csv(out, index=False)

    manifest_path = CLEAN / "manifests.json"
    manifest = {}
    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["run_at"] = dt.datetime.now().isoformat(timespec="seconds")
    manifest["outputs"] = sorted(
        p.name for p in CLEAN.glob("*")
        if p.suffix in {".parquet", ".geojson", ".json", ".csv"}
        and p.name != "manifests.json")
    manifest["qc_rows"] = len(df)
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    print("\n" + "=" * 70)
    print(f"QC REPORT - {out}")
    print("=" * 70)
    with pd.option_context("display.width", 110, "display.max_colwidth", 60):
        print(df.to_string(index=False))
    print(f"\nmanifests.json updated: {len(df)} QC rows")


def main() -> None:
    print("VaruMitra clean_data - audit of the shipped clean tables")
    CLEAN.mkdir(parents=True, exist_ok=True)
    audit_series()
    audit_census()
    audit_geo()
    audit_roads()
    audit_chips()
    write_report()


if __name__ == "__main__":
    main()
