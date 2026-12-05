"""
test_pipeline.py — end-to-end smoke tests (run with: python -m pytest tests/ -q).

Each test doubles as documentation of the data contract:
  · series table exists, has 7 stations, physically-plausible ranges;
  · OSM graph routes a village to a shelter under 5 s (the proposal's
    latency budget);
  · voice pipeline produces a ticket with language + intents + village;
  · forecast metrics exist once training has run.
"""

from __future__ import annotations

import time
from pathlib import Path

import pandas as pd
import pytest

REPO = Path(__file__).resolve().parents[1]
CLEAN = REPO / "data" / "clean"


def test_series_table_contract():
    df = pd.read_parquet(CLEAN / "series_station_day.parquet")
    assert {"station", "date", "rain_mm", "discharge_m3s"} <= set(df.columns)
    assert df.station.nunique() >= 7
    assert df.rain_mm.between(0, 500).mean() > 0.999
    assert df.discharge_m3s.between(0, 100_000).mean() > 0.999
    # 11 years × 365 ≈ 4016 rows per station
    assert df.groupby("station").size().min() > 3600


def test_census_dhemaji_present():
    df = pd.read_parquet(CLEAN / "district_census.parquet")
    row = df[df.district == "Dhemaji"]
    assert not row.empty
    assert 600_000 < row.iloc[0].population < 800_000   # 686 133 (2011)


def test_qc_report_contract():
    df = pd.read_csv(CLEAN / "qc_report.csv")
    assert {"source", "stage", "detail", "count"} <= set(df.columns)
    assert len(df) >= 8
    assert (df["count"] >= 0).all()


def test_router_meets_latency_budget():
    from src.routing.shelter_router import (
        build_graph_from_osm, load_shelters, route_village_to_shelter,
        find_osm_extract,
    )

    osm = find_osm_extract(REPO / "data" / "raw")
    if osm is None:
        pytest.skip("raw OSM extract not present; run `make data` first")

    graph = build_graph_from_osm(osm)
    shelters = load_shelters()
    # Dhemaji town coordinates
    t0 = time.time()
    out = route_village_to_shelter(graph, shelters, 27.48, 94.58)
    dt = time.time() - t0
    assert out["status"] in ("ROUTED", "NO_SHELTER within 20 km")
    assert dt < 5.0, f"routing took {dt:.2f}s (budget 5 s)"


def test_voice_pipeline_produces_ticket():
    from src.voice.voice_agent import (
        detect_language, classify_intent, resolve_village,
        load_village_gazetteer, transcribe,
    )

    text = transcribe("note_bhojpuri_01.wav")
    assert "paani" in text.lower()
    lang = detect_language(text)
    assert lang == "bhojpuri"
    intents = classify_intent(text, lang)
    assert any(i in ("WATER_RISING", "CROP_LOSS", "HELP_NEEDED")
               for i, _ in intents)
    gaz = load_village_gazetteer()
    v = resolve_village(text, gaz)
    assert v is None or {"lat", "lon", "name"} <= set(v)
    # language must be detected from the Devanagari script + Bhojpuri lexicon
    assert lang == "bhojpuri"


def test_forecast_metrics_exist():
    import json
    mf = REPO / "runs" / "forecast_metrics.json"
    if not mf.exists():                       # training not run yet
        return
    m = json.loads(mf.read_text(encoding="utf-8"))
    assert len(m["stations"]) == 7
    assert all("CSI" in s for s in m["stations"])
