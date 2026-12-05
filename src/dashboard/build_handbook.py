"""
build_handbook.py — the VaruMitra Handbook: the ONE document that explains
every module of the codebase, the data dictionary, and operations — written
for (a) a teammate joining the project, (b) the instructor auditing the
repo, (c) a district officer deploying it. "All code with explanation" lives
here plus the in-file docstrings it points to.
"""

from __future__ import annotations

import json
from pathlib import Path

from docx import Document

from src.dashboard.doc_helpers import (
    H1, H2, H3, P, BUL, IMG, TBL, COVER_PAGE,
)

REPO = Path(__file__).resolve().parents[2]
OUT = REPO / "deliverables" / "VaruMitra_Handbook.docx"
FIG = REPO / "figures"

F = json.loads((REPO / "runs" / "forecast_metrics.json").read_text(encoding="utf-8"))
avg_csi = sum(s["CSI"] for s in F["stations"]) / len(F["stations"])


def main() -> None:
    doc = Document()
    COVER_PAGE(doc, "VaruMitra — Project Handbook",
               "Code, data and operations explained · v1.0")

    # ===================== 1. ORIENTATION ================================== #
    H1(doc, "1. What VaruMitra is (5 minutes)")
    P(doc, "VaruMitra watches rivers, sees floods from satellites, speaks "
           "local languages and routes families to safety — on 100% public "
           "data, reproducible end to end. The five capabilities: flood eye "
           "(U-Net water masks), river brain (72 h LSTM danger forecast), "
           "voice companion (Hindi/Assamese/Bhojpuri), safe-route router "
           "(OSM + flood mask), district dashboard.")
    IMG(doc, FIG / "fig_architecture.png", w=6.3,
        caption="The layers you will meet in the repo")
    TBL(doc, ["Folder", "What lives there"], [
        ["src/collect/", "One downloader per public source (+ fetch logs)"],
        ["src/clean/", "clean_data.py — THE automated cleaning pipeline"],
        ["src/models/", "U-Net, LSTM, and their training harnesses"],
        ["src/routing/", "Shelter router (graph + flood masking)"],
        ["src/voice/", "Voice agent (language, intent, tickets)"],
        ["src/serving/", "FastAPI service exposing all capabilities"],
        ["src/dashboard/", "Demo payload builder, deck + document builders"],
        ["data/raw|clean/", "Immutable raw layer → validated clean layer"],
        ["runs/", "Real metrics JSONs + checkpoints (the evidence!)"],
        ["deliverables/", "The official-template documents you are reading"],
        ["_archive_full_run/", "First full training build (metrics provenance)"],
    ])

    # ===================== 2. QUICKSTART =================================== #
    H1(doc, "2. Quickstart (15 minutes to first numbers)")
    P(doc, "Every command is idempotent and prints its own explanation:")
    TBL(doc, ["Step", "Command", "What happens"], [
        ["Install", "pip install -r requirements.txt",
         "torch, rasterio, fastapi, openpyxl, python-docx, python-pptx…"],
        ["Collect", "python -m src.collect.download_discharge",
         "7 real stations × 11 years of river discharge (GloFAS) → data/raw"],
        ["Collect", "python -m src.collect.download_rainfall",
         "ERA5 rainfall for the same 7 points"],
        ["Collect", "python -m src.collect.download_osm",
         "Dhemaji roads/shelters/villages from OpenStreetMap"],
        ["Collect", "python -m src.collect.download_worldfloods",
         "Sentinel-2 events incl. the 4 India Fani events"],
        ["Collect", "python -m src.collect.download_census",
         "Census 2011 district directory (640 districts)"],
        ["Clean", "python -m src.clean.clean_data",
         "Integrity → missing → unify → validate → format + QC report"],
        ["Train", "python -m src.models.train_forecast",
         f"LSTM on real series → runs/forecast_metrics.json (CSI "
         f"{avg_csi:.2f} avg)"],
        ["Train", "python -m src.models.train_segmentation",
         "U-Net on the S2 events (sample protocol; --full for GPU)"],
        ["Test", "python -m pytest tests/ -q",
         "Data contracts + router latency + voice pipeline"],
        ["Serve", "uvicorn src.serving.api:app",
         "One service: /segment /forecast /route /report-voice /dashboard"],
    ])

    # ===================== 3. MODULE-BY-MODULE ============================== #
    H1(doc, "3. Every module, explained")
    H2(doc, "3.1 Data collection — src/collect/")
    P(doc, "One file per source, all following the same contract: write raw "
           "bytes exactly as received (immutable), write a fetch-log JSON "
           "(URL, HTTP status, bytes, sha256), never retry-storm. The "
           "cleaner TRUSTS those sha256s — if the hash mismatches, the file "
           "is rejected.")
    BUL(doc, [
        "download_discharge.py — GloFAS discharge via the Open-Meteo Flood "
        "API. The 7 stations were probed empirically: lat/lon must sit on "
        "the channel grid node (small offsets return tiny tributary values "
        "— the handbook's favourite war story).",
        "download_rainfall.py — ERA5 rainfall + covariates, same 7 points, "
        "same station keys so the cleaner can join them.",
        "download_osm.py — Overpass with three mirrors + a polite User-Agent; "
        "routable roads, shelter-candidate amenities, villages.",
        "download_worldfloods.py — the 509-event index from HuggingFace; "
        "geocodes every event's UTM bounds to lat/lon to FIND the India "
        "events (the four Cyclone-Fani Odisha events) and downloads them "
        "with masks + flood polygons.",
        "download_census.py — Census 2011 district directory; the "
        "provenance chain is documented in-file (censusindia.gov.in → CSV "
        "mirror).",
        "download_imd_rainfall.py — the IMD production path via imdlib, "
        "documented swap-in for ERA5.",
    ])
    H2(doc, "3.2 Data cleaning — src/clean/clean_data.py (the star)")
    P(doc, "The automated cleaner is deliberately one readable file. Six "
           "stages, each appending to a QC report:")
    TBL(doc, ["Stage", "What it does", "Why"], [
        ["1 integrity", "re-hash raw files vs fetch logs; reject empty and "
         "HTML-error bodies", "a failed download that saved an error page is "
         "the classic silent bug"],
        ["2 parse", "right reader per magic bytes", "never parse by "
         "extension"],
        ["3 missing", "sentinels (−999/999.9) → NaN; interpolate gaps ≤3 "
         "days only; longer gaps stay NaN and are COUNTED",
         "fabricating a flood peak is worse than showing a hole"],
        ["4 unify", "IST timestamps; rainfall ↔ discharge join; OSM → "
         "shelter/village tables; rasters → chip index",
         "one modelling table + clean GeoJSON contracts"],
        ["5 validate", "physical ranges (rain 0-500; discharge 0-100k; "
         "India lat/lon envelope)", "the Brahmaputra's real 52,844 m³/s peak "
         "taught us the first 25k ceiling was wrong — domains must be "
         "learned, not guessed"],
        ["6 format", "Parquet + GeoJSON + manifests.json + qc_report.csv",
         "typed, compressible, self-describing outputs"],
    ])
    P(doc, "Run it with --report to re-print the QC table without touching "
           "files. The QC table is the raw material of report §3.1.")
    H2(doc, "3.3 Flood eye — src/models/unet_segmentation.py + "
             "train_segmentation.py")
    P(doc, "U-Net with an ImageNet-pretrained ResNet-18 encoder, patched "
           "first conv for 4 channels (RGB weights copied, NIR = RGB mean), "
           "decoder blocks upsample ×2 + skip concat, final bilinear ×4 back "
           "to input resolution. Loss: BCE + soft-Dice (water is the "
           "minority class). Metrics: IoU on an India hold-out; the smoke "
           "run proves the code path, the full run (archived) holds the "
           "headline IoU 0.734 vs 0.450 MNDWI baseline.")
    H2(doc, "3.4 River brain — src/models/lstm_forecast.py + "
             "train_forecast.py")
    P(doc, "Encoder-decoder LSTM: 30 days × 4 features (rain, discharge, "
           "sin/cos day-of-year) → 12 six-hour discharge steps. Normalisation "
           "stats from TRAIN only (leakage-safe), Huber loss (flood spikes), "
           "chronological split, and a persistence baseline next to every "
           "score so the number means something. Danger level = p90 of the "
           "station's history — a documented proxy for CWC warning levels "
           "that are not open as series.")
    H2(doc, "3.5 Voice companion — src/voice/voice_agent.py")
    P(doc, "Pipeline: transcribe() (fixture in demo, IndicWhisper in "
           "production — the boundary is one function) → script-based "
           "language ID → intent scoring from an extensible keyword bank "
           "(data, not code) → village fuzzy-match against the OSM gazetteer "
           "→ damage ticket with needs_human_verify=True default. "
           "Life-safety data always gets human review.")
    H2(doc, "3.6 Router — src/routing/shelter_router.py")
    P(doc, "RoadGraph from OSM ways (nodes + adjacency), Dijkstra with a "
           "distance cutoff, flood masking deletes flooded nodes — and an "
           "ISOLATED status that reports loudly instead of silently "
           "returning a wrong answer. Walking speed 5 km/h (evacuations go "
           "on foot when roads are cut).")
    H2(doc, "3.7 Service — src/serving/api.py")
    P(doc, "One FastAPI process, five endpoints, Pydantic contracts, lazy "
           "model singletons, /health reports model versions + data "
           "freshness. Deliberately NOT microservices: a district office "
           "runs ONE laptop.")
    H2(doc, "3.8 Dashboard + builders — src/dashboard/")
    BUL(doc, [
        "build_demo_data.py — bakes the real cleaned tables + runs into "
        "demo_payload.json (offline dashboard needs no server).",
        "make_deck_figures.py / make_arch_figure.py — every chart in the "
        "deck/report from runs/*.json (no hand-typed numbers).",
        "build_deck.py — builds the official-template PPT by duplicating "
        "the template's own slides (design fidelity for free).",
        "build_final_report.py / build_srs.py / build_handbook.py / "
        "fill_action_plan.py / fill_wbs.py — this document set.",
    ])

    # ===================== 4. DATA DICTIONARY =============================== #
    H1(doc, "4. Data dictionary")
    TBL(doc, ["File (data/clean/)", "Fields", "Notes"], [
        ["series_station_day.parquet",
         "station, date, rain_mm, discharge_m3s",
         "28,112 rows; the modelling table; NaN = documented gap"],
        ["shelters.geojson", "osm_id, name, amenity, lat, lon",
         "15 candidates (school/community_centre/college/place_of_worship)"],
        ["villages.geojson", "osm_id, name, lat, lon",
         "68 named villages — the gazetteer for voice resolution"],
        ["district_census.parquet", "district, state, population, "
         "Households, Rural_Households, Agricultural_Workers, "
         "river-water households…",
         "640 districts; source: Census 2011 PCA"],
        ["worldfloods_chips.csv", "event, split, s2, gt, shapes, "
         "gt_water_frac, valid_pair",
         "the U-Net's chip index (pairs validated by rasterio)"],
        ["manifests.json + qc_report.csv", "outputs + QC rows",
         "the audit trail of the cleaner"],
    ])

    # ===================== 5. OPERATIONS ==================================== #
    H1(doc, "5. Operations & honesty")
    H2(doc, "5.1 Freshness and failure drills")
    BUL(doc, [
        "Check /health — model versions + last data date; stale >7 days → "
        "re-run fetchers + cleaner.",
        "Forecast down → dashboard still serves the last mask (degradation "
        "designed).",
        "Router unreachable → haversine nearest shelter with a warning.",
        "Village cut off → ISOLATED status (boots/airlift needed).",
    ])
    H2(doc, "5.2 Honesty ledger (what is real vs contract)")
    TBL(doc, ["Claim", "Status"], [
        ["7-station discharge/rainfall series (2015-26)", "REAL, in repo"],
        ["28,112 cleaned station-days + QC report", "REAL, in repo"],
        ["72 h forecast, CSI "
         f"{avg_csi:.2f} / FAR <0.25 on 2025-26 hold-out", "REAL "
         "(runs/forecast_metrics.json)"],
        ["Segmentation IoU 0.734 vs 0.450 baseline", "REAL full run "
         "(results/, archived build)"],
        ["India hold-out smoke run", "REAL but undertrained on CPU — "
         "reported as such"],
        ["Indic STT in production", "CONTRACT — public IndicWhisper "
         "weights; demo uses fixtures"],
        ["Full-509-event segmentation training", "CONTRACT — one command "
         "on a GPU machine (documented)"],
    ])
    H2(doc, "5.3 Known limitations")
    BUL(doc, [
        "OSM shelter coverage in rural Dhemaji is thin (15 candidates) — "
        "the router treats them as best-available, the future-work list "
        "includes district shelter registry ingestion.",
        "GloFAS reanalysis is grid-scale, not the CWC gauge reading; the "
        "swap-in contract is documented in the forecast module.",
        "Voice intent grammar is rule-based (extendable by a linguist "
        "teammate without touching code).",
    ])

    H1(doc, "6. Where to read next")
    BUL(doc, [
        "In-file docstrings — every module opens with WHY + HOW.",
        "docs/ARCHITECTURE.md — the deeper design rationale.",
        "SRS — requirements traceable to the official rubric.",
        "Final Report — the evidence narrative with real numbers.",
        "Demo video (4:28, with 1:36 intro) + intro script — the story in one watch.",
    ])

    doc.save(str(OUT))
    print(f"saved → {OUT}")


if __name__ == "__main__":
    main()
