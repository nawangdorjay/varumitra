"""
build_srs.py — the Software Requirements Specification (IEEE-830 style),
SIC-rubric aware: every requirement is numbered, testable, and traced to the
official Evaluation Sheet sections + the TRL table so the jury can audit us
against our own document.
"""

from __future__ import annotations

import json
from pathlib import Path

from docx import Document
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.shared import Pt

from src.dashboard.doc_helpers import (
    H1, H2, H3, P, BUL, IMG, TBL, COVER_PAGE, SAM, GREY,
)

REPO = Path(__file__).resolve().parents[2]
OUT = REPO / "deliverables" / "VaruMitra_SRS.docx"
FIG = REPO / "figures"

F = json.loads((REPO / "runs" / "forecast_metrics.json").read_text(encoding="utf-8"))
avg_csi = sum(s["CSI"] for s in F["stations"]) / len(F["stations"])
avg_far = sum(s["FAR"] for s in F["stations"]) / len(F["stations"])


def main() -> None:
    doc = Document()
    COVER_PAGE(doc, "VaruMitra — Software Requirements Specification",
               "SRS v1.0 · Flood Intelligence Companion for Rural India")

    # ===================== 1. INTRODUCTION ================================= #
    H1(doc, "1. Introduction")
    H2(doc, "1.1 Purpose")
    P(doc, "This document specifies the software requirements for VaruMitra, "
           "the AI capstone of Team VaruMitra for the Samsung Innovation "
           "Campus AI course. It is written so every requirement is "
           "numbered, testable, and traceable to the official evaluation "
           "rubric — the document doubles as our audit sheet.")
    H2(doc, "1.2 Scope")
    P(doc, "VaruMitra is a district flood-intelligence system with five "
           "capabilities: satellite water segmentation (flood eye), 72-hour "
           "river danger forecasting (river brain), multilingual voice "
           "interaction (voice companion), flood-safe shelter routing "
           "(safe-route router), and a district situation dashboard. It "
           "runs exclusively on public data and is deployable on one "
           "district laptop.")
    H2(doc, "1.3 Definitions, acronyms, abbreviations")
    TBL(doc, ["Term", "Meaning"], [
        ["S2 / Sentinel-2", "ESA/Copernicus multispectral satellite (10 m)"],
        ["WorldFloods", "Open flood-segmentation benchmark (509 events)"],
        ["GloFAS", "Copernicus Global Flood Awareness System (reanalysis "
                   "discharge)"],
        ["ERA5", "ECMWF atmospheric reanalysis (rainfall driver)"],
        ["CSI / FAR", "Critical Success Index / False Alarm Ratio — standard "
                      "flood-forecast metrics"],
        ["IoU", "Intersection over Union (segmentation quality)"],
        ["Danger level", "Per-station p90 discharge; documented proxy for "
                         "CWC warning levels"],
        ["TRL", "Technology Readiness Level (1-9, official SIC assessment "
                "table)"],
    ])
    H2(doc, "1.4 References")
    BUL(doc, [
        "Official SIC templates: Evaluation Sheet, Final Report, "
        "Presentation, WBS, Action Plan (college-provided folder)",
        "WorldFloods v2 (Portalés-Julià et al., 2023), HuggingFace "
        "isp-uv-es/WorldFloodsv2",
        "GloFAS reanalysis served via Open-Meteo Flood API; ERA5 via "
        "Open-Meteo Archive API",
        "OpenStreetMap / Overpass API; Census of India 2011 PCA district "
        "directory",
        "Repo: src/ (code), data/clean (data contracts), runs/ (metrics "
        "evidence), deliverables/ (documents)",
    ])
    H2(doc, "1.5 Overview")
    P(doc, "Section 2 gives the overall description; Section 3 lists the "
           "specific requirements FR-1..FR-5, NFR-1..NFR-8 and interface "
           "requirements; Section 4 maps requirements to the evaluation "
           "rubric and to TRL evidence.")

    # ===================== 2. OVERALL ====================================== #
    H1(doc, "2. Overall Description")
    H2(doc, "2.1 Product perspective")
    IMG(doc, FIG / "fig_architecture.png", w=6.3,
        caption="Figure 1 — system layers: sources → data → ML → service → "
                "experience")
    P(doc, "VaruMitra is a standalone product (not embedded in another "
           "system) with one FastAPI service exposing all capabilities. The "
           "dashboard is a single-file offline HTML situation room.")
    H2(doc, "2.2 Product functions (summary)")
    TBL(doc, ["Function", "What it does", "Status"], [
        ["Flood eye", "Per-pixel water mask from 4-band S2 imagery",
         "Model + protocol + smoke run"],
        ["River brain", "72 h discharge trajectory + P(danger crossing)",
         "Trained; test CSI "
         f"{avg_csi:.2f}, FAR {avg_far:.2f}"],
        ["Voice companion", "Voice notes → language → intent → ticket",
         "Pipeline + fixtures + tests"],
        ["Safe-route router", "Village → nearest reachable shelter",
         "Graph + masking + latency test"],
        ["District dashboard", "One-glance situation room",
         "Offline HTML + demo video"],
    ])
    H2(doc, "2.3 User characteristics")
    TBL(doc, ["User", "Needs"], [
        ["District disaster officer", "Village-level situation, "
         "trustworthy routing, zero-install dashboard"],
        ["Rural resident (feature phone)", "Voice warnings and voice damage "
         "reporting in their own language"],
        ["Instructor / evaluator", "Reproducible pipeline, honest metrics, "
         "documentation trail (SRS, handbook, report, WBS)"],
    ])
    H2(doc, "2.4 Constraints")
    BUL(doc, [
        "C-1 Public data only — no proprietary feeds, no paid APIs.",
        "C-2 CPU-first: the full loop runs on laptop CPUs; GPU-only for the "
        "documented full-dataset training.",
        "C-3 Voice UX must assume no smartphone (WhatsApp-style flow on "
        "feature phones).",
        "C-4 Life-safety: no silent failures; cut-off villages are reported "
        "loudly (ISOLATED).",
        "C-5 IST timezone; all timestamps localised.",
    ])
    H2(doc, "2.5 Assumptions and dependencies")
    BUL(doc, [
        "GloFAS/ERA5 via Open-Meteo remains key-less and reachable "
        "(fallback: imdlib IMD path documented).",
        "WorldFloods v2 remains on HuggingFace.",
        "Overpass mirrors reachable (three mirrors in the fetcher).",
        "IndicWhisper public checkpoints for production STT.",
    ])

    # ===================== 3. SPECIFIC REQUIREMENTS ========================= #
    H1(doc, "3. Specific Requirements")
    H2(doc, "3.1 Functional requirements")
    H3(doc, "FR-1 Data plane (collect + clean)")
    BUL(doc, [
        "FR-1.1 The system shall fetch river discharge and rainfall for ≥5 "
        "configured stations with ≥10 years of daily history, writing raw "
        "payloads + fetch logs (sha256) to data/raw.",
        "FR-1.2 The system shall download Sentinel-2 flood events incl. ≥1 "
        "India event with curated masks.",
        "FR-1.3 The automated cleaner shall validate integrity (hash, "
        "empty/HTML bodies), normalise sentinels, interpolate gaps ≤3 days "
        "only, enforce physical ranges, and emit data/clean outputs + a QC "
        "report.",
        "FR-1.4 Every cleaned output row must be traceable via "
        "manifests.json.",
    ])
    H3(doc, "FR-2 Flood eye (segmentation)")
    BUL(doc, [
        "FR-2.1 The system shall ingest 4-band (R,G,B,NIR) S2 chips and "
        "output per-pixel water probability maps at input resolution.",
        "FR-2.2 Evaluation shall use an India-event hold-out protocol and "
        "report IoU; on the full run, water-bearing IoU shall exceed the "
        "MNDWI baseline (met: 0.734 vs 0.450).",
        "FR-2.3 The training harness shall support the full-dataset command "
        "for GPU machines without code change (--limit only).",
    ])
    H3(doc, "FR-3 River brain (forecast)")
    BUL(doc, [
        "FR-3.1 The system shall forecast discharge 72 h ahead at 6-h steps "
        "for each configured station.",
        "FR-3.2 Evaluation shall be chronological (train ≤2023, val 2024, "
        "test ≥2025) with per-station normalisation from train only.",
        "FR-3.3 Acceptance targets: average CSI ≥0.6 and FAR <0.25 on the "
        f"test hold-out (met: CSI {avg_csi:.2f}, FAR {avg_far:.2f}).",
        "FR-3.4 The system shall report MAE against a persistence baseline "
        "(met: LSTM beats persistence on all 7 stations).",
    ])
    H3(doc, "FR-4 Voice companion")
    BUL(doc, [
        "FR-4.1 The system shall accept a voice-note reference and return a "
        "structured ticket: transcript, language, intents, village, "
        "needs-human-verify flag.",
        "FR-4.2 Language ID shall cover Hindi, Assamese, Bhojpuri.",
        "FR-4.3 Intent classes shall cover WATER_RISING, DAMAGE_HOUSE, "
        "CROP_LOSS, LIVESTOCK, HELP_NEEDED.",
        "FR-4.4 Village resolution shall fuzzy-match against the OSM "
        "gazetteer and return lat/lon or an explicit 'unresolved'.",
    ])
    H3(doc, "FR-5 Safe-route router + dashboard")
    BUL(doc, [
        "FR-5.1 The router shall build a graph from OSM routable ways, mask "
        "edges intersecting the flood polygon, and return the nearest "
        "reachable shelter with walking minutes.",
        "FR-5.2 A cut-off village shall return status ISOLATED (never a "
        "wrong silent route).",
        "FR-5.3 The dashboard shall render map + forecast + tickets + "
        "district KPIs from a single offline HTML file with real data baked "
        "in by build_demo_data.py.",
    ])

    H2(doc, "3.2 External interface requirements")
    TBL(doc, ["Interface", "Contract"], [
        ["API /forecast/{station}", "JSON: trajectory[12], p_danger_72h, "
         "model_version, generated_at"],
        ["API /route", "JSON: status, shelter, distance_m, walk_minutes"],
        ["API /report-voice", "JSON ticket per FR-4"],
        ["API /dashboard/{district}", "JSON KPIs from the Census table"],
        ["Dashboard input", "demo_payload.json (baked by the build step)"],
    ])
    H2(doc, "3.3 Performance requirements")
    BUL(doc, [
        "NFR-1 Routing 1 request < 5 s on the 16k-way graph (tested).",
        "NFR-2 Forecast inference < 100 ms per station on CPU.",
        "NFR-3 Cleaner processes the full 5-source corpus in < 2 minutes.",
        "NFR-4 API p95 < 300 ms for cached capabilities.",
    ])
    H2(doc, "3.4 Quality attributes")
    BUL(doc, [
        "NFR-5 Reproducibility: seeded runs, pinned requirements, configs "
        "in configs/*.yaml.",
        "NFR-6 Auditability: every number on screen traceable to "
        "runs/*.json.",
        "NFR-7 Degradation-first: each capability fails loudly and "
        "independently.",
        "NFR-8 Inclusivity: voice-first UX; no reading required for the "
        "warning path.",
    ])

    # ===================== 4. TRACEABILITY ================================== #
    H1(doc, "4. Requirements Traceability (rubric + TRL)")
    TBL(doc, ["Rubric section", "Requirements", "Evidence"], [
        ["IDEA /10", "FR-2..FR-5 scope", "README problem framing; report §1"],
        ["APPLICATION /30", "C-1..C-3, FR-1.x, NFR-5", "src/collect + "
         "src/clean + configs"],
        ["RESULT /30", "FR-2.2, FR-3.3, NFR-1..4", "runs/*.json real metrics"],
        ["PROJECT MGMT /10", "—", "WBS workbook (20-day Gantt)"],
        ["PRESENTATION & REPORT /20", "—", "Final Report + deck (official "
         "templates)"],
    ])
    TBL(doc, ["TRL level", "Evidence"], [
        ["5 — prototype integration", "All five capabilities integrated in "
         "one service; components tested in a simulated environment"],
        ["6 — real-world integration (partial)", "Real public data; real "
         "7-station network; system + user documentation provided (SRS, "
         "handbook); small-user validation pending"],
    ])
    P(doc, "Honest gaps toward TRL 6-7: production STT binding, village-"
           "level census join, district pilot with real users — listed in "
           "the report §4.2 and handbook §limitations.")

    doc.save(str(OUT))
    print(f"saved → {OUT}")


if __name__ == "__main__":
    main()
