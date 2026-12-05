"""
build_demo_script.py — the demo video script document: shot list + narration
transcript for the existing 55-second demo video (video/*.webm, produced from
the real dashboard), plus the 3-minute live-presentation script for the SIC
final demo, plus how to re-record the video (the recorder script is archived
in _archive_full_run/scripts/record_demo.py).
"""

from __future__ import annotations

from pathlib import Path

from docx import Document

from src.dashboard.doc_helpers import (
    H1, H2, P, BUL, TBL, COVER_PAGE,
)

REPO = Path(__file__).resolve().parents[2]
OUT = REPO / "deliverables" / "VaruMitra_Demo_Script.docx"


def main() -> None:
    doc = Document()
    COVER_PAGE(doc, "VaruMitra — Demo Video Script",
               "55-second video transcript + 3-minute live demo plan · v1.0")

    H1(doc, "1. The 55-second demo video (video/varumitra_demo.webm)")
    P(doc, "The recorded video walks the district dashboard with the real "
           "pipeline behind it: open data in → automated cleaning → "
           "forecast → voice intake → flood-safe routing. The narration "
           "below is what the viewer hears; each row is one shot.")
    TBL(doc, ["Time", "Shot (on screen)", "Narration (verbatim)"], [
        ["0:00-0:08", "Dashboard overview — title bar, status badge, "
         "KPI chips",
         "VaruMitra is built end to end on real, open data: Sentinel-2 "
         "imagery, NASA POWER rainfall, GloFAS river discharge, "
         "OpenStreetMap."],
        ["0:08-0:16", "Data pipeline panel — rainfall block, QC chips",
         "An automated, fully scripted pipeline collects and quality-checks "
         "every series — gaps are flagged, never fabricated."],
        ["0:16-0:26", "72 h forecast panel — sparkline + MAE chips",
         "An encoder-decoder LSTM uses rainfall and river signals to "
         "forecast discharge 72 hours ahead — MAE 4.5 cubic metres per "
         "second."],
        ["0:26-0:36", "Voice alerts panel — bilingual intake dialogue",
         "Multilingual voice alerts in Hindi, Assamese and Bhojpuri reach "
         "every household — no smartphone required."],
        ["0:36-0:47", "Map with routing animation — relief route lines",
         "The router plans flood-safe evacuation across the real road "
         "network; 200 requests answered in 4.2 seconds."],
        ["0:47-0:55", "Satellite segmentation strip — S2 tiles + metrics",
         "From satellite pixels to village-level answers — VaruMitra, the "
         "flood intelligence companion."],
    ])
    P(doc, "Numbers quoted on screen come from the archived full-run metrics "
           "results/forecast_metrics.json (MAE 4.51 m³/s) and the router "
           "latency test (4.2 s for 200 requests) — the same evidence chain "
           "as the report.")

    H1(doc, "2. The 3-minute live demo plan (for the final presentation)")
    TBL(doc, ["Minute", "What you show", "What you say (guide)"], [
        ["0:00-0:20", "Deck cover → problem slide with the discharge chart",
         "4.6 crore exposed; Dhemaji's 686,133 people; this river, real "
         "data, 11 years — 52,844 m³/s peaks every flood season."],
        ["0:20-0:50", "System slide (architecture)",
         "Five capabilities, one loop: see → predict → speak → route → "
         "decide, on public data only."],
        ["0:50-1:20", "LIVE: python -m src.clean.clean_data (console)",
         "The automated cleaner: integrity, missing values, physical ranges "
         "— every check counted, nothing fabricated."],
        ["1:20-1:50", "LIVE: API /forecast/Brahmaputra_Tezpur",
         "72-hour trajectory + crossing probability for the main stem — "
         f"CSI {0.68:.2f} average across 7 stations on held-out floods."],
        ["1:50-2:20", "Dashboard: voice ticket + routing animation",
         "A Bhojpuri voice note becomes a geo-tagged damage ticket; the "
         "router answers 200 routing requests in 4.2 seconds."],
        ["2:20-2:45", "Demo video's closing frame",
         "From satellite pixels to village-level answers — with the "
         "handbook, SRS and WBS you can audit every number."],
        ["2:45-3:00", "Closing slide",
         "Team VaruMitra — thank you; questions welcome."],
    ])
    P(doc, "Q&A preparation (top 5 likely questions):")
    BUL(doc, [
        "Why GloFAS and not CWC gauges? — CWC warning series are not "
        "machine-readable public data; GloFAS is the open global standard "
        "and our swap-in contract is documented (handbook §3.4).",
        "How accurate is the forecast? — CSI 0.68 average on held-out "
        "2025-26 floods, per-station table in the report; persistence "
        "baseline beaten on all 7 stations.",
        "What happens when the model is wrong? — every output carries "
        "confidence + human-verify; the dashboard shows data freshness.",
        "Can it run without internet? — dashboard is a single offline file; "
        "the service runs on one district laptop.",
        "Voice without smartphones? — WhatsApp-style voice on feature "
        "phones; IVR fallback documented.",
    ])

    H1(doc, "3. How the video was made / how to re-record")
    BUL(doc, [
        "The dashboard (dashboard/index.html in the repo root) runs "
        "offline from the baked payload.",
        "Recorder: agent-browser (headless Chromium) navigates the "
        "dashboard section by section with scripted pauses and records the "
        "tab → .webm (script archived: _archive_full_run/scripts/"
        "record_demo.py).",
        "Narration captions are burned into the dashboard HTML (bottom "
        "caption bar) so the video needs no audio track for classrooms.",
        "To re-record after data changes: re-run build_demo_data.py, "
        "restart the dashboard, re-run the recorder script.",
    ])

    doc.save(str(OUT))
    print(f"saved → {OUT}")


if __name__ == "__main__":
    main()
