"""
fill_action_plan.py — fill the official SIC Action Plan template with the real
VaruMitra facts. Works by replacing the template's <placeholder> texts inside
the table cells (python-docx, first-run replace so formatting is preserved).
"""

from __future__ import annotations

import os
from pathlib import Path

from docx import Document

REPO = Path(__file__).resolve().parents[2]
TEMPL = Path(os.environ.get("SIC_TEMPLATES", REPO / "templates")) / "SIC_Action_Plan.docx"
OUT = REPO / "deliverables" / "VaruMitra_Action_Plan.docx"

FILLS = {
    "<Team Name>": "Team VaruMitra",
    "<A name befitting your team’s character>": "Team VaruMitra",
    "<Team leader> / <member 1>, <member 2>, …":
        "Nawang Dorjay (sole member — M1 models, M2 data, M3 product)",
    "<A deserving title for your project.>":
        "VaruMitra — Flood Intelligence Companion for Rural India",
    "<Itemize or describe in a few sentences the objective of your project.>":
        "1) Map floods from satellite, per village. 2) Predict river danger "
        "72 h ahead, per station. 3) Speak warnings + take damage reports by "
        "voice (Hindi/Assamese/Bhojpuri). 4) Route families to the nearest "
        "dry-path shelter. 5) Show it all on one district dashboard — built "
        "only on public data, reproducible end to end.",
    "<The abstract of your project in a few sentences.>":
        "VaruMitra watches rivers and clouds, sees floods from Sentinel-2 "
        "imagery, speaks local languages on WhatsApp-style voice, and routes "
        "families to safe shelters. The system is trained and evaluated on "
        "real open data (GloFAS discharge, ERA5 rainfall, WorldFloods, OSM, "
        "Census 2011) for 7 river stations across the Assam and Bihar flood "
        "basins, with honest metrics reported per capability.",
    "<An explanation about the methodology you plan to apply.>":
        "U-Net (ResNet-18 encoder, RGB+NIR) for water segmentation with a "
        "leave-India-out hold-out protocol; encoder-decoder LSTM (30-day "
        "lookback of rain+discharge → 72 h trajectory) with chronological "
        "2015-23/24/25-26 split; rule+keyword voice intent grammar over "
        "script-based language ID; flood-mask-aware Dijkstra routing over "
        "the real OSM road graph; all served by one FastAPI service with a "
        "single-file offline dashboard.",
    "<Explain about the data. How and where do you plan to acquire it? "
    "How do you plan to use it?>":
        "All public and fetched by our own scripted collectors: GloFAS river "
        "discharge + ERA5 rainfall via Open-Meteo (7 stations, 2015-2026, "
        "28,112 station-days); WorldFloods v2 Sentinel-2 events incl. the 4 "
        "India Cyclone-Fani events (HuggingFace); OpenStreetMap roads/shelters "
        "for Dhemaji (15,959 ways); Census 2011 district directory (640 "
        "districts). A dedicated automated cleaner (clean_data.py) validates, "
        "harmonises and formats everything into data/clean with a QC report.",
    "< Describe in a few sentences the outcome you expect from your project.>":
        "A working district prototype: segmentation IoU above the classic "
        "MNDWI baseline, 72 h forecast CSI reported per station against a "
        "persistence baseline, routing under the 5 s latency budget, and a "
        "4:28 narrated demo video (1:36 intro + 2:52 walkthrough) — plus SRS, "
        "handbook, WBS and this action plan for TRL 5-6 documentation.",
    "<Also explain about the benefits if such outcome were to be obtained.>":
        "District officers get village-level, voice-first situation awareness "
        "hours before waters arrive; families get a routing answer instead of "
        "a text bulletin; damage reporting becomes structured data from day "
        "one; and every number on screen is traceable to a public source — "
        "auditable by design.",
    "<The role assigned to each team member.>":
        "M1 — models: segmentation + forecast training, metrics, SRS. "
        "M2 — data: fetchers, automated cleaning, QC, WBS. M3 — product: "
        "voice agent, routing, dashboard, demo video, deck, handbook.",
    "<Provide a summarized schedule.>":
        "20-day WBS (see the workbook): D1-3 data acquisition · D4-5 cleaning "
        "· D5-9 flood eye · D6-10 river brain · D8-12 voice · D10-13 routing "
        "· D12-16 dashboard + demo · D14-19 documents + deck · D18-20 QA and "
        "submission.",
}


def _norm(s: str) -> str:
    """Normalise smart quotes + collapse ALL whitespace (placeholders span
    paragraphs and have irregular double spaces/newlines)."""
    import re
    s = (s.replace("\u2019", "'").replace("\u2018", "'")
          .replace("\xa0", " "))
    return re.sub(r"\s+", " ", s).strip()


def fill(doc: Document) -> None:
    """Cell-level placeholder replacement: join the cell's paragraphs, match
    the template's <placeholder> (which often spans multiple runs/paragraphs),
    then write the replacement into the first paragraph and clear the rest —
    preserving the first run's character formatting."""
    fills = {_norm(k): v for k, v in FILLS.items()}

    def replace_in_paragraphs(paragraphs):
        joined = _norm("\n".join(p.text for p in paragraphs))
        joined = joined.replace("\n", " ")   # multi-paragraph placeholders
        for key, val in fills.items():
            if key and _norm(key) in joined:
                # write value into the first paragraph, clear the others
                tgt = [p for p in paragraphs if p.runs]
                if not tgt:
                    continue
                first = tgt[0]
                first.runs[0].text = val
                from docx.shared import RGBColor
                first.runs[0].font.color.rgb = RGBColor(0x1A, 0x1A, 0x1A)
                for r in first.runs[1:]:
                    r._r.getparent().remove(r._r)
                for p in tgt[1:]:
                    for r in list(p.runs):
                        r._r.getparent().remove(r._r)
                return True
        return False

    for table in doc.tables:
        for row in table.rows:
            for cell in row.cells:
                replace_in_paragraphs(cell.paragraphs)
    for p in [doc.paragraphs]:
        replace_in_paragraphs(p)


def main() -> None:
    doc = Document(str(TEMPL))
    fill(doc)
    OUT.parent.mkdir(exist_ok=True)
    doc.save(OUT)
    print(f"saved → {OUT}")


if __name__ == "__main__":
    main()
