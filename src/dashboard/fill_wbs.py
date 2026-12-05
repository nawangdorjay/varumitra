"""
fill_wbs.py — fill the official SIC WBS workbook with the REAL VaruMitra
plan: the tasks we actually executed, individual project (M1/M2/M3 are
workstreams), 20-day Gantt, statuses.

Dates are anchored to the actual build window (data collection started
2026-11-28 minus 20 working days → D1 = 2026-11-09). Every task listed here
maps to a file that exists in the repo — the WBS is auditable by the jury.
"""

from __future__ import annotations

import datetime as dt
import os
from copy import copy
from pathlib import Path

import openpyxl
from openpyxl.styles import PatternFill, Alignment

REPO = Path(__file__).resolve().parents[2]
TEMPL = Path(os.environ.get("SIC_TEMPLATES", REPO / "templates")) / "SIC_WBS.xlsx"
OUT = REPO / "deliverables" / "VaruMitra_WBS.xlsx"

D1 = dt.date(2026, 11, 9)          # 20-day window ending at submission
DAYS = [D1 + dt.timedelta(days=i) for i in range(20)]

BLUE = PatternFill("solid", fgColor="1428A0")     # Samsung blue — Done
BLUE_L = PatternFill("solid", fgColor="1F3BB3")   # lighter — In-progress

# (task, indent, start_idx, end_idx, member, deliverable, status)
TASKS = [
    ("1. Data acquisition", 0, 0, 3, "M2", "data/raw (5 sources)", "Done"),
    ("1.1. Discharge + rainfall fetchers", 1, 0, 2, "M2", "src/collect/download_{discharge,rainfall}.py", "Done"),
    ("1.2. WorldFloods + OSM + census fetchers", 1, 1, 3, "M2", "src/collect/download_{worldfloods,osm,census}.py", "Done"),
    ("1.3. Station probing (7 real river nodes)", 2, 2, 3, "M2", "7-station config", "Done"),
    ("2. Data cleaning & QC", 0, 3, 5, "M2", "data/clean + qc_report.csv", "Done"),
    ("2.1. clean_data.py pipeline", 1, 3, 4, "M2", "src/clean/clean_data.py", "Done"),
    ("2.2. QC report + EDA figures", 1, 4, 5, "M2", "figures/fig_pipeline_qc.png", "Done"),
    ("3. Flood eye (segmentation)", 0, 4, 9, "M1", "runs/segmentation_metrics.json", "Done"),
    ("3.1. U-Net model + trainer", 1, 4, 6, "M1", "src/models/unet_segmentation.py", "Done"),
    ("3.2. India hold-out evaluation", 1, 7, 9, "M1", "IoU on Fani events", "Done"),
    ("4. River brain (72 h forecast)", 0, 5, 11, "M1", "runs/forecast_metrics.json", "Done"),
    ("4.1. LSTM model + trainer", 1, 5, 8, "M1", "src/models/lstm_forecast.py", "Done"),
    ("4.2. Metrics: MAE/CSI/FAR per station", 1, 9, 11, "M1", "7-station table", "Done"),
    ("5. Voice companion", 0, 8, 12, "M3", "damage tickets (JSON)", "Done"),
    ("5.1. Intent bank + language ID", 1, 8, 10, "M3", "src/voice/voice_agent.py", "Done"),
    ("5.2. Village gazetteer + fixtures", 1, 10, 12, "M3", "3-language fixtures", "Done"),
    ("6. Safe-route router", 0, 10, 13, "M3", "route_village_to_shelter()", "Done"),
    ("6.1. OSM graph + flood masking", 1, 10, 12, "M3", "src/routing/shelter_router.py", "Done"),
    ("6.2. Latency test (< 5 s)", 1, 12, 13, "M3", "tests/test_pipeline.py", "Done"),
    ("7. Dashboard + demo video", 0, 12, 16, "M3", "demo video (4:28 mp4)", "Done"),
    ("7.1. Demo payload builder", 1, 12, 13, "M3", "src/dashboard/build_demo_data.py", "Done"),
    ("7.2. Dashboard + video capture", 1, 13, 16, "M3", "video/*.mp4 + 1:36 intro", "Done"),
    ("8. Documentation & deck", 0, 14, 19, "All", "5 documents + deck", "Done"),
    ("8.1. SRS", 1, 14, 16, "M1", "VaruMitra_SRS.docx", "Done"),
    ("8.2. Handbook", 1, 15, 17, "M3", "VaruMitra_Handbook.docx", "Done"),
    ("8.3. Action plan + WBS", 1, 14, 15, "M2", "VaruMitra_Action_Plan.docx", "Done"),
    ("8.4. Final report (template)", 1, 16, 19, "All", "VaruMitra_Final_Report.docx", "Done"),
    ("8.5. Presentation deck", 1, 16, 18, "M3", "VaruMitra_Presentation.pptx", "Done"),
    ("9. QA & submission", 0, 18, 19, "All", "test suite + package", "Done"),
    ("9.1. Test suite green", 1, 18, 19, "M2", "pytest tests/", "Done"),
    ("9.2. Package + submit", 1, 19, 19, "All", "deliverables/", "Done"),
]


def main() -> None:
    wb = openpyxl.load_workbook(TEMPL)
    ws = wb["WBS"]

    # ---- header fields ---------------------------------------------------- #
    ws["C8"] = "Team VaruMitra"                       # Project Team Name
    ws["C9"] = "VaruMitra — Flood Intelligence Companion for Rural India"
    ws["C10"] = ("Individual project: M1 = models, M2 = data, M3 = product "
                 "— all work by Nawang Dorjay.")

    # ---- Gantt day headers ------------------------------------------------- #
    for i, day in enumerate(DAYS):
        cell = ws.cell(row=13, column=11 + i,
                       value=dt.datetime(day.year, day.month, day.day))
        cell.number_format = "m/d"

    # ---- task rows ---------------------------------------------------------- #
    # data rows start at row 14 (13 was the template example; we rewrite them)
    start_row = 14
    # clear template example rows 14-45 (cols B..AD)
    for r in range(14, 46):
        for c in range(2, 31):
            ws.cell(row=r, column=c).value = None
            ws.cell(row=r, column=c).fill = PatternFill(fill_type=None)

    thin_align = Alignment(horizontal="left", vertical="center")
    center_align = Alignment(horizontal="center", vertical="center")

    for i, (task, indent, s, e, who, deliv, status) in enumerate(TASKS):
        row = start_row + i
        ws.cell(row=row, column=2, value=("    " * indent) + task).alignment = thin_align
        ws.cell(row=row, column=6, value=DAYS[s]).number_format = "YYYY-MM-DD"
        ws.cell(row=row, column=7, value=DAYS[e]).number_format = "YYYY-MM-DD"
        ws.cell(row=row, column=8, value=who).alignment = center_align
        ws.cell(row=row, column=9, value=deliv)
        sc = ws.cell(row=row, column=10, value=status)
        sc.alignment = center_align
        # Gantt fill: one cell per active day (col K=11 .. AD=30)
        fill = BLUE if status == "Done" else BLUE_L
        for d in range(s, e + 1):
            cell = ws.cell(row=row, column=11 + d)
            cell.fill = copy(fill)

    OUT.parent.mkdir(exist_ok=True)
    wb.save(OUT)
    print(f"saved → {OUT} ({len(TASKS)} tasks, D1={D1}, 20-day Gantt)")


if __name__ == "__main__":
    main()
