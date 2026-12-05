"""
doc_helpers.py — shared python-docx building blocks for the VaruMitra document
set (SRS, Handbook, Demo Script), styled consistently: Samsung-blue headings,
compact justified body, figure + table helpers.
"""

from __future__ import annotations

from pathlib import Path

from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.shared import Inches, Pt, RGBColor

SAM = RGBColor(0x14, 0x28, 0xA0)
GREY = RGBColor(0x59, 0x59, 0x59)
DARK = RGBColor(0x33, 0x33, 0x33)


def H1(doc, text):
    p = doc.add_paragraph(style="Heading 1")
    r = p.add_run(text)
    r.font.color.rgb = SAM
    r.font.size = Pt(16)
    return p


def H2(doc, text):
    p = doc.add_paragraph(style="Heading 2")
    r = p.add_run(text)
    r.font.color.rgb = SAM
    r.font.size = Pt(13)
    return p


def H3(doc, text):
    p = doc.add_paragraph(style="Heading 3")
    r = p.add_run(text)
    r.font.color.rgb = DARK
    r.font.size = Pt(11.5)
    return p


def P(doc, text, bold=False, size=10.5, italic=False, color=None,
      mono=False):
    p = doc.add_paragraph()
    r = p.add_run(text)
    r.font.size = Pt(size)
    r.font.bold = bold
    r.font.italic = italic
    if color:
        r.font.color.rgb = color
    if mono:
        r.font.name = "Courier New"
    p.paragraph_format.space_after = Pt(6)
    return p


def BUL(doc, items, size=10.5):
    for it in items:
        p = doc.add_paragraph()
        r = p.add_run("\u2013 " + it)
        r.font.size = Pt(size)
        p.paragraph_format.left_indent = Inches(0.25)
        p.paragraph_format.space_after = Pt(3)


def IMG(doc, path, w=6.3, caption=None):
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.add_run().add_picture(str(path), width=Inches(w))
    if caption:
        c = doc.add_paragraph()
        c.alignment = WD_ALIGN_PARAGRAPH.CENTER
        r = c.add_run(caption)
        r.font.size = Pt(8.5)
        r.font.color.rgb = GREY
        r.font.italic = True


def TBL(doc, header, rows):
    t = doc.add_table(rows=1 + len(rows), cols=len(header))
    t.style = "Table Grid"
    t.alignment = WD_TABLE_ALIGNMENT.CENTER
    for j, h in enumerate(header):
        c = t.rows[0].cells[j]
        c.text = str(h)
        for p in c.paragraphs:
            for r in p.runs:
                r.font.bold = True
                r.font.size = Pt(9)
                r.font.color.rgb = SAM
    for i, row in enumerate(rows):
        for j, v in enumerate(row):
            c = t.rows[i + 1].cells[j]
            c.text = str(v)
            for p in c.paragraphs:
                for r in p.runs:
                    r.font.size = Pt(9)
    doc.add_paragraph()
    return t


def COVER_PAGE(doc, title, subtitle, kicker="AI Course — Samsung Innovation Campus"):
    from docx.enum.text import WD_ALIGN_PARAGRAPH
    for _ in range(4):
        P(doc, "", size=11)
    P(doc, kicker, size=10, color=GREY)
    P(doc, title, size=30, bold=True, color=SAM)
    P(doc, subtitle, size=13, color=DARK)
    for _ in range(6):
        P(doc, "", size=11)
    P(doc, "Team VaruMitra · 28/11/26", size=10, color=GREY)
    doc.add_page_break()
