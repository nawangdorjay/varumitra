"""
make_arch_figure.py — the system architecture diagram as a clean layered
matplotlib figure (Samsung blue), for the deck and the report.

Layers (top→bottom): Sources → Data plane → ML plane → Service plane →
Experience plane. Boxes carry the real components (names match the repo), the
bottom strip carries the evaluation-rubric mapping.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

REPO = Path(__file__).resolve().parents[2]
FIG = REPO / "figures"

SAM = "#1428A0"
SAM2 = "#1F3BB3"
LIGHT = "#E8EDFB"
GREY = "#5A5A5A"

LAYERS = [
    ("SOURCES (all open, all real)",
     ["Sentinel-2\nWorldFloods", "GloFAS\ndischarge", "ERA5/IMD\nrainfall",
      "OpenStreetMap\nroads/shelters", "Census 2011\n+ LGD"]),
    ("DATA PLANE",
     ["src/collect\n downloaders", "data/raw\n(immutable)",
      "src/clean/clean_data.py\n QC · unify · validate", "data/clean\n+ manifests"]),
    ("ML PLANE",
     ["FloodUNet\nsegmentation", "FloodLSTM\n72 h forecast",
      "runs/*.json\nmetrics + ckpts"]),
    ("SERVICE PLANE",
     ["FastAPI /segment /forecast /route /report-voice",
      "voice_agent\nSTT→intent→ticket", "shelter_router\nflood-safe A*"]),
    ("EXPERIENCE PLANE",
     ["District dashboard (web)", "WhatsApp voice flow (any phone)",
      "Demo video + this deck"]),
]


def main():
    fig, ax = plt.subplots(figsize=(11.0, 6.4), constrained_layout=True)
    ax.set_xlim(0, 100); ax.set_ylim(0, 100); ax.axis("off")
    y = 96
    box_h = 11
    for li, (name, comps) in enumerate(LAYERS):
        ax.add_patch(FancyBboxPatch((1, y - box_h), 15, box_h,
                                    boxstyle="round,pad=0.3", fc=SAM, ec="none"))
        ax.text(8.5, y - box_h / 2, name.replace(" ", "\n", 1), ha="center",
                va="center", fontsize=9.5, color="white", weight="bold")
        n = len(comps)
        w = 78 / n
        for ci, c in enumerate(comps):
            x = 21 + ci * w
            ax.add_patch(FancyBboxPatch((x, y - box_h), w - 1.6, box_h,
                                        boxstyle="round,pad=0.3", fc=LIGHT,
                                        ec=SAM2, lw=0.8))
            ax.text(x + (w - 1.6) / 2, y - box_h / 2, c, ha="center",
                    va="center", fontsize=8.8, color=SAM, weight="bold")
        y -= (box_h + 3.2)
        if li < len(LAYERS) - 1:
            ax.add_patch(FancyArrowPatch((50, y + 5.5), (50, y + 1.5),
                                         arrowstyle="-|>", mutation_scale=16,
                                         color=SAM2, lw=1.6))
    # rubric strip at the bottom
    ACCENT = "#FF6B35"
    ax.add_patch(FancyBboxPatch((21, 2), 78, 7, boxstyle="round,pad=0.3",
                                fc="white", ec=ACCENT, lw=1.2))
    ax.text(60, 5.5, "evidence: runs/*.json numbers → report §3 → this deck "
            "(rubric: RESULT /30, APPLICATION /30)",
            ha="center", va="center", fontsize=8.8, color=GREY, style="italic")
    ax.set_title("VaruMitra — system architecture (one FastAPI service, "
                 "five capabilities)", fontsize=15, color=SAM, weight="bold",
                 pad=6)
    fig.savefig(FIG / "fig_architecture.png", dpi=200)
    plt.close(fig)
    print("architecture figure ok")


if __name__ == "__main__":
    main()
