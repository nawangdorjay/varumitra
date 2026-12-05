"""
make_deck_figures.py — produce the PPT/report charts from the REAL runs and
cleaned data. One chart = one PNG under figures/, Samsung-blue palette.

Every figure has its data source printed in the footer so the deck and the
report can cite provenance on the slide itself (SIC rubric: "Visualization of
result and data flow").
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.font_manager as fm
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

for f in ["/usr/share/fonts/truetype/chinese/NotoSansSC-Regular.ttf"]:
    try:
        fm.fontManager.addfont(f)
    except Exception:
        pass
plt.rcParams["font.sans-serif"] = ["Noto Sans SC", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

REPO = Path(__file__).resolve().parents[2]
FIG = REPO / "figures"
FIG.mkdir(exist_ok=True)

SAM_BLUE = "#1428A0"      # Samsung corporate blue (template cover)
SAM_BLUE2 = "#1F3BB3"     # template band blue
ACCENT = "#FF6B35"        # single warm accent for alerts
GREY = "#8C8C8C"


def src(fig, label: str):
    fig.text(0.99, 0.01, label, ha="right", va="bottom", fontsize=7, color=GREY)


def fig_forecast_skill():
    """CSI per station at 72 h — from runs/forecast_metrics.json (REAL)."""
    m = json.loads((REPO / "runs" / "forecast_metrics.json").read_text(encoding="utf-8"))
    rows = m["stations"]
    st = [r["station"].replace("_", "\n") for r in rows]
    csi = [r["CSI"] for r in rows]
    far = [r["FAR"] for r in rows]
    x = np.arange(len(st))
    fig, ax = plt.subplots(figsize=(9.2, 4.6), constrained_layout=True)
    b1 = ax.bar(x - 0.2, csi, 0.4, label="CSI (hit rate)", color=SAM_BLUE)
    b2 = ax.bar(x + 0.2, far, 0.4, label="FAR (false alarms)", color=GREY)
    ax.bar_label(b1, fmt="%.2f", fontsize=8)
    ax.bar_label(b2, fmt="%.2f", fontsize=8)
    ax.set_xticks(x, st, fontsize=8.5)
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("score")
    ax.set_title(f"72-hour flood forecast skill — 7 real stations, test 2025-26\n"
                 f"(n={m['test_windows']} windows, {m['train_windows']} train)",
                 fontsize=11, color=SAM_BLUE)
    ax.legend(loc="upper left", fontsize=9, frameon=False, ncols=2,
              bbox_to_anchor=(0, 1.0))
    ax.spines[["top", "right"]].set_visible(False)
    src(fig, f"source: runs/forecast_metrics.json · GloFAS via Open-Meteo · "
             f"trained on {m['train_windows']} real windows")
    fig.savefig(FIG / "fig_forecast_skill.png", dpi=200)
    plt.close(fig)


def fig_discharge_history():
    """Real Brahmaputra series + danger line — the 'why it matters' chart."""
    df = pd.read_parquet(REPO / "data/clean/series_station_day.parquet")
    sdf = df[df.station == "Brahmaputra_Tezpur"].sort_values("date")
    d = sdf.set_index("date")["discharge_m3s"]
    danger = float(np.nanpercentile(sdf["discharge_m3s"], 90))
    fig, ax = plt.subplots(figsize=(9.2, 4.0), constrained_layout=True)
    ax.fill_between(d.index, d.values, color=SAM_BLUE2, alpha=0.35, lw=0)
    ax.plot(d.index, d.values, color=SAM_BLUE, lw=0.8)
    ax.axhline(danger, color=ACCENT, ls="--", lw=1.4)
    ax.annotate(f"danger level ≈ {danger:,.0f} m³/s (p90)",
                xy=(d.index[400], danger), color=ACCENT, fontsize=9,
                va="bottom")
    ax.set_ylabel("discharge (m³/s)")
    ax.set_title("Brahmaputra main stem, Tezpur node — 11 years of real daily "
                 "discharge", fontsize=11, color=SAM_BLUE)
    ax.spines[["top", "right"]].set_visible(False)
    src(fig, "source: data/clean/series_station_day.parquet (GloFAS reanalysis)")
    fig.savefig(FIG / "fig_discharge_history.png", dpi=200)
    plt.close(fig)


def fig_segmentation_compare():
    """Full-run archived metrics: attention U-Net vs MNDWI baseline (REAL)."""
    m = json.loads((REPO / "results" / "segmentation_metrics.json").read_text(encoding="utf-8"))
    labels = ["IoU\n(water-bearing)", "IoU\n(pooled)", "Dice\n(mean)"]
    unet = [m["iou_test_water_bearing_patches"], m["iou_test_pooled_micro"],
            m["dice_test_mean"]]
    mndwi = [m["mndwi_baseline_iou_water_bearing"],
             m["mndwi_threshold_baseline_iou"], np.nan]
    x = np.arange(3)
    fig, ax = plt.subplots(figsize=(6.4, 4.2), constrained_layout=True)
    b1 = ax.bar(x - 0.2, unet, 0.4, color=SAM_BLUE, label="Attention U-Net (ours)")
    b2 = ax.bar(x + 0.2, mndwi, 0.4, color=GREY, label="MNDWI baseline")
    ax.bar_label(b1, fmt="%.3f", fontsize=9)
    ax.bar_label(b2, fmt="%.3f", fontsize=9)
    ax.set_xticks(x, labels)
    ax.set_ylim(0, 0.85)
    ax.set_ylabel("score")
    ax.set_title("Flood-eye segmentation on real Dhemaji Sentinel-2 patches\n"
                 "(full training run: 36/12/12 patches, CPU)", fontsize=11,
                 color=SAM_BLUE)
    ax.legend(fontsize=9, frameon=False)
    ax.spines[["top", "right"]].set_visible(False)
    src(fig, "source: results/segmentation_metrics.json (full run)")
    fig.savefig(FIG / "fig_segmentation_compare.png", dpi=200)
    plt.close(fig)


def fig_pipeline_qc():
    """Data-plane QC: rows processed per stage — proves the automated cleaner."""
    qc = pd.read_csv(REPO / "data/clean/qc_report.csv")
    piv = (qc.groupby(["source", "stage"]).size().unstack(fill_value=0))
    fig, ax = plt.subplots(figsize=(9.2, 3.6), constrained_layout=True)
    im = ax.imshow(piv.values, cmap="Blues", aspect="auto")
    ax.set_xticks(range(piv.shape[1]), piv.columns, fontsize=8.5)
    ax.set_yticks(range(piv.shape[0]), piv.index, fontsize=9)
    for i in range(piv.shape[0]):
        for j in range(piv.shape[1]):
            v = piv.values[i, j]
            if v:
                ax.text(j, i, int(v), ha="center", va="center", fontsize=8,
                        color="white" if v > piv.values.max() / 2 else "#333")
    ax.set_title("Automated cleaning pipeline — QC checks per source × stage "
                 "(green = clean, numbers = checks fired)", fontsize=11,
                 color=SAM_BLUE)
    src(fig, "source: data/clean/qc_report.csv · clean_data.py run "
             "2026-11-28")
    fig.savefig(FIG / "fig_pipeline_qc.png", dpi=200)
    plt.close(fig)


def fig_station_map():
    """7-station network map (real lat/lon, river names)."""
    pts = {
        "Brahmaputra_Tezpur": (26.62, 92.85), "Siang_Pasighat": (28.07, 95.33),
        "Subansiri": (27.30, 94.20), "Jiadhal_Dhemaji": (27.42, 94.60),
        "Ganga_Patna": (25.62, 85.15), "Gandak_Bettiah": (26.47, 84.53),
        "Bagmati_Muzaffarpur": (26.12, 85.39),
    }
    fig, ax = plt.subplots(figsize=(5.6, 4.6), constrained_layout=True)
    xs = [p[1] for p in pts.values()]
    ys = [p[0] for p in pts.values()]
    ax.scatter(xs, ys, s=90, color=SAM_BLUE, zorder=3, edgecolor="white")
    for name, (la, lo) in pts.items():
        ax.annotate(name.replace("_", " "), (lo, la), textcoords="offset points",
                    xytext=(8, -4), fontsize=8)
    # India envelope box (visual context)
    ax.set_xlim(84, 96); ax.set_ylim(24.8, 29)
    ax.grid(alpha=0.3, ls=":")
    ax.set_xlabel("longitude"); ax.set_ylabel("latitude")
    ax.set_title("VaruMitra monitoring network — 7 real GloFAS nodes\n"
                 "Brahmaputra (Assam) + Ganga (Bihar) basins", fontsize=11,
                 color=SAM_BLUE)
    src(fig, "source: download_discharge.py DISCHARGE_POINTS")
    fig.savefig(FIG / "fig_station_map.png", dpi=200)
    plt.close(fig)


def main():
    fig_station_map(); print("station map ok")
    fig_pipeline_qc(); print("qc ok")
    try:
        fig_forecast_skill(); print("forecast ok")
    except FileNotFoundError:
        print("forecast metrics not ready")
    fig_discharge_history(); print("discharge ok")
    fig_segmentation_compare(); print("segmentation ok")


if __name__ == "__main__":
    main()
