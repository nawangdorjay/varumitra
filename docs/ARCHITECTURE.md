# VaruMitra — Architecture Document (deep dive)

**Status:** v1.0 · **Scope:** how the system is built, why each choice is state-of-the-art,
and how every piece is testable in a classroom / laptop setting.

---

## 1. System context (C4 level-1)

VaruMitra is a **batch-inference hybrid**: satellite inference runs daily (fresh Sentinel-2
passes), river forecasting runs daily (00:00 IST refresh for 72 h horizon), voice and
routing are interactive (seconds). One FastAPI service exposes all capabilities so the
district dashboard and the voice bot call the same API — a single source of truth.

```
        ┌──────────────┐  daily   ┌──────────────────────┐
 Sentinel-2 ─────▶ │ U-Net eye    │ ─────▶ │ /segment → masks    │
        (Copernicus)└──────────────┘        │      │
                                           ▼  ▼ ▼
 IMD rain ──┐                          ┌──────────────────┐     ┌────────────────┐
 CWC/GloFAS ┴▶ LSTM brain (daily) ───▶ │ FastAPI service  │ ──▶ │ District        │
                                           │ /forecast /route │     │ dashboard      │
 WhatsApp voice ──▶ STT ──▶ intent ─────▶ │ /report-voice     │     │ (web)          │
 OSM roads/shelters ──▶ router graph ──▶ └──────────────────┘     └────────────────┘
```

## 2. Layer-by-layer decisions

### 2.1 Data plane — "collect" (idempotent fetchers)
Each source has a fetcher in `src/collect/`. All fetchers:
- write raw bytes exactly as received into `data/raw/<source>/YYYYMMDD/` (immutable),
- never retry-storm (exponential back-off, one retry),
- emit a fetch log line (URL, size, sha256) consumed later by `clean_data.py`.

Why raw-then-clean separation: the SIC report template demands §2.1 *Data Acquisition*
and §3.1 *Data Preprocessing* as separate sections — the repo structure IS the report
structure, so evidence for the jury is one folder away.

### 2.2 Data plane — "clean" (the automated quality gate)
`src/clean/clean_data.py` is the **single, reusable cleaning pipeline** (the user-facing
"one Python file that automates data cleaning and formatting"). It is source-agnostic:
it walks `data/raw/<source>/` and applies the following stages, in order, per file:

1. **Integrity** — sha256 vs. manifest, magic-byte sniffing (GeoTIFF vs. netCDF vs. CSV),
   zero-byte / HTML-error-body detection (a failed download that saved an error page).
2. **Parsing** — the right reader per magic bytes (rasterio/GDAL for GeoTIFF, netCDF4
   for GRD/NC, pandas for CSV, pyproj/GeoJSON for vectors).
3. **Missing-value normalisation** — sentinel values (−999, 999.9, NaN, blank) → `NaN`
   in one canonical frame; then gaps ≤ 3 steps get time-interpolation, longer gaps are
   flagged and **kept as NaN** (never silently fabricated).
4. **Coordinate/crs unification** — everything reprojected to EPSG:4326 for storage and
   EPSG:32644/45 (UTM 44N/45N, Brahmaputra basin) for area/distance math; rasters are
   band-aligned to the same 10 m grid + bounds snap.
5. **Temporal harmonisation** — sub-daily → daily max (rainfall) / daily mean
   (discharge); timestamps → IST timezone; duplicates resolved by last-write-wins with
   a warning counter.
6. **Schema & range validation** — per-source physical plausibility rules
   (rain 0–500 mm/day, discharge 0–25,000 m³/s, lat/lon inside India envelope).
7. **Format** — Parquet (series), GeoJSON (vectors), Cloud-Optimised-style tiled
   GeoTIFF (rasters, via rasterio blocks + overviews), all with a `manifests.json` row.

Every stage writes a QC counter; the run ends with a printed table — this table is the
raw material for report §3.1 and the "Data Preprocessing" slide.

### 2.3 ML plane — segmentation (flood eye)
- **Model** — `unet_segmentation.py`: U-Net with ImageNet-pretrained **ResNet-18**
  encoder (torchvision), 4-channel input (B04 red, B03 green, B02 blue, B08 NIR — the
  WorldFloods S2 specification), `igmoid` sigmoid head, TTA (flip) at inference.
- **Why pretrained U-Net and not a transformer?** 10 m S2 chips + 509-event dataset size
  favours a conv net with ImageNet transfer; SegFormer et al. need more data/compute —
  we document this trade-off in the report (judges reward *reasoned* choices, not buzz).
- **Loss** — BCE + Dice (class imbalance: water ≪ land in most chips).
- **Metrics** — IoU (target ≥ 0.75), precision/recall on held-out **India** events
  (WorldFloods has a prescribed split; we re-split so all Indian events are test).
- **Training harness** — `train_segmentation.py`: AMP mixed precision, EarlyStop on
  val-IoU, cosine LR, one-cycle; logs to `runs/segmentation_metrics.json`.

### 2.4 ML plane — forecasting (72 h river brain)
- **Model** — `lstm_forecast.py`: encoder-decoder LSTM (2 layers, hidden 64) whose
  input tensor is `[rain(t-14…t), discharge(t-14…t), day-of-year sin/cos]` and target is
  `discharge(t+1…t+72)` at 6-h steps; a small head converts the trajectory to
  **P(danger-level crossing in 72 h)** with a calibrated threshold (Platt scaling on
  validation).
- **Metrics** — CSI (critical success index, the flood-forecasting standard), false
  alarm ratio, MAE per horizon step; targets CSI ≥ 0.6, FAR < 0.25.
- **Why LSTM over Transformer?** 6-h cadence, ~5-year series → ~3 000 train steps;
  inductive bias of recurrence wins at this data scale (documented trade-off).

### 2.5 Service plane
- `serving/api.py` — FastAPI with four endpoints; startup loads both checkpoints
  (lazy); Pydantic response models; `/health` reports model versions + last data date —
  the "is it stale?" check a district officer actually needs.
- `routing/shelter_router.py` — builds a routable `networkx.MultiDiGraph` from OSM
  ways, masks edges crossing the flood polygon (segment-vs-mask test), then A*/Dijkstra
  to nearest shelter; degrades to haversine nearest shelter when graph is unreachable.
- `voice/voice_agent.py` — pipeline: STT (Whisper/IndicWhisper, pluggable) →
  language-ID → intent (rule + keyword bank: "paani", "bahaav", "madad") →
  geo-resolve (village gazetteer fuzzy match) → damage ticket (structured JSON);
  the same flow is what the demo video shows with a pre-baked audio → text example.

### 2.6 Experience plane
- `dashboard/` — a **single-file HTML situation room** (`demo/index.html`): flood map
  (mask over satellite basemap image), forecast sparkline, shelter table, voice-flow
  mock, district KPI cards. No build step on purpose: opens on any laptop, is the demo
  video backdrop, and demonstrates "maturity as SW" (runs anywhere, zero install).

## 3. Cross-cutting concerns

| Concern | Mechanism |
|---|---|
| Reproducibility | `configs/*.yaml` + sha256 manifests + seeded RNG everywhere |
| Observability | every script writes a JSON line to `runs/` (what did it do, how long) |
| Inclusivity | voice-first UX, Hindi/Assamese/Bhojpuri, low-end Android assumption (WhatsApp) |
| Fail-safety | API degrades, router falls back, forecasts carry confidence |
| Security | no PII stored; voice notes deleted after transcription; tokens in env vars |

## 4. Mapping to the official templates

| Template | Where it is filled | Key point |
|---|---|---|
| Action Plan (docx) | `deliverables/VaruMitra_Action_Plan.docx` | Goal/Abstract/Method/Data/Outcome/Roles/Schedule |
| WBS (xlsx) | `deliverables/VaruMitra_WBS.xlsx` | 20-day Gantt, Done/In-progress/Delayed states |
| Final Report (docx) | `deliverables/VaruMitra_Final_Report.docx` | exact 6-section structure, real numbers |
| Presentation (pptx) | `deliverables/VaruMitra_Presentation.pptx` | official slide master reused |
| Evaluation Sheet | strategy section of the PPT + report §6 | rubric-aligned evidence, self-scored |
