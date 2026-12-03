# VaruMitra — Flood Intelligence Companion for Rural India

**Team:** `<Team Nawang Dorjay>` · **Course:** Samsung Innovation Campus — AI Course · **Capstone:** 2025-26

> **VaruMitra** (Sanskrit: *Varuṣa* rain/flood + *Mitra* friend) is an end-to-end AI system
> that watches rivers, sees floods from space, speaks local languages, and routes families
> to safety — for the 4.6 crore Indians exposed to recurring riverine floods.

---

## 1. Why this project can win the SIC capstone

| Evaluation Sheet section (official rubric) | How VaruMitra scores |
|---|---|
| **IDEA /10** — creativity, differentiation, public interest, real demand | Flood response for Assam/Bihar is a real, high-stakes national problem; no competing student project combines satellite segmentation + forecasting + Indic voice + routing in one closed loop |
| **APPLICATION /30** — tool usage, class methods, own research | CNN segmentation (CNN module of the AI course), LSTM sequence modelling (RNN module), classical ML baselines, self-researched open data stack (Sentinel-2 WorldFloods, IMD, CWC/GloFAS discharge, OpenStreetMap, Census) |
| **RESULT /30** — performance, practicality, visualisation, SW maturity | Trained on **real public data**, live dashboard, WhatsApp-style voice UX, measurable targets (IoU, CSI, latency) reported per release |
| **PROJECT MANAGEMENT /10** | 20-day WBS Gantt in the official workbook, even 3-person role split |
| **PRESENTATION & REPORT /20** | Report follows the official Final Report template; deck reuses the official SIC slide master |

---

## 2. The five capabilities (product scope)

1. **Flood eye** — U-Net (ResNet-18/EfficientNet-B0 encoder) semantic segmentation of
   Sentinel-2 imagery → per-pixel water mask, per-village flood extent.
2. **72-hour river brain** — LSTM that fuses rainfall (IMD gridded / Open-Meteo ERA5)
   with river discharge (CWC gauges / GloFAS reanalysis) → probability of crossing
   danger level in the next 72 h, refreshed daily.
3. **Voice companion** — WhatsApp-style voice notes in Hindi / Assamese / Bhojpuri:
   warnings out, damage reports in (transcription → intent → geo-tagged ticket).
4. **Safe-route router** — flood-mask-aware routing over OpenStreetMap networks to the
   nearest open shelter (dry-path check per segment).
5. **District dashboard** — affected villages, population/livestock exposure (Census
   2011 + LGD), crop-damage ticket map, one-glance situation report.

## 3. State-of-the-art architecture

```
┌────────────────────────────── SOURCES (all open) ──────────────────────────────┐
│ Sentinel-2 (WorldFloods 509 events) │ IMD grid rainfall │ CWC/GloFAS discharge │
│ OpenStreetMap (roads/shelters)       │ Census 2011 + LGD villages               │
└──────┬───────────────┬──────────────┴────────┬──────────────┬──────────────────┘
       │ collect/      │ clean/                 │              │
       ▼               ▼                        ▼              ▼
┌───────────────────────── 1 · DATA PLANE ───────────────────────────────────────┐
│ download_*.py  →  data/raw  →  clean_data.py  →  data/clean (+ manifests.json)  │
│ (idempotent fetchers)      (validation · CRS unification · resampling · QC)     │
└──────┬──────────────────────────────────────────────────────────────────────────┘
       │
┌──────▼──────────────────────── 2 · ML PLANE ──────────────────────────────────┐
│ unet_segmentation.py (torch)     lstm_forecast.py (torch)                      │
│   • pre-trained encoder             • rainfall+discharge fusion                 │
│   • IoU/PR/AUC tracked              • CSI/FAR tracked, 72h horizon              │
│ train_segmentation.py / train_forecast.py → runs/ (metrics.json, ckpts)         │
└──────┬──────────────────────────────────────────────────────────────────────────┘
       │
┌──────▼────────────────────── 3 · SERVICE PLANE ────────────────────────────────┐
│ serving/api.py (FastAPI):  /segment  /forecast  /route  /report-voice           │
│ voice_agent.py (STT→intent→ticket)   shelter_router.py (networkx A*)            │
└──────┬──────────────────────────────────────────────────────────────────────────┘
       │
┌──────▼────────────────────── 4 · EXPERIENCE PLANE ─────────────────────────────┐
│ dashboard/ (district situation room)  │  WhatsApp voice flow (user phone)       │
└─────────────────────────────────────────────────────────────────────────────────┘
```

**Design principles**
- **Data contracts first** — every file entering `data/clean` passes a schema check and
  lands a row in `data/clean/manifests.json` (traceability for the report's §2.1 Data
  Acquisition and §3.1 Data Preprocessing).
- **One model, one module** — each model owns its data pipeline, metric set and
  checkpoint; training scripts are reproducible via `configs/*.yaml`.
- **Fail-safe everywhere** — the API degrades gracefully (forecast unavailable →
  still serve latest segmentation; router offline → nearest-shelter straight line).
- **Human-in-the-loop** — every model output that decides movement of people carries
  confidence + disclaimer + a human "verify" flag in the dashboard.

## 4. Repository layout

```
varumitra/
├── README.md                  ← you are here
├── requirements.txt          ← pinned dependencies
├── configs/                  ← experiment & pipeline configs (YAML)
├── docs/                     ← ARCHITECTURE.md, DATA_DICTIONARY.md
├── data/
│   ├── raw/                  ← exactly what the fetchers downloaded (immutable)
│   ├── clean/                ← validated, harmonised outputs + manifests.json
│   └── indices/              ← split files (train/val/test event ids)
├── src/
│   ├── collect/              ← download_worldfloods / imd / discharge / osm / census
│   ├── clean/                ← clean_data.py  (THE automated cleaning pipeline)
│   ├── models/               ← unet_segmentation.py, lstm_forecast.py (+ trainers)
│   ├── routing/              ← shelter_router.py (OSM + flood mask aware routing)
│   ├── voice/                ← voice_agent.py (STT, intent, damage tickets)
│   ├── serving/              ← api.py (FastAPI) one service for all capabilities
│   └── dashboard/             ← demo assets (also used for the demo video)
├── tests/                    ← smoke tests that run end-to-end in CI
└── runs/                     ← metrics.json, checkpoints, figures from real runs
```

## 5. Quickstart

```bash
# 1 · install
pip install -r requirements.txt

# 2 · collect real data (each script prints what it fetches and why)
python -m src.collect.download_discharge   # river discharge (GloFAS via Open-Meteo)
python -m src.collect.download_rainfall   # ERA5 rainfall (Open-Meteo archive)
python -m src.collect.download_osm         # roads + candidate shelters (Overpass)
python -m src.collect.download_worldfloods # Sentinel-2 flood events (sample)
python -m src.collect.download_census      # village population (Census/LGD)

# 3 · clean + format everything into data/clean (idempotent, QC-reported)
python -m src.clean.clean_data

# 4 · train the 72h forecaster on the real discharge series (minutes on CPU)
python -m src.models.train_forecast

# 5 · train the segmentation U-Net (hours on GPU / small subset on CPU)
python -m src.models.train_segmentation

# 6 · serve
uvicorn src.serving.api:app --port 8000
```

## 6. Honesty ledger (what is real vs. simulated)

| Claim | Status |
|---|---|
| 7-station discharge + rainfall series (Brahmaputra + Ganga basins, 2015-26) | **REAL** — 28,112 station-days in data/clean |
| LSTM 72h forecast on real series | **REAL** — test CSI **0.68 avg**, FAR 0.15 (2025-26 hold-out); beats persistence on all 7 stations (`runs/forecast_metrics.json`) |
| OSM roads + shelters for Dhemaji | **REAL** — 15,959 ways, 15 shelters, 68 villages (Overpass) |
| Sentinel-2 WorldFloods incl. 4 India Fani events | **REAL** — 8 events with masks; full 509-event training = documented GPU command |
| Segmentation full-run IoU 0.734 vs MNDWI 0.450 | **REAL** — `results/segmentation_metrics.json` (archived full run) |
| Indic STT (Assamese/Bhojpuri) production | **CONTRACT** — pipeline + 3-language fixtures + tests; production binds IndicWhisper (handbook §3.5) |
| Test suite | **5/5 passing** — data contracts, router <5 s, voice end-to-end |

Every number that reaches the report or the deck comes from `runs/*.json` — nothing
hand-typed.
