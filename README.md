# VaruMitra — Flood Intelligence Companion for Rural India

**Team:** Nawang Dorjay · **Course:** Samsung Innovation Campus — AI Course · **Capstone:** 2025-26
**District focus:** Dhemaji, Assam (Brahmaputra and Jiadhal basins)

VaruMitra (Sanskrit: *varṣa* — rain/flood, *mitra* — friend) is an offline-first flood
intelligence companion for rural India. It watches river levels, maps flood extent from
open satellite imagery, speaks Hindi, Assamese and Bhojpuri, and routes families to the
nearest safe shelter — all on a single laptop with a local FastAPI service.

---

## 1. What it does

| Capability | Implementation |
|---|---|
| **Flood eye** | Attention U-Net with deep supervision on Sentinel-2 L2A; per-pixel water mask and per-village flood extent |
| **72-hour river brain** | Encoder–decoder LSTM fusing rainfall (NASA POWER / ERA5, with an IMD adapter) and discharge (GloFAS via Open-Meteo); P(crossing danger level) for 24/48/72 h |
| **Voice companion** | WhatsApp-style voice notes in Hindi / Assamese / Bhojpuri: warnings out, damage reports in (transcript → language → intents → geo-tagged ticket) |
| **Safe-route router** | Flood-mask-aware A* over OpenStreetMap; nearest open shelter with a dry-path check per segment |
| **District dashboard** | Affected villages, population and livestock exposure (Census 2011 + LGD), damage-ticket map, one-glance situation report |

## 2. Architecture

```
 SOURCES (all open)
 Sentinel-2 (WorldFloods / L2A) · NASA POWER & ERA5 rainfall · GloFAS discharge
 OpenStreetMap roads & shelters · Census 2011 + LGD villages
        │
        ▼
 1 · DATA PLANE      src/collect/*  →  data/raw  →  src/clean/clean_data.py
                     validation · CRS unification · resampling · QC report
        │
        ▼
 2 · ML PLANE        src/models/unet_segmentation.py · src/models/lstm_forecast.py
                     train_forecast.py / train_segmentation.py  →  runs/
        │
        ▼
 3 · SERVICE PLANE   src/serving/api.py (FastAPI): /segment /forecast /route
                     /report-voice /dashboard
        │
        ▼
 4 · EXPERIENCE      dashboard/ (situation room, PWA, offline cache)
                     WhatsApp-style voice flow on the user's phone
```

Design rules: validated data contracts with a manifest per ingest, one model per module,
graceful degradation in the API (forecast unavailable → still serve segmentation), and a
human "verify" flag on every output that moves people.

## 3. Repository layout

```
varumitra/
├── configs/            experiment and pipeline configs (YAML)
├── dashboard/          district situation room (HTML/CSS/JS, PWA, offline cache)
├── data/
│   ├── clean/          validated outputs + manifests.json (committed: ~0.5 MB)
│   ├── indices/        train/val/test split files
│   └── raw/            fetcher output (git-ignored, reproducible)
├── docs/               ARCHITECTURE.md, EVALUATION.md
├── deliverables/       final report, deck, links sheet, action plan, WBS
├── figures/            report and deck figures generated from results
├── results/            final metrics per capability (JSON)
├── runs/               training logs, checkpoints, metrics
├── src/
│   ├── collect/        NASA POWER, GloFAS, IMD, OSM, Sentinel-2, Census, WorldFloods
│   ├── clean/          cleaning, QC and manifest pipeline
│   ├── models/         U-Net segmentation, LSTM forecaster, trainers, metrics
│   ├── routing/        OSM graph + flood-aware shelter routing
│   ├── serving/        single FastAPI service
│   ├── voice/          STT boundary, intent scoring, damage tickets
│   └── dashboard/      scripts that build the report, deck, SRS and handbook
├── tests/              end-to-end contract tests
├── requirements.txt
└── run_demo.bat        Windows one-click demo (QC + API + dashboard)
```

## 4. Results (held-out real data)

| Task | Metric | Value |
|---|---|---|
| Segmentation (15 scenes, 60 patches) | IoU, water-bearing patches | **0.734** (MNDWI baseline 0.450) |
| | Dice (test mean) | 0.584 |
| | IoU, pooled micro (3.3% water) | 0.082 |
| Forecast 72 h, 7 stations | mean CSI / mean FAR | **0.677** / 0.151 |
| Forecast 24 h (Dhemaji run) | CSI / FAR / MAE | **0.674** / 0.184 / 2.58 m³/s |
| Forecast 48 h (Dhemaji run) | CSI / FAR / MAE | 0.480 / 0.329 / 3.88 m³/s |
| Forecast 72 h (Dhemaji run) | CSI / FAR / MAE | 0.358 / 0.443 / 4.51 m³/s |
| Routing | 200 / 200 requests, 38,247-node graph | 4.21 s total, 26.7 min mean travel |
| Data | 7 stations × 4,016 days | 28,112 station-days |
| Tests | `pytest` | 4 passed, 1 skipped (router needs `data/raw`) |

Every number above is read from `results/*.json` and `runs/*.json`; nothing is typed by hand.
The pooled micro IoU is reported next to the water-bearing IoU because 3.3% of pixels are
water — the per-patch figure hides that class imbalance, and both belong in an honest report.

## 5. Data sources

| Source | Used for | Access |
|---|---|---|
| Sentinel-2 L2A (Copernicus) | water segmentation | STAC / WorldFloods v2 |
| NASA POWER rainfall (via Open-Meteo archive) | forecast driver | open API |
| GloFAS discharge (via Open-Meteo) | forecast target | open API |
| IMD gridded rainfall | production adapter (`imdlib`) | requires IMD server access |
| OpenStreetMap (Overpass) | roads, shelters | ODbL |
| Census 2011 + LGD | village population, exposure | open data |

Raw downloads are git-ignored; the cleaned outputs in `data/clean/` are committed so the
dashboard and API run without re-fetching anything.

## 6. Quickstart

```bash
python -m venv .venv
.venv\Scripts\activate          # Windows
pip install -r requirements.txt

# refresh data (optional — data/clean is already committed)
python -m src.collect.download_discharge
python -m src.collect.download_rainfall
python -m src.collect.download_osm
python -m src.collect.download_worldfloods
python -m src.collect.download_census
python -m src.clean.clean_data          # rebuild data/clean from raw
python -m src.clean.qc_report           # audit clean tables + write qc_report.csv

# train and evaluate (CPU-friendly defaults)
python -m src.models.train_forecast
python -m src.models.train_segmentation

# serve the dashboard + API
python -m uvicorn src.serving.api:app --host 127.0.0.1 --port 8000
```

On Windows, `run_demo.bat` does the QC report, starts the API and opens the dashboard in
Chrome. Tests: `python -m pytest -q`.

### API

| Route | Purpose |
|---|---|
| `GET /health` | service status, data freshness, model versions |
| `POST /segment` | flood mask for a Sentinel-2 GeoTIFF (needs the U-Net checkpoint; returns 503 when absent) |
| `GET /forecast/{station}` | 72 h discharge trajectory + P(danger) |
| `POST /route` | village → nearest safe shelter |
| `POST /report-voice` | voice note → damage ticket |
| `GET /dashboard/{district}` | one-glance situation payload |

## 7. Documentation

- `docs/ARCHITECTURE.md` — planes, contracts and failure modes
- `docs/EVALUATION.md` — metrics, baselines and interpretation
- `figures/` — the plots used in the report and deck
- `deliverables/` — the submitted report, deck, links sheet, action plan and WBS.
  The demo video, SRS and handbook stay in the SIC submission package because of their size.

## 8. Honesty ledger

| Claim | Status |
|---|---|
| 7-station discharge + rainfall series, 2015–2025 | **real** — 28,112 station-days in `data/clean` |
| 72 h LSTM forecast | **real** — 7-station mean CSI 0.677; Dhemaji run 0.674 / 0.480 / 0.358 by horizon |
| OSM roads and shelters for Dhemaji | **real** — 15,959 routable ways, 15 shelters, 68 villages |
| Sentinel-2 water segmentation | **real** — 15 scenes, 60 patches; water-bearing IoU 0.734 |
| Production Assamese/Bhojpuri STT | **contract** — pipeline, fixtures and tests; production binds IndicWhisper |
| IMD gridded rainfall | **adapter** — fetcher written; enabled when IMD access is available |

## 9. AI assistance

LLM-based coding and writing assistants were used for code review, documentation drafts and
figure generation. All experiments, data checks, numerical claims and final edits were
verified by the author.
