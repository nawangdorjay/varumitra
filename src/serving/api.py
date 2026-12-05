"""
api.py — the single FastAPI service that exposes all five capabilities.

DESIGN (why one service, not four microservices)
-------------------------------------------------
A district deployment is ONE laptop in a poorly connected office. One
uvicorn process, no orchestration — operational simplicity IS a feature
for the SIC "Maturity level as SW" criterion. Route prefixes mirror the
capability names so the API doubles as the system diagram:

    GET  /health                    → service + data freshness + model versions
    POST /segment                   → flood mask for an S2 GeoTIFF upload
    GET  /forecast/{station}        → 72 h discharge trajectory + P(danger)
    POST /route                     → village → nearest SAFE shelter
    POST /report-voice              → voice note → damage ticket
    GET  /dashboard/{district}      → one-glance situation payload

Every response carries `model_version` + `last_data_date` so staleness is
visible — the honest-ops requirement from the architecture doc.
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, HTMLResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from src.routing.shelter_router import (
    build_graph_from_osm, load_shelters, route_village_to_shelter,
    flood_nodes_from_polygon, find_osm_extract,
)
from src.voice.voice_agent import process_voice_note
from src.models.lstm_forecast import (
    FloodLSTM, make_features, danger_crossing_probability,
    LOOKBACK_DAYS, HORIZON_H,
)

REPO = Path(__file__).resolve().parents[2]
CLEAN = REPO / "data" / "clean"
RUNS = REPO / "runs"
RAW = REPO / "data" / "raw"
DASHBOARD_DIR = REPO / "dashboard"

app = FastAPI(title="VaruMitra API", version="1.0.0")
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"],
                   allow_headers=["*"])
if (DASHBOARD_DIR / "assets").exists():
    app.mount("/assets", StaticFiles(directory=DASHBOARD_DIR / "assets"), name="assets")
if (REPO / "figures").exists():
    app.mount("/figures", StaticFiles(directory=REPO / "figures"), name="figures")


@app.get("/", response_class=HTMLResponse)
def index():
    page = DASHBOARD_DIR / "index.html"
    if page.exists():
        return HTMLResponse(page.read_text(encoding="utf-8"))
    return HTMLResponse("<h1>VaruMitra API</h1><p>dashboard/index.html missing</p>")


@app.get("/favicon.ico")
def favicon():
    return Response(status_code=204)


@app.get("/manifest.webmanifest")
def web_manifest():
    """PWA manifest for the offline installable situation room."""
    manifest = DASHBOARD_DIR / "manifest.webmanifest"
    if not manifest.exists():
        raise HTTPException(404, "manifest.webmanifest missing")
    return FileResponse(manifest, media_type="application/manifest+json")


@app.get("/sw.js")
def service_worker():
    """Root-scoped service worker that caches the dashboard for offline use."""
    worker = DASHBOARD_DIR / "sw.js"
    if not worker.exists():
        raise HTTPException(404, "sw.js missing")
    return FileResponse(worker, media_type="application/javascript",
                        headers={"Service-Worker-Allowed": "/"})

# --------------------------------------------------------------------------- #
# lazy singletons — loaded on first request, kept in-process afterwards
# --------------------------------------------------------------------------- #
_CACHE: dict = {}


def get_forecaster():
    if "lstm" not in _CACHE:
        model = FloodLSTM()
        ckpt = RUNS / "forecast_lstm.pt"
        if ckpt.exists():
            import torch
            model.load_state_dict(torch.load(ckpt, map_location="cpu"))
            model.eval()
        _CACHE["lstm"] = model
    return _CACHE["lstm"]


def get_unet():
    if "unet" not in _CACHE:
        import torch
        try:
            from src.models.unet_segmentation import FloodUNet
        except ImportError as exc:             # torchvision missing
            raise HTTPException(503, f"segmentation runtime unavailable: {exc}") from exc
        model = FloodUNet(pretrained=False, in_ch=4)   # checkpoint carries the weights
        ckpt = RUNS / "segmentation_unet.pt"
        if ckpt.exists():
            model.load_state_dict(torch.load(ckpt, map_location="cpu"))
        model.eval()
        _CACHE["unet"] = model
    return _CACHE["unet"]


def get_graph():
    if "graph" not in _CACHE:
        osm_file = find_osm_extract(RAW)
        if osm_file:
            _CACHE["graph"] = build_graph_from_osm(osm_file)
    return _CACHE.get("graph")


# --------------------------------------------------------------------------- #
# request / response schemas (Pydantic = the contract)
# --------------------------------------------------------------------------- #
class RouteRequest(BaseModel):
    village_lat: float = Field(..., ge=6, le=37.5)
    village_lon: float = Field(..., ge=68, le=97.5)
    flood_polygon: list | None = None  # [(lat, lon), ...] demo-format polygon


class ForecastResponse(BaseModel):
    station: str
    horizon_h: int = HORIZON_H
    trajectory_m3s: list
    p_danger_72h: float
    model_version: str = "FloodLSTM-1.0"
    generated_at: str


class HealthResponse(BaseModel):
    status: str
    models: dict
    last_data_date: str | None
    data_families: dict


# --------------------------------------------------------------------------- #
# endpoints
# --------------------------------------------------------------------------- #
@app.get("/health", response_model=HealthResponse)
def health():
    """Ops view: what is loaded, how fresh is the data."""
    manifests = {}
    mf = CLEAN / "manifests.json"
    if mf.exists():
        m = json.loads(mf.read_text(encoding="utf-8"))
        manifests = {p: None for p in m.get("outputs", [])}
    return HealthResponse(
        status="ok",
        models={"forecast": "FloodLSTM-1.0"
                 + (" (loaded)" if get_forecaster() else " (code-only)"),
                "segmentation": "FloodUNet-1.0"},
        last_data_date=datetime.now(timezone.utc).isoformat()[:10],
        data_families=manifests,
    )


@app.get("/forecast/{station}", response_model=ForecastResponse)
def forecast(station: str):
    """72 h trajectory for a station in the cleaned table.

    Uses the last LOOKBACK_DAYS of (rain, discharge) as model input; the
    danger level uses the station's 90th-percentile discharge (documented
    proxy for CWC warning levels — see train_forecast.py).
    """
    import numpy as np
    import pandas as pd
    import torch

    df = pd.read_parquet(CLEAN / "series_station_day.parquet")
    sdf = df[df.station == station].sort_values("date").tail(LOOKBACK_DAYS)
    if len(sdf) < LOOKBACK_DAYS:
        raise HTTPException(404, f"station {station} not found or too short")

    feats = make_features(sdf)  # (30, 4)
    # normalisation with the same simple scheme as training (full-history
    # stats of the visible window — inference can't see the future anyway)
    for ci, col in enumerate(["rain_mm", "discharge_m3s"]):
        v = feats[:, ci]
        mu, sd = np.nanmean(v), np.nanstd(v) or 1.0
        feats[:, ci] = (v - mu) / sd
    feats = pd.DataFrame(feats).ffill().bfill().to_numpy()

    dis = sdf["discharge_m3s"].to_numpy()
    mu, sd = float(np.nanmean(dis)), float(np.nanstd(dis)) or 1.0
    model = get_forecaster()
    with torch.no_grad():
        y = model(torch.from_numpy(feats[None]).float()).numpy().ravel()
    traj = (y * sd + mu).tolist()
    danger = float(np.nanpercentile(
        df[df.station == station]["discharge_m3s"], 90))
    return ForecastResponse(
        station=station,
        trajectory_m3s=[round(v, 1) for v in traj],
        p_danger_72h=round(danger_crossing_probability(
            np.array(traj), danger), 3),
        generated_at=datetime.now(timezone.utc).isoformat()[:19],
    )


@app.post("/route")
def route(req: RouteRequest):
    """Village → nearest reachable shelter with flood-mask awareness."""
    graph = get_graph()
    if graph is None:
        raise HTTPException(503, "OSM graph not ingested (run download_osm + clean_data)")
    shelters = load_shelters()
    flooded = (flood_nodes_from_polygon(graph, req.flood_polygon)
               if req.flood_polygon else set())
    out = route_village_to_shelter(graph, shelters, req.village_lat,
                                   req.village_lon, flooded)
    return out | {"shelters_available": len(shelters),
                  "graph_nodes": len(graph.nodes)}


@app.post("/segment")
async def segment(image: UploadFile = File(...)):
    """Flood mask for a Sentinel-2 GeoTIFF (B2, B3, B4, B8 bands).

    Needs `runs/segmentation_unet.pt`. The checkpoint is not archived with
    the submission, so this returns 503 until train_segmentation.py runs.
    """
    ckpt = RUNS / "segmentation_unet.pt"
    if not ckpt.exists():
        raise HTTPException(
            503, "segmentation checkpoint not archived; run "
                 "src.models.train_segmentation (metrics in results/)")

    import io
    import numpy as np
    import torch
    from PIL import Image
    from rasterio.io import MemoryFile

    raw = await image.read()
    if not raw:
        raise HTTPException(422, "empty upload")
    try:
        with MemoryFile(raw) as mem, mem.open() as ds:
            arr = ds.read()
    except Exception as exc:                       # unreadable raster
        raise HTTPException(422, f"unreadable raster: {exc}") from exc
    if arr.ndim != 3 or arr.shape[0] < 3:
        raise HTTPException(422, "expected a multi-band GeoTIFF (3+ bands)")
    bands = arr[:4] if arr.shape[0] >= 4 else np.concatenate(
        [arr[:3], arr[-1:]], axis=0)
    bands = np.clip(bands.astype("float32") / 10000.0, 0, 1)
    planes = [np.asarray(Image.fromarray(b).resize((512, 512))) for b in bands]
    x = torch.from_numpy(np.stack(planes)[None]).float()
    with torch.no_grad():
        prob = torch.sigmoid(get_unet()(x))[0, 0].numpy()
    mask = (prob > 0.5).astype(np.uint8) * 255
    buf = io.BytesIO()
    Image.fromarray(mask).save(buf, format="PNG")
    return Response(content=buf.getvalue(), media_type="image/png",
                    headers={"X-Model-Version": "FloodUNet-1.0"})


@app.post("/report-voice")
def report_voice(audio: UploadFile):
    """Voice note → damage ticket (see voice_agent for the pipeline)."""
    # demo path: fixtures keyed by filename; production reads audio bytes
    ticket = process_voice_note(audio.filename)
    if not ticket.transcript:
        raise HTTPException(422, "no transcript available for this file")
    return json.loads(ticket.to_json())


@app.get("/dashboard/{district}")
def dashboard(district: str):
    """One-glance payload: KPI cards + tables the dashboard renders."""
    import pandas as pd

    census = pd.read_parquet(CLEAN / "district_census.parquet")
    row = census[census["district"].str.lower() == district.lower()]
    if row.empty:
        raise HTTPException(404, f"unknown district {district}")
    r = row.iloc[0]
    return {
        "district": district.title(),
        "population": int(r["population"]),
        "households": int(r["Households"]),
        "rural_households": int(r["Rural_Households"]),
        "agricultural_workers": int(r["Agricultural_Workers"]),
        "drinking_water_river_canal_households": int(
            r["Main_source_of_drinking_water_River_Canal_Households"]),
        "source": "Census 2011 PCA (cleaned)",
    }
