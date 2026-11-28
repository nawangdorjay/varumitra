"""vm.service — FastAPI boundary: REST API + dashboard SPA.

Endpoints (stable contract for the dashboard + the demo script):

  GET  /                     dashboard SPA
  GET  /api/health           liveness + which models are loaded
  POST /api/replay/start     reset engine to event step 0
  POST /api/replay/tick      advance one event step, full pipeline
  GET  /api/state            current frame (map PNG b64, exposure,
                             forecast, alerts, routing, metrics)
  POST /api/voice/alert      {lang, village, hours, shelter} -> script [+ mp3]
  POST /api/voice/intake     {village, digits:[..]} -> structured report
  POST /api/voice/text       {text} -> parsed damage report (post-ASR path)
  POST /api/routing/plan     recompute evacuation + relief plan
  GET  /api/models/metrics   trained-model metric cards

The service is demo-first (loads whatever checkpoints exist; /api/health
reports missing ones) so the dashboard always renders.
"""

from __future__ import annotations

import base64
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse, JSONResponse, Response
from pydantic import BaseModel

from vm.config import CONFIG, ML_DATA, ROOT
from vm.data.basin import build_demo_basin
from vm.voice.agent import IntakeSession, compose_alert, get_tts, parse_intake_text

ASSETS = ROOT / "assets"
DASHBOARD = ASSETS / "dashboard.html"

app = FastAPI(title="VaruMitra", version="0.1.0",
              description="Flood intelligence and response companion — demo district")


class EngineBox:
    """Lazy singleton: engine loads models on first use."""

    engine = None
    error: str | None = None


def get_engine():
    if EngineBox.engine is None and EngineBox.error is None:
        try:
            from vm.engine.replay import VaruMitraEngine
            EngineBox.engine = VaruMitraEngine()
        except Exception as e:                    # noqa: BLE001 — report to /api/health
            EngineBox.error = str(e)
    if EngineBox.engine is None:
        raise HTTPException(503, f"engine not ready: {EngineBox.error}")
    return EngineBox.engine


# ---------------------------------------------------------------- health / meta

@app.get("/api/health")
def health():
    seg_ok = (ML_DATA / "checkpoints" / "flood_unet.pt").exists()
    fc_ok = (ML_DATA / "checkpoints" / "quantile_lstm.pt").exists()
    return {"status": "ok", "seg_model": seg_ok, "forecast_model": fc_ok,
            "engine_error": EngineBox.error}


@app.get("/api/models/metrics")
def model_metrics():
    out = {}
    seg_p = ML_DATA / "checkpoints" / "seg_metrics.json"
    fc_p = ML_DATA / "checkpoints" / "forecast_metrics.json"
    if seg_p.exists():
        out["segmentation"] = json_lite(seg_p)
    if fc_p.exists():
        out["forecast"] = json_lite(fc_p)
    return out


def json_lite(p: Path):
    import json
    m = json.loads(p.read_text())
    return {k: v for k, v in m.items() if k != "history"}


# ---------------------------------------------------------------- replay

@app.post("/api/replay/start")
def replay_start():
    EngineBox.engine = None
    EngineBox.error = None
    eng = get_engine()
    return {"step": 0, "t_hours": 0, "level": round(eng.level, 3)}


@app.post("/api/replay/tick")
def replay_tick():
    eng = get_engine()
    rec = eng.tick()
    return rec


@app.get("/api/state")
def state():
    eng = get_engine()
    return JSONResponse(eng.state())


# ---------------------------------------------------------------- voice

class AlertReq(BaseModel):
    lang: str = "as"
    village: str = "V-101"
    hours: int = 18
    shelter: str = "S-04"
    want_audio: bool = False


@app.post("/api/voice/alert")
def voice_alert(req: AlertReq):
    alert = compose_alert(req.lang, req.village, req.hours, req.shelter)
    if req.want_audio:
        tts = get_tts("auto")
        try:
            audio = tts.synthesize(alert["script"], req.lang)
            alert["audio_b64"] = base64.b64encode(audio).decode()
            alert["tts_backend"] = tts.name
        except Exception as e:                   # noqa: BLE001
            alert["tts_error"] = str(e)
    return alert


class IntakeReq(BaseModel):
    village: str = "V-101"
    lang: str = "hi"
    digits: list[str] = ["1", "2", "1"]


@app.post("/api/voice/intake")
def voice_intake(req: IntakeReq):
    s = IntakeSession(lang=req.lang, village=req.village)
    prompts = [s.next_prompt()]
    for d in req.digits:
        nxt = s.feed(d)
        prompts.append(nxt)
    return {"prompts": prompts, "report": s.report()}


class TextReq(BaseModel):
    text: str
    village: str = ""
    lang: str = "hi"


@app.post("/api/voice/text")
def voice_text(req: TextReq):
    return parse_intake_text(req.text, req.village, req.lang)


# ---------------------------------------------------------------- routing

@app.post("/api/routing/plan")
def routing_plan():
    eng = get_engine()
    eng.routing = eng._plan_routing()
    return eng.routing


# ---------------------------------------------------------------- dashboard

@app.get("/", response_class=HTMLResponse)
def dashboard():
    if DASHBOARD.exists():
        return HTMLResponse(DASHBOARD.read_text())
    return HTMLResponse("<h1>VaruMitra</h1><p>dashboard.html missing</p>")


@app.get("/favicon.ico")
def favicon():
    return Response(status_code=204)
