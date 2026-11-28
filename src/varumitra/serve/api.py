"""FastAPI service exposing VaruMitra capabilities.

Endpoints (SRS section 4):
  GET  /health            service + model registry status
  GET  /forecast          72h discharge forecast from the latest window
  GET  /alerts            today's village alert broadcast (multilingual)
  POST /segment           water fraction for a submitted 512x512x4 patch
  POST /route             batch evacuation routing with flood cells
  POST /damage            register a damage report from a voice call

Run:  uvicorn varumitra.serve.api:app  (or `make serve`)
"""

from __future__ import annotations

import datetime as dt
import json
import pathlib

import numpy as np
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from ..config import AppConfig, load_config as _load_config
from ..models.datasets import HydroSequenceDataset, build_channels
from ..models.lstm_forecast import ForecastLSTM
from ..models.unet import UNet
from ..routing.shelter_router import ShelterRouter
from ..voice.agent import build_alerts, broadcast, load_forecast_metrics
from ..voice.dialog import DamageReport

app = FastAPI(title="VaruMitra", version="1.0.0",
              description="District flood intelligence and response API")

_STATE: dict = {}


class RouteRequest(BaseModel):
    requests: list[dict] = Field(..., min_length=1, max_length=1000)
    flood_cells: list[list[float]] = Field(default_factory=list,
                                           description="lon/lat boxes of water extent")


class DamageIn(BaseModel):
    village: str
    damage_type: str
    extent: str
    lang: str = "hi"


def bootstrap(cfg: AppConfig | None = None) -> dict:
    """Load checkpoints + router once per process."""
    if _STATE:
        return _STATE
    cfg = cfg or _load_config()
    seg_ck = torch_load(cfg.paths.registry / "segmentation" / "checkpoint.pt")
    fc_ck = torch_load(cfg.paths.registry / "forecast" / "checkpoint.pt")
    seg_model = UNet(in_ch=6, base=seg_ck["base"], depth=seg_ck["depth"])
    seg_model.load_state_dict(seg_ck["state_dict"])
    seg_model.eval()
    fc_model = ForecastLSTM()
    fc_model.load_state_dict(fc_ck["state_dict"])
    fc_model.eval()
    router = ShelterRouter(cfg.paths.clean / "osm" / "edges.csv",
                           cfg.paths.clean / "osm" / "nodes.csv",
                           cfg.routing.shelters)
    _STATE.update(config=cfg, seg=seg_model, seg_stats=seg_ck["stats"],
                  fc=fc_model, fc_stats=fc_ck["stats"], router=router)
    return _STATE


def torch_load(path: pathlib.Path) -> dict:
    import torch
    return torch.load(path, weights_only=False)


def predict_segmentation(patch: np.ndarray) -> dict:
    """patch: (512, 512, 4) float reflectance [red, green, nir, swir16]."""
    state = bootstrap()
    feats = build_channels(patch)[::2, ::2]
    norm = (feats - state["seg_stats"]["mean"]) / state["seg_stats"]["std"]
    import torch
    with torch.no_grad():
        logits = state["seg"](torch.from_numpy(
            norm.transpose(2, 0, 1)[None].astype(np.float32)))
        prob = torch.sigmoid(logits["logits"]).numpy()[0, 0]
    return {"water_fraction": float((prob > 0.5).mean().round(4)),
            "max_probability": float(prob.max().round(4))}


@app.get("/health")
def health() -> dict:
    state = bootstrap()
    return {"status": "ok", "district": state["config"].district.label,
            "models": ["segmentation", "forecast"],
            "router_edges": len(state["router"].graph.edges),
            "time": dt.datetime.now(dt.timezone.utc).isoformat()}


@app.get("/forecast")
def forecast() -> dict:
    import torch
    state = bootstrap()
    merged = state["config"].paths.clean / "hydro" / "merged_daily.csv"
    window = HydroSequenceDataset(merged, "test", stats=state["fc_stats"])
    x, _ = window[len(window) - 1]                  # latest 30-day window
    with torch.no_grad():
        y = state["fc"](x[None].float())
    stats = state["fc_stats"]
    m3s = np.expm1(y.numpy()[0] * stats["d_std"] + stats["d_mean"])
    return {"district": state["config"].district.label,
            "issued_at": dt.datetime.now(dt.timezone.utc).isoformat(),
            "horizon_hours": [24, 48, 72],
            "discharge_m3s": [round(float(v), 2) for v in m3s],
            "source": "encoder_decoder_lstm on GloFAS + NASA POWER"}


@app.get("/alerts")
def alerts(lang: str = "hi") -> dict:
    state = bootstrap()
    metrics = load_forecast_metrics(state["config"])
    out = broadcast(state["config"], build_alerts(state["config"], metrics), lang=lang)
    return {"lang": lang, "alerts": out}


@app.post("/segment")
def segment(patch: list) -> dict:
    arr = np.asarray(patch, dtype=np.float32)
    if arr.shape != (512, 512, 4):
        raise HTTPException(400, f"expected shape (512,512,4), got {arr.shape}")
    return predict_segmentation(arr)


@app.post("/route")
def route(req: RouteRequest) -> dict:
    state = bootstrap()
    if req.flood_cells:
        state["router"].set_flood_cells([tuple(c) for c in req.flood_cells])
    results = state["router"].plan(req.requests)
    return {"count": len(results),
            "routed": sum(1 for r in results if r.status == "routed"),
            "results": [r.__dict__ for r in results]}


@app.post("/damage")
def damage(rep: DamageIn) -> dict:
    state = bootstrap()
    report = DamageReport(village=rep.village, damage_type=rep.damage_type,
                           extent=rep.extent, lang=rep.lang, complete=True)
    dest = state["config"].paths.results / "damage_reports.jsonl"
    dest.parent.mkdir(parents=True, exist_ok=True)
    with open(dest, "a", encoding="utf-8") as fh:
        fh.write(report.to_json() + "\n")
    return {"registered": True, "report": json.loads(report.to_json())}


def main(argv: list | None = None) -> int:   # `varumitra-serve`
    import argparse
    import uvicorn
    parser = argparse.ArgumentParser(prog="varumitra-serve")
    parser.add_argument("--config", default=None)
    parser.add_argument("--port", type=int, default=8000)
    args = parser.parse_args(argv)
    cfg = _load_config(args.config)
    bootstrap(cfg)
    uvicorn.run(app, host="0.0.0.0", port=args.port)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
