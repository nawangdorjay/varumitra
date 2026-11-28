"""vm.engine — the district brain: event replay + live orchestration.

The engine wires every layer into one loop, exactly as the capstone
architecture promises:

    satellite tile -> U-Net water map -> exposure (villages)
                   -> quantile forecast (blocks, 72 h)
                   -> alerts (voice agent) when risk crosses
                   -> intake reports (voice agent)
                   -> routing plan (shelters + relief)

Two modes:
  * REPLAY: an archived event timeline (levels rising 0.30 -> 0.78) with
    fixed seeds — deterministic, offline, demo-safe. This is what the
    dashboard replays step by step.
  * LIVE: same loop on fresh inputs (real Sentinel-2 tile + latest gauge
    series), for the real-district deployment path.

Design constraint honored throughout: no LLM in any safety-critical loop;
the engine is deterministic given its inputs.
"""

from __future__ import annotations

import base64
import io
import json
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from vm.config import CONFIG, ML_DATA
from vm.data.basin import DemoBasin, build_demo_basin
from vm.exposure.overlay import block_summary, total_exposure, village_exposure
from vm.forecast.model import QuantileLSTM, risk_windows
from vm.routing.planner import assign_shelters, relief_runs
from vm.voice.agent import compose_alert
from vm.segmentation import infer as seg_infer

import torch


# ---------------------------------------------------------------- event timeline

@dataclass
class ReplayEvent:
    """Archived demo event: river level rises, peaks, recedes."""

    name: str = "Monsoon Event DEMO-2024-A"
    hours_total: int = 72
    steps: int = 9
    peak: float = 0.78
    start: float = 0.30

    def level_at(self, step: int) -> float:
        """Smooth rise -> peak -> recession across `steps` ticks."""
        t = step / max(1, self.steps - 1)
        if t < 0.55:                        # rising limb
            s = t / 0.55
            return self.start + (self.peak - self.start) * (s ** 1.7)
        s = (t - 0.55) / 0.45               # recession limb
        return self.peak - (self.peak - self.start) * (s ** 0.8)


# ---------------------------------------------------------------- engine

class VaruMitraEngine:
    def __init__(self, seg_ckpt: Path | None = None, fc_ckpt: Path | None = None,
                 basin: DemoBasin | None = None, event: ReplayEvent | None = None):
        self.basin = basin or build_demo_basin()
        self.event = event or ReplayEvent()
        self.device = "cuda" if torch.cuda.is_available() else "cpu"

        # --- load trained models (or train-on-demand mini versions)
        self.seg_model = self._load_seg(seg_ckpt)
        self.fc_model = self._load_fc(fc_ckpt)

        # --- runtime state
        self.step = 0
        self.level = self.event.level_at(0)
        self.water_mask = None
        self.prob = None
        self.exposed: list[dict] = []
        self.blocks: list[dict] = []
        self.totals: dict = {}
        self.forecast: list[dict] = []
        self.alerts: list[dict] = []
        self.reports: list[dict] = []
        self.routing: dict = {}
        self.run_log: list[dict] = []
        self._per_block_series: dict[int, dict] = {}
        self._init_block_series()

    # ------------------------------------------------------------ models

    def _load_seg(self, ckpt):
        import json as _json
        ckpt = ckpt or (ML_DATA / "checkpoints" / "flood_unet.pt")
        if not Path(ckpt).exists():
            raise FileNotFoundError(
                f"segmentation checkpoint missing: {ckpt} — run "
                "`python -m vm.segmentation.train` first")
        base = CONFIG.seg.base
        metrics_p = Path(ckpt).parent / "seg_metrics.json"
        if metrics_p.exists():
            base = int(_json.loads(metrics_p.read_text()).get("base", base))
        model = seg_infer.load_model(ckpt, CONFIG.seg.in_channels, base,
                                     device=self.device)
        return model

    def _load_fc(self, ckpt):
        import json as _json
        ckpt = ckpt or (ML_DATA / "checkpoints" / "quantile_lstm.pt")
        if not Path(ckpt).exists():
            raise FileNotFoundError(
                f"forecast checkpoint missing: {ckpt} — run "
                "`python -m vm.forecast.model` first")
        cfg = CONFIG.fc
        hidden = cfg.hidden
        metrics_p = Path(ckpt).parent / "forecast_metrics.json"
        if metrics_p.exists():
            hidden = int(_json.loads(metrics_p.read_text()).get("hidden", hidden))
        model = QuantileLSTM(hidden=hidden, layers=cfg.layers,
                             horizon=cfg.horizon, quantiles=cfg.quantiles)
        model.load_state_dict(torch.load(ckpt, map_location=self.device))
        model.eval()
        return model

    def _init_block_series(self):
        """Per-block input series (rain, wetness, gauge) evolved each tick —
        synthetic live telemetry. Danger level per block from DEM (riverine
        blocks lower)."""
        rng = np.random.default_rng(23)
        for b in self.basin.blocks:
            # blocks near the river get lower danger thresholds
            vs = [v for v in self.basin.villages if v["block"] == b["id"]]
            elev = float(np.mean([v["elev"] for v in vs]))
            self._per_block_series[b["id"]] = {
                "rainfall": rng.gamma(0.8, 2.0, CONFIG.fc.history).astype(np.float32),
                "wetness": np.full(CONFIG.fc.history, 0.25, dtype=np.float32),
                "gauge": np.full(CONFIG.fc.history, 1.1, dtype=np.float32),
                "danger": float(1.9 + 1.2 * elev),
            }

    # ------------------------------------------------------------ main tick

    def tick(self) -> dict:
        """Advance the event one step and run the full pipeline."""
        self.step += 1
        self.level = self.event.level_at(self.step)
        t0 = time.time()

        # 1) perception: basin-wide water map from the U-Net
        self.prob, self.water_mask = seg_infer.predict_basin(
            self.seg_model, self.basin, self.level, clouds=0.03, seed=40 + self.step)

        # 2) exposure: villages in the water
        self.exposed = village_exposure(self.water_mask, self.basin.villages)
        self.blocks = block_summary(self.exposed, self.basin.blocks)
        self.totals = total_exposure(self.exposed)

        # 3) prediction: per-block 72 h quantile paths + risk windows
        self.forecast = self._forecast_blocks()

        # 4) communication: alerts for HIGH-risk flooded villages
        self.alerts = self._gen_alerts()

        # 5) response: shelter assignment + relief runs
        self.routing = self._plan_routing()

        record = {
            "step": self.step, "t_hours": self.step * self.event.hours_total // self.event.steps,
            "level": round(self.level, 3),
            "water_frac": round(float(self.water_mask.mean()), 4),
            "totals": self.totals,
            "n_alerts": len(self.alerts),
            "n_assigned": len(self.routing.get("assignments", [])),
            "compute_ms": int((time.time() - t0) * 1000),
        }
        self.run_log.append(record)
        return record

    # ------------------------------------------------------------ forecast

    def _forecast_blocks(self) -> list[dict]:
        cfg = CONFIG.fc
        rng = np.random.default_rng(90 + self.step)
        out = []
        with torch.no_grad():
            for b in self.basin.blocks:
                st = self._per_block_series[b["id"]]
                # evolve telemetry: rainfall bursts during rise, gauge follows
                rain_now = rng.gamma(2.2, 3.5) * (1.0 + self.level)
                st["rainfall"] = np.roll(st["rainfall"], -1)
                st["rainfall"][-1] = rain_now
                st["wetness"] = np.roll(st["wetness"], -1)
                st["wetness"][-1] = float(np.clip(0.2 + 0.6 * self.level, 0, 1))
                st["gauge"] = np.roll(st["gauge"], -1)
                st["gauge"][-1] = 1.0 + 2.6 * self.level + rng.normal(0, 0.05)
                x = np.stack([st["rainfall"], st["wetness"], st["gauge"]], axis=1)
                xt = torch.from_numpy(x).float().unsqueeze(0).to(self.device)
                q = self.fc_model(xt).squeeze(0).cpu().numpy()     # (Q, 72)
                rw = risk_windows(q, st["danger"], cfg)
                out.append({"block": b["id"], "name": b["name"], **rw})
        out.sort(key=lambda r: (r["level"] != "HIGH", -r["peak_p50"]))
        return out

    # ------------------------------------------------------------ alerts

    def _gen_alerts(self) -> list[dict]:
        high_blocks = {r["block"] for r in self.forecast if r["level"] == "HIGH"}
        alerts = []
        for v in self.exposed:
            if not v["flooded"] or v["block"] not in high_blocks:
                continue
            lang = "as" if v["y"] < 128 else "bho"      # upper: Assamese, lower: Bhojpuri
            shelter = self._nearest_shelter_name(v)
            hours = min(72, max(6, 24 - int(12 * self.level)))
            alert = compose_alert(lang, v["name"], hours, shelter)
            alert["village_id"] = v["id"]
            alert["pop"] = v["pop"]
            alerts.append(alert)
        return alerts[:12]        # demo: cap call volume

    def _nearest_shelter_name(self, v: dict) -> str:
        shelters = [s for s in self.basin.shelters if s["block"] == v["block"]] or self.basin.shelters
        best = min(shelters, key=lambda s: (s["x"] - v["x"]) ** 2 + (s["y"] - v["y"]) ** 2)
        return best["name"]

    # ------------------------------------------------------------ routing

    def _plan_routing(self) -> dict:
        need = [v for v in self.exposed if v["flooded"]]
        if not need:
            return {"assignments": [], "unassigned": [], "shelter_load": [], "relief": []}
        plan = assign_shelters(self.exposed, self.basin.shelters, self.basin, self.water_mask)
        plan["relief"] = relief_runs(plan["assignments"], self.basin.shelters,
                                     self.basin, self.water_mask)
        return plan

    # ------------------------------------------------------------ reports in

    def add_damage_report(self, report: dict) -> dict:
        report["step"] = self.step
        self.reports.append(report)
        return report

    # ------------------------------------------------------------ serialization

    def state(self) -> dict:
        """Everything the dashboard needs for one frame."""
        return {
            "step": self.step,
            "t_hours": self.step * self.event.hours_total // self.event.steps,
            "level": round(self.level, 3),
            "event": self.event.name,
            "basin": {
                "w": self.basin.cfg.grid_w, "h": self.basin.cfg.grid_h,
                "blocks": self.basin.blocks,
                "villages": self.exposed,
                "shelters": self.basin.shelters,
                "roads": self.basin.roads,
            },
            "water_png": self._mask_png(),
            "totals": self.totals,
            "blocks": self.blocks[:8],
            "forecast": self.forecast[:8],
            "alerts": self.alerts[:6],
            "reports": self.reports[-6:],
            "routing": {
                "assignments": self.routing.get("assignments", [])[:10],
                "unassigned": self.routing.get("unassigned", [])[:6],
                "shelter_load": self.routing.get("shelter_load", [])[:10],
                "relief": self.routing.get("relief", [])[:6],
            },
            "metrics": self._model_metrics(),
            "run_log": self.run_log,
        }

    def _mask_png(self) -> str | None:
        if self.water_mask is None:
            return None
        from PIL import Image
        img = Image.fromarray((self.water_mask * 255).astype(np.uint8))
        buf = io.BytesIO()
        img.save(buf, format="PNG", optimize=True)
        return base64.b64encode(buf.getvalue()).decode()

    def _model_metrics(self) -> dict:
        seg_p = ML_DATA / "checkpoints" / "seg_metrics.json"
        fc_p = ML_DATA / "checkpoints" / "forecast_metrics.json"
        out = {}
        if seg_p.exists():
            m = json.loads(seg_p.read_text())
            out["seg"] = {k: m[k] for k in ("val_iou", "precision", "recall", "params_m")}
        if fc_p.exists():
            m = json.loads(fc_p.read_text())
            out["fc"] = {k: m[k] for k in ("val_csi", "val_pod", "val_far", "params_m")}
        return out


def run_full_replay(out_json: Path | None = None, log=print) -> dict:
    """Run the whole archived event; write a demo_run.json artifact."""
    eng = VaruMitraEngine()
    frames = []
    for _ in range(eng.event.steps):
        rec = eng.tick()
        frames.append(eng.state())
        log(f"[engine] step {rec['step']}: level={rec['level']} water={rec['water_frac']:.1%} "
            f"villages={rec['totals']['villages_flooded']} alerts={rec['n_alerts']} "
            f"({rec['compute_ms']}ms)")
    out = {"event": eng.event.__dict__, "frames": frames,
           "final": eng.state(), "run_log": eng.run_log}
    out_json = out_json or (ML_DATA.parent / "assets" / "demo" / "demo_run.json")
    Path(out_json).parent.mkdir(parents=True, exist_ok=True)
    Path(out_json).write_text(json.dumps(out))
    log(f"[engine] replay written to {out_json}")
    return out
