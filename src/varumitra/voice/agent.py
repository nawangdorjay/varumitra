"""Alert broadcasting + ASR/TTS adapter boundary for the voice agent.

The adapter interface is deliberately narrow so the demo works
offline (stub adapter) and production plugs real services (cloud
TTS/ASR, or an IVR provider) without touching dialog logic.
"""

from __future__ import annotations

import datetime as dt
import json
import pathlib
from dataclasses import dataclass

from ..config import AppConfig
from .dialog import DamageReport, VoiceDialog
from .languages import REVIEW_STATUS, render


@dataclass
class FloodAlert:
    village: str
    hours_ahead: int
    level: str
    probability: float
    generated_at: str


def build_alerts(cfg: AppConfig, forecast_metrics: dict,
                 villages: list[str] | None = None) -> list[FloodAlert]:
    """Compose village alerts from the latest forecast evaluation."""
    villages = villages or ["Sissibargaon", "Silapathar", "Gogamukh", "Dhemaji"]
    h72 = forecast_metrics.get("horizons", {}).get("h72h", {})
    pod = float(h72.get("pod", 0.5))
    level = "rising" if pod >= 0.4 else "stable"
    stamp = dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    return [FloodAlert(village=v, hours_ahead=72, level=level,
                       probability=round(pod, 3), generated_at=stamp)
            for v in villages]


def broadcast(cfg: AppConfig, alerts: list[FloodAlert], lang: str = "hi") -> list[dict]:
    """Render the alert utterance for every village in one language."""
    out = []
    for a in alerts:
        dialog = VoiceDialog(lang=lang, village=a.village,
                             hours=a.hours_ahead, level=a.level)
        out.append({"village": a.village, "lang": lang,
                    "reviewed": REVIEW_STATUS[lang],
                    "text": dialog.open(),
                    "alert": {"probability": a.probability,
                              "generated_at": a.generated_at}})
    return out


def save_reports(cfg: AppConfig, reports: list[DamageReport]) -> pathlib.Path:
    """Persist damage reports captured through calls (append-only JSONL)."""
    dest = cfg.paths.results / "damage_reports.jsonl"
    dest.parent.mkdir(parents=True, exist_ok=True)
    with open(dest, "a", encoding="utf-8") as fh:
        for r in reports:
            fh.write(r.to_json() + "\n")
    return dest


class TTSAdapter:
    """Speech boundary. `speak()` returns an audio path or None offline."""

    def __init__(self, engine: str = "stub", out_dir: str | pathlib.Path = "audio"):
        self.engine, self.out_dir = engine, pathlib.Path(out_dir)

    def speak(self, text: str, lang: str, name: str) -> pathlib.Path | None:
        if self.engine == "stub":
            path = self.out_dir / f"{name}.txt"
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(text, encoding="utf-8")
            return path
        raise NotImplementedError(f"tts engine {self.engine} not wired in this build")


def load_forecast_metrics(cfg: AppConfig) -> dict:
    path = cfg.paths.results / "forecast_metrics.json"
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
