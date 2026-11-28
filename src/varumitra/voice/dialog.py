"""Deterministic finite-state dialog engine for the voice agent.

The dialog is a small, testable state machine rather than an LLM loop:
in a disaster pipeline, every call must terminate and every branch must
be reproducible (SRS FR-23). ASR intent slots arrive from the speech
layer; the engine emits the next system utterance and any completed
structured record (damage report / shelter request).
"""

from __future__ import annotations

import enum
import json
from dataclasses import dataclass, field, asdict

from .languages import LANGUAGES, render

DAMAGE_TYPES = ("crop", "livestock", "house", "other")
EXTENTS = ("little", "lot", "total")


class DialogState(str, enum.Enum):
    LANG_CONFIRM = "lang_confirm"
    ALERT_ACK = "alert_ack"
    ASK_DAMAGE = "ask_damage"
    ASK_DAMAGE_TYPE = "ask_damage_type"
    ASK_EXTENT = "ask_extent"
    ASK_VILLAGE = "ask_village"
    CONFIRM = "confirm"
    DONE = "done"


@dataclass
class DamageReport:
    village: str | None = None
    damage_type: str | None = None
    extent: str | None = None
    lang: str = "hi"
    complete: bool = False

    def to_json(self) -> str:
        return json.dumps(asdict(self), ensure_ascii=False)


class VoiceDialog:
    """One phone-call dialog: alert broadcast -> optional damage intake."""

    def __init__(self, lang: str = "hi", village: str = "Dhemaji",
                 hours: int = 72, level: str = "rising"):
        if lang not in LANGUAGES:
            raise ValueError(f"lang must be one of {LANGUAGES}")
        self.lang, self.village = lang, village
        self.hours, self.level = hours, level
        self.state = DialogState.LANG_CONFIRM
        self.report = DamageReport(lang=lang)
        self.log: list[dict] = []

    def open(self) -> str:
        text = (render(self.lang, "greeting") + " "
                + render(self.lang, "alert", village=self.village,
                         hours=self.hours, level=self.level))
        self._log(system=text)
        return text

    def _log(self, system: str, user: str = "") -> None:
        self.log.append({"state": self.state.value, "system": system, "user": user})

    def handle(self, intent: str, value: str = "") -> str:
        """intent: yes/no/report/damage_type/extent/village/bye"""
        if self.state == DialogState.LANG_CONFIRM:
            if intent == "no":                       # caller wants another language
                self._log(system="language_switch")
                return "language_switch"
            self.state = DialogState.ALERT_ACK
            reply = render(self.lang, "alert_ack") + " " + render(self.lang, "ask_damage")
            self._log(system=reply, user=f"{intent}:{value}")
            return reply

        if self.state == DialogState.ALERT_ACK:
            if intent == "report":
                self.state = DialogState.ASK_DAMAGE_TYPE
                reply = render(self.lang, "ask_damage")
            else:
                self.state = DialogState.DONE
                reply = render(self.lang, "goodbye")
            self._log(system=reply, user=f"{intent}:{value}")
            return reply

        if self.state == DialogState.ASK_DAMAGE_TYPE:
            if intent == "damage_type" and value in DAMAGE_TYPES:
                self.report.damage_type = value
                self.state = DialogState.ASK_EXTENT
                reply = render(self.lang, "ask_extent")
            else:
                reply = render(self.lang, "ask_damage")
            self._log(system=reply, user=f"{intent}:{value}")
            return reply

        if self.state == DialogState.ASK_EXTENT:
            if intent == "extent" and value in EXTENTS:
                self.report.extent = value
                self.state = DialogState.ASK_VILLAGE
                reply = render(self.lang, "ask_village")
            else:
                reply = render(self.lang, "ask_extent")
            self._log(system=reply, user=f"{intent}:{value}")
            return reply

        if self.state == DialogState.ASK_VILLAGE:
            if intent == "village" and value.strip():
                self.report.village = value.strip()
                self.report.complete = True
                self.state = DialogState.DONE
                reply = render(self.lang, "confirm_report",
                               village=self.report.village,
                               damage_type=self.report.damage_type,
                               extent=self.report.extent)
            else:
                reply = render(self.lang, "ask_village")
            self._log(system=reply, user=f"{intent}:{value}")
            return reply

        self._log(system=render(self.lang, "goodbye"), user=f"{intent}:{value}")
        return render(self.lang, "goodbye")


def run_damage_call(lang: str = "hi", village: str = "Sissibargaon") -> tuple:
    """Convenience: drive one full damage-report call end-to-end."""
    dialog = VoiceDialog(lang=lang, village=village)
    utterances = [dialog.open()]
    utterances.append(dialog.handle("yes"))
    utterances.append(dialog.handle("report"))
    utterances.append(dialog.handle("damage_type", "crop"))
    utterances.append(dialog.handle("extent", "lot"))
    utterances.append(dialog.handle("village", village))
    return dialog, utterances
