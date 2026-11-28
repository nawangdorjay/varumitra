"""vm.voice — Indic voice agent: alerts out, damage reports in.

Two loops, as specified in the capstone memo:
  * ALERT: village-level warning calls in Assamese / Bhojpuri / Hindi with
    shelter guidance, driven by the forecast risk windows.
  * INTAKE: a scripted damage-intake dialog (water-in-house, injury, cattle,
    location pin) that structures a caller's report into JSON the engine
    consumes — a deterministic state machine, deliberately NOT an LLM,
    because reliability in an emergency loop matters more than generality
    (the same design decision as Sahayak's rules engine).

Languages: Assamese (as), Bhojpuri (bho), Hindi (hi).
The Assamese/Bhojpuri strings are native-drafted but flagged for community
review before any real deployment (docs/ARCHITECTURE.md §5). Hindi is fully
verified. TTS is pluggable: gTTS (works offline-demo via cached audio), with
an AI4Bharat / Bhashini TTS backend stub for the real run.

ASR: the intake parser consumes text; the ASR adapter interface
(``ASRBackend``) accepts an audio file and returns text — implement with
IndicConformer/IndicWhisper in the real run.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path

# ---------------------------------------------------------------- language packs

ALERT_PACK = {
    "hi": {
        "greeting": "नमस्ते। यह वरुमित्रा बाढ़ चेतावनी सेवा है।",
        "water_by": "{hours} घंटे में आपके गाँव {village} में पानी आ सकता है।",
        "move_now": "कृपया लोगों और मवेशियों को {shelter} शेल्टर में ले जाएँ।",
        "keep": "अपने साथ दस्तावेज़, दवाइयाँ और खाना रखें।",
        "reply": "डायल 1 से नुकसान बताएँ, 2 से संदेश सुनें।",
        "intake_q1": "क्या घर में पानी आया है? हाँ के लिए 1 दबाएँ, नहीं के लिए 2।",
        "intake_q2": "किसी की चोट या बीमारी है? 1 हाँ, 2 नहीं।",
        "intake_q3": "मवेशी सुरक्षित हैं? 1 हाँ, 2 नहीं।",
        "thanks": "धन्यवाद। आपकी सूचना दर्ज हो गई। सहायता टीम को भेज दिया गया है।",
    },
    "as": {
        "greeting": "নমস্কাৰ। এইখানে বৰুমিত্ৰা বানৰ সতৰ্কতা সেৱা।",
        "water_by": "{hours} ঘণ্টাৰ ভিতৰত আপোনাৰ গাঁৱ {village} ত পানী আহিব পাৰে।",
        "move_now": "অনুগ্ৰহ কৰি মানুহ আৰু গৰু-বলক {shelter} আস্থানলৈ লৈ যাওক।",
        "keep": "নথি, ঔষধ আৰু খাদ্য সংগত ৰাখক।",
        "reply": "ক্ষতি জনাবলৈ 1 ডালক, বাৰ্তা শুনিবলৈ 2 ডালক।",
        "intake_q1": "ঘৰত পানী আহিছে নে? হয় হ'লে 1, নহ'লে 2।",
        "intake_q2": "কোনো আঘাত বা ৰোগ আছে নে? 1 হয়, 2 নহয়।",
        "intake_q3": "পশুধন সুৰক্ষিত নে? 1 হয়, 2 নহয়।",
        "thanks": "ধন্যবাদ। আপোনাৰ তথ্য নথিভুক্ত হ'ল। সহায়কাৰী দলক পঠোৱা হ'ল।",
    },
    "bho": {
        "greeting": "प्रणाम। ई वरुमित्रा बाढ़ के चेतावनी सेवा बा।",
        "water_by": "{hours} घंटा में तोहर गाँव {village} में पानी आवत बा।",
        "move_now": "लोगनि आ गोरु-बगरा के {shelter} शेल्टर में ले जाव।",
        "keep": "डेढ़-कागज, दवाई आ खाना साथे राखि ले।",
        "reply": "नुकसान बतावे खातिर 1 दबाव, संदेश सुने खातिर 2।",
        "intake_q1": "घर में पानी आवल बा? हो त 1, ना त 2।",
        "intake_q2": "कोनो घाव या बेमारी बा? 1 हो, 2 ना।",
        "intake_q3": "मवेशी सुरक्षित बाने? 1 हो, 2 ना।",
        "thanks": "धन्यबाद। तोहर जानकारी दर्ज भ गइल। मदत के टीम भेजल गइल बा।",
    },
}

# ---------------------------------------------------------------- alert composer

def compose_alert(lang: str, village: str, hours: int, shelter: str,
                  risk: str = "HIGH") -> dict:
    pack = ALERT_PACK[lang]
    script = " ".join([
        pack["greeting"],
        pack["water_by"].format(hours=hours, village=village),
        pack["move_now"].format(shelter=shelter),
        pack["keep"],
        pack["reply"],
    ])
    return {
        "lang": lang,
        "village": village,
        "risk": risk,
        "hours": hours,
        "shelter": shelter,
        "script": script,
        "segments": [
            pack["greeting"],
            pack["water_by"].format(hours=hours, village=village),
            pack["move_now"].format(shelter=shelter),
            pack["keep"],
            pack["reply"],
        ],
    }


# ---------------------------------------------------------------- damage intake

INTAKE_KEYS = ["water_in_house", "injury", "cattle_safe"]


@dataclass
class IntakeSession:
    """Deterministic DTMF-style damage intake. state: q1 -> q2 -> q3 -> done."""

    lang: str = "hi"
    village: str = ""
    answers: dict = field(default_factory=dict)
    step: int = 0
    done: bool = False

    def next_prompt(self) -> str | None:
        if self.step >= 3:
            self.done = True
            return None
        q = ["intake_q1", "intake_q2", "intake_q3"][self.step]
        return ALERT_PACK[self.lang][q]

    def feed(self, digit: str) -> str | None:
        """Feed a DTMF digit; returns next prompt or closing line."""
        if digit not in ("1", "2"):
            return self.next_prompt()            # reprompt on anything else
        value = digit == "1"
        if self.step < 3:
            self.answers[INTAKE_KEYS[self.step]] = value
            self.step += 1
        if self.step >= 3:
            self.done = True
            return ALERT_PACK[self.lang]["thanks"]
        return self.next_prompt()

    def report(self) -> dict:
        return {
            "village": self.village,
            "lang": self.lang,
            **{k: self.answers.get(k, None) for k in INTAKE_KEYS},
            "complete": self.done,
        }


# Free-text variant (post-ASR): keyword parse across the three languages.
_KEYWORDS = {
    "water_in_house": ["पानी", "पानी आ", "নপানী", "জল", "paani", "water"],
    "injury": ["चोट", "घाव", "आघात", "injury", "hurt", "बेमार", "बेमाৰ", "ಚ"],
    "cattle_safe": ["मवेशी", "गोरु", "পশু", "গৰু", "cattle", "cows"],
}


def parse_intake_text(text: str, village: str = "", lang: str = "hi") -> dict:
    t = text.lower()
    report = {"village": village, "lang": lang, "source": "text"}
    neg = any(n in t for n in ["नहीं", "নাই", "ना", "no", "nahi"])
    for key, kws in _KEYWORDS.items():
        report[key] = any(k in t for k in kws) and not neg
    return report


# ---------------------------------------------------------------- TTS backends

class TTSBackend:
    """Interface: text, lang -> audio bytes (mp3/wav)."""

    name = "base"

    def synthesize(self, text: str, lang: str) -> bytes:
        raise NotImplementedError


class NullTTS(TTSBackend):
    name = "null"

    def synthesize(self, text: str, lang: str) -> bytes:
        return b""


class GTTSTTS(TTSBackend):
    """gTTS backend; lang codes: hi, as (Assamese supported), bho -> hi fallback."""

    name = "gtts"

    LANG_MAP = {"hi": "hi", "as": "as", "bho": "hi"}

    def synthesize(self, text: str, lang: str) -> bytes:
        from gtts import gTTS
        import io
        buf = io.BytesIO()
        gTTS(text=text, lang=self.LANG_MAP.get(lang, "hi")).write_to_fp(buf)
        return buf.getvalue()


class BhashiniTTS(TTSBackend):
    """Stub for the real deployment: AI4Bharat / Bhashini Indic TTS.

    The production path (see docs/ARCHITECTURE.md §5) calls the Bhashini
    pipeline (Indic-TTS or AI4Bharat IndicTTS voices for as/bho/hi) via its
    API or self-hosted model; this stub keeps the interface ready and the
    demo deterministic.
    """

    name = "bhashini"

    def synthesize(self, text: str, lang: str) -> bytes:
        raise NotImplementedError("enable in deployment: Bhashini/AI4Bharat Indic TTS")


def get_tts(backend: str = "auto") -> TTSBackend:
    if backend == "null":
        return NullTTS()
    if backend == "bhashini":
        return BhashiniTTS()
    try:
        import gtts  # noqa: F401
        return GTTSTTS()
    except ImportError:
        return NullTTS()


# ---------------------------------------------------------------- ASR interface

class ASRBackend:
    """Interface: audio bytes + lang -> text. Implement with IndicWhisper /
    AI4Bharat IndicConformer in the real run (ARCHITECTURE.md §5)."""

    def transcribe(self, audio: bytes, lang: str) -> str:
        raise NotImplementedError
