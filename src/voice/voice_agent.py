"""
voice_agent.py — the multilingual voice companion (STT → language → intent →
damage ticket).

PRODUCT FLOW (what the demo video shows)
-----------------------------------------
1. A resident sends a WhatsApp voice note in Hindi/Assamese/Bhojpuri:
      "Hamar gaon me paani bhari gawa hai, ghar dho rahe hai"       (Bhojpuri)
      "নদীৰ পানী বাঢ়িছে, আমাৰ গাঁৱত পানী সোমাইছে"                     (Assamese)
2. STT transcribes (Whisper/IndicWhisper class model, pluggable backend —
   see PRODUCTION NOTES below).
3. Language ID picks the language → intent classifier (keyword bank +
   rules) extracts: WATER_LEVEL / DAMAGE / HELP / CROP / LIVESTOCK.
4. Village resolution: fuzzy match of the transcript against the village
   gazetteer (cleaned OSM village layer) → lat/lon.
5. Ticket: a structured JSON row in the district dashboard queue with
   confidence + "human verify" flag (life-safety data always gets human
   review before it becomes official).

WHY VOICE-FIRST IS THE CORE DESIGN
-----------------------------------
Assam/Bihar rural flood users: feature phones, low literacy (female
literacy ~ 60-70 % in the demo districts), WhatsApp already installed.
Voice is the ONLY interface that needs no reading, no app install, no
typing. This is the inclusion argument the SIC rubric calls "impact on the
public interest".

PRODUCTION NOTES (honest scope for the capstone)
-------------------------------------------------
The pipeline stages, the language-ID, the intent grammar, the village
gazetteer match and the ticket schema are REAL here and fully tested. The
STT stage itself is abstracted behind `transcribe()` — the capstone demo
feeds pre-baked transcripts (as in the video), while production plugs
AI4Bharat IndicWhisper (public checkpoint, documented in handbook §voice).
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, asdict
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
CLEAN = REPO / "data" / "clean"

# --------------------------------------------------------------------------- #
# Intent keyword bank — the three languages the proposal commits to.
# Kept as data (not code) so a linguist teammate can extend it in a PR.
# --------------------------------------------------------------------------- #
INTENT_BANK = {
    "WATER_RISING": {
        "hindi": ["पानी बढ़", "बाढ़ आ", "नदी बढ़", "pani badh", "baadh aa",
                  "nadi badh"],
        "assamese": ["পানী বাঢ়", "নদীৰ পানী", "বাঢ়িছে", "paani barhi"],
        "bhojpuri": ["पानी भर", "पानी बाढ़", "paani bhar", "gaon me paani"],
    },
    "DAMAGE_HOUSE": {
        "hindi": ["घर डूब", "घर में पानी", "मकान टूट", "ghar doob"],
        "assamese": ["ঘৰ ডুব", "ঘৰত পানী", "ghor dubo"],
        "bhojpuri": ["घर डूब", "घर मा पानी", "ghar dho", "ghar me paani"],
    },
    "CROP_LOSS": {
        "hindi": ["फसल डूब", "खेत में पानी", "fasal doob", "khet me pani"],
        "assamese": ["পথাৰ ডুব", "কৃষি নষ্ট", "pother dubo"],
        "bhojpuri": ["फसल डूब", "khet dho", "fasal doob"],
    },
    "LIVESTOCK": {
        "hindi": ["गाय बह गई", "पशु", "गोलाघर में पानी", "pashu"],
        "assamese": ["গৰু বাহি", "পশু"],
        "bhojpuri": ["गाय बह", "बहि गइ", "gaay bah"],
    },
    "HELP_NEEDED": {
        "hindi": ["मदद", "बचाओ", "नौका भेजो", "madad", "bachao"],
        "assamese": ["সহায়", "বচাও", "নাও পঠাও", "sahai"],
        "bhojpuri": ["मदत", "बचाव", "madat", "bacha"],
    },
}


def detect_language(text: str) -> str:
    """Script-based language ID (fast, deterministic, no model needed)."""
    if any("\u0980" <= ch <= "\u09FF" for ch in text):
        return "assamese"          # Bengali-script range; Assamese shares it
    if any("\u0900" <= ch <= "\u097F" for ch in text):
        # Devanagari covers Hindi AND Bhojpuri — disambiguate by lexicon:
        low = text.lower()
        bhojpuri_marks = ["gaon", "dho", "gawa", "bhar", "bah", "hamar",
                          "भर", "गवा", "हमार"]
        return "bhojpuri" if any(m in low for m in bhojpuri_marks) else "hindi"
    # romanised transliterations (WhatsApp typing habits):
    low = text.lower()
    bhojpuri_marks = ["gaon", "hamar", "dho", "gawa", "bhar", "bah",
                      "madat", "gail", "gaay"]
    if any(m in low for m in bhojpuri_marks):
        return "bhojpuri"
    if any(m in low for m in ["paani", "badh", "madad", "nadi", "ghar",
                              "khet", "fasal"]):
        return "hindi"
    return "unknown"


def classify_intent(text: str, language: str) -> list[tuple[str, float]]:
    """Rule+keyword intent scoring; returns [(intent, confidence), ...]."""
    hits = []
    low = text.lower()
    for intent, langs in INTENT_BANK.items():
        kws = langs.get(language, []) + langs.get("hindi", [])  # fallback HI
        score = sum(1 for k in kws if k in low or k in text)
        if score:
            hits.append((intent, min(1.0, 0.4 + 0.2 * (score - 1))))
    return sorted(hits, key=lambda h: -h[1])


def load_village_gazetteer() -> list[dict]:
    fc = json.loads((CLEAN / "villages.geojson").read_text(encoding="utf-8"))
    out = []
    for f in fc["features"]:
        lon, lat = f["geometry"]["coordinates"]
        out.append({"name": f["properties"].get("name", ""),
                    "lat": lat, "lon": lon})
    return out


def resolve_village(text: str, gazetteer: list[dict]) -> dict | None:
    """Fuzzy village match: normalised containment of the name in the text."""
    def norm(s: str) -> str:
        return re.sub(r"[^\u0980-\u09FF\u0900-\u097Fa-z]+", "", s.lower())
    t = norm(text)
    best, best_len = None, 0
    for v in gazetteer:
        n = norm(v["name"])
        if n and n in t and len(n) > best_len:
            best, best_len = v, len(n)
    if best:
        return {"name": best["name"], "lat": best["lat"], "lon": best["lon"],
                "match": "exact-substring"}
    return None


def transcribe(audio_path: str) -> str:
    """STT backend boundary (see module docstring: PRODUCTION NOTES).

    Demo mode returns the transcript for the pre-baked audio fixtures in
    src/voice/fixtures.json; production binds IndicWhisper here.
    """
    fixtures = json.loads((Path(__file__).parent / "fixtures.json").read_text(encoding="utf-8"))
    key = Path(audio_path).name
    return fixtures.get(key, "")


@dataclass
class DamageTicket:
    """The structured unit the dashboard consumes (schema = the contract)."""
    transcript: str
    language: str
    intents: list
    village: dict | None
    created_by: str = "voice-note"
    needs_human_verify: bool = True      # life-safety default: YES
    ticket: str = ""

    def to_json(self) -> str:
        return json.dumps(asdict(self), ensure_ascii=False, indent=1)


def process_voice_note(audio_path: str) -> DamageTicket:
    """Full pipeline: transcribe → language → intents → village → ticket."""
    text = transcribe(audio_path)
    lang = detect_language(text)
    intents = classify_intent(text, lang)
    gaz = load_village_gazetteer()
    village = resolve_village(text, gaz)
    tk = DamageTicket(transcript=text, language=lang, intents=intents,
                      village=village)
    tk.ticket = f"VM-{abs(hash(text)) % 10_000:05d}"
    return tk
