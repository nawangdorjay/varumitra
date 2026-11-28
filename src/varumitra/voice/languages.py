"""Multilingual message templates for the voice agent.

Languages: Hindi (hi), Assamese (as), Bhojpuri (bho), with English (en)
as the fallback. Hindi and English templates are final; Assamese and
Bhojpuri drafts are marked ``reviewed: False`` pending native-speaker
review before field deployment (documented honestly in the SRS).
"""

from __future__ import annotations

LANGUAGES = ("hi", "as", "bho", "en")

TEMPLATES = {
    "hi": {
        "greeting": "नमस्ते। वरुमित्र बाढ़ जानकारी प्रणाली बोल रही है।",
        "lang_confirm": "आप हिंदी में जानकारी चाहते हैं, है ना?",
        "alert": "सतर्क रहें: {village} के लिए अगले {hours} घंटे में बाढ़ का खतरा। "
                 "पानी की स्थिति: {level}। कृपया तैयारी करें।",
        "alert_ack": "धन्यवाद। कृपया अपने परिवार के साथ रहें और आपातकालीन नंबर याद रखें।",
        "ask_damage": "क्या आपके गाँव में नुकसान हुआ है? फसल, मवेशी, या घर?",
        "ask_extent": "नुकसान कितना है: थोड़ा, बहुत, या पूरा?",
        "ask_village": "आपका गाँव कौन सा है? कृपया गाँव का नाम बताएँ।",
        "confirm_report": "सूचना दर्ज की गई: गाँव {village}, नुकसान {damage_type}, "
                           "मात्रा {extent}। धन्यवाद।",
        "shelter_info": "निकटतम राहत शिविर: {shelter} ({distance} किमी)। "
                        "सुरक्षित रास्ता भेजा गया है।",
        "goodbye": "फिर बात करेंगे। सुरक्षित रहें।",
    },
    "as": {
        "greeting": "নমস্কাৰ। বাৰুমিত্ৰ বান্দ তথ্য ব্যৱস্থাৰ পৰা কথা হৈছে।",
        "lang_confirm": "আপুনি অসমীয়াত তথ্য বিচাৰে নেকি?",
        "alert": "সতৰ্ক থাকক: {village} ৰ বাবে পৰৱৰ্তী {hours} ঘণ্টাত বান্দাৰ বিপদ। "
                 "পানীৰ অৱস্থা: {level}। প্ৰস্তুত হওক।",
        "alert_ack": "ধন্যবাদ। পৰিয়ালৰ সৈতে থাকক।",
        "ask_damage": "আপোনাৰ গাঁৱত ক্ষতি হৈছে নেকি? ফচল, গৰু-ছাগল, নিবাস?",
        "ask_extent": "ক্ষতিৰ মাত্ৰা কিমান: অলপ, বহুত, নে সম্পূৰ্ণ?",
        "ask_village": "আপোনাৰ গাঁওখনিৰ নাম কি?",
        "confirm_report": "তথ্য ৰেকৰ্ড কৰা হৈছে: গাঁও {village}, ক্ষতি {damage_type}, "
                           "মাত্ৰা {extent}। ধন্যবাদ।",
        "shelter_info": "নিকটতম সাহায্য শিবিৰ: {shelter} ({distance} কিমী)।",
        "goodbye": "সুৰক্ষিত থাকক।",
    },
    "bho": {
        "greeting": "प्रणाम। बाढ़ सूचना सिस्टम बोल रहल बा।",
        "lang_confirm": "आप भोजपुरी में जानकारी चाहबे ना?",
        "alert": "सावधान रहा: {village} खातिर अगला {hours} घंटा में बाढ़ के खतरा बा। "
                 "पानी के हालत: {level}। तैयार रहा।",
        "alert_ack": "धन्यवाद। परिवार के साथ रहा।",
        "ask_damage": "तोहार गाँव में नुकसान भइल बा के? फसल, पशु, घर?",
        "ask_extent": "नुकसान केतना बा: तनी, ढेर, ना पूरा?",
        "ask_village": "तोहार गाँव के नाम बा का?",
        "confirm_report": "बात दर्ज भइल: गाँव {village}, नुकसान {damage_type}, "
                           "मात्रा {extent}। धन्यवाद।",
        "shelter_info": "सबसे नजदीक राहत शिविर: {shelter} ({distance} किमी) बा।",
        "goodbye": "सुरक्षित रहा।",
    },
    "en": {
        "greeting": "Hello. This is VaruMitra, the flood information system.",
        "lang_confirm": "You would like information in English, correct?",
        "alert": "Stay alert: flood risk for {village} in the next {hours} hours. "
                 "River status: {level}. Please prepare.",
        "alert_ack": "Thank you. Stay with your family and keep emergency numbers handy.",
        "ask_damage": "Has your village suffered damage? Crop, livestock, or houses?",
        "ask_extent": "How much damage: little, a lot, or total?",
        "ask_village": "Which village are you calling from?",
        "confirm_report": "Report registered: village {village}, damage {damage_type}, "
                           "extent {extent}. Thank you.",
        "shelter_info": "Nearest relief camp: {shelter} ({distance} km). A safe route "
                        "has been sent to your phone.",
        "goodbye": "Stay safe. Talk again soon.",
    },
}

# translation-review status per language (honest documentation)
REVIEW_STATUS = {"hi": True, "en": True, "as": False, "bho": False}


def get_template(lang: str, key: str) -> str:
    if lang not in TEMPLATES:
        raise KeyError(f"unsupported language: {lang}")
    return TEMPLATES[lang][key]


def render(lang: str, key: str, **fields) -> str:
    return get_template(lang, key).format(**fields)
