from __future__ import annotations

from typing import Literal

LSDModelType = Literal["indic"]

MODEL_REVISIONS: dict[str, str] = {
    "indic": "v0.1.0-indic",
}

HG_MODEL = "blue-machines/lsd-detector"
ONNX_FILENAME = "model_q8.onnx"

# 25 language classes: Indic native scripts, English variants, code-mixed, other
LANGUAGE_TAGS: list[str] = [
    "en-US",  # American English
    "en-IN",  # Indian English
    "hi-IN",  # Hindi
    "bn-IN",  # Bengali
    "ta-IN",  # Tamil
    "te-IN",  # Telugu
    "kn-IN",  # Kannada
    "ml-IN",  # Malayalam
    "mr-IN",  # Marathi
    "gu-IN",  # Gujarati
    "pa-IN",  # Punjabi
    "or-IN",  # Odia
    "as-IN",  # Assamese
    "ur-IN",  # Urdu
    "sd-IN",  # Sindhi
    "ne-NP",  # Nepali
    "si-LK",  # Sinhala
    "hi-EN",  # Hinglish (Hindi-English code-mixed)
    "bn-EN",  # Banglish (Bengali-English code-mixed)
    "ta-EN",  # Tanglish (Tamil-English code-mixed)
    "te-EN",  # Tenglish (Telugu-English code-mixed)
    "kn-EN",  # Kanglish (Kannada-English code-mixed)
    "ml-EN",  # Manglish (Malayalam-English code-mixed)
    "mr-EN",  # Marathlish (Marathi-English code-mixed)
    "other",  # Catch-all
]

LANGUAGE_TAG_TO_IDX: dict[str, int] = {tag: i for i, tag in enumerate(LANGUAGE_TAGS)}

# 7 emotion classes
EMOTION_TAGS: list[str] = [
    "neutral",
    "happy",
    "sad",
    "angry",
    "surprised",
    "fearful",
    "disgusted",
]

EMOTION_TAG_TO_IDX: dict[str, int] = {tag: i for i, tag in enumerate(EMOTION_TAGS)}

NUM_LANGUAGES = len(LANGUAGE_TAGS)
NUM_EMOTIONS = len(EMOTION_TAGS)

MAX_HISTORY_TOKENS = 128
MAX_HISTORY_TURNS = 6
