from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

EmotionTag = Literal[
    "neutral",
    "happy",
    "sad",
    "angry",
    "surprised",
    "fearful",
    "disgusted",
]

EMOTION_TAGS: list[str] = [
    "neutral",
    "happy",
    "sad",
    "angry",
    "surprised",
    "fearful",
    "disgusted",
]

LanguageTag = str  # BCP 47 format, e.g. "hi-IN", "en-US"


@dataclass(frozen=True)
class LSDPrediction:
    """Full prediction result from the LSD detector.

    Contains EOU probability, detected language with confidence,
    and detected emotion with confidence, all from a single forward pass.
    """

    eou_probability: float
    language: LanguageTag
    language_confidence: float
    emotion: EmotionTag
    emotion_confidence: float
    duration_ms: float
