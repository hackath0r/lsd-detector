from __future__ import annotations

from .base import LSDModelBase


class IndicModel(LSDModelBase):
    """Indic-focused turn detector with language identification and emotion tagging.

    Drop-in replacement for LiveKit's turn detector, with additional support for
    12+ major Indic languages, code-mixed variants (Hinglish, Banglish, etc.),
    and emotion detection.

    Usage as turn detector (drop-in compatible):
        from livekit.plugins.lsd_detector.indic import IndicModel

        agent = VoiceAgent(
            turn_detection=IndicModel(),
            ...
        )

    Usage for full predictions:
        lsd = IndicModel()
        prediction = await lsd.predict_full(chat_ctx)
        print(prediction.language, prediction.emotion, prediction.eou_probability)
    """

    def __init__(
        self,
        *,
        unlikely_threshold: float | None = None,
        model_dir: str | None = None,
    ) -> None:
        super().__init__(
            model_type="indic",
            unlikely_threshold_override=unlikely_threshold,
            model_dir=model_dir,
        )
