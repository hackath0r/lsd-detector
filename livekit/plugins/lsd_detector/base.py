from __future__ import annotations

import asyncio
import json
import os
import re
import time
import unicodedata
from typing import Any

import numpy as np

from .datatypes import LSDPrediction
from .log import logger
from .models import (
    EMOTION_TAGS,
    HG_MODEL,
    LANGUAGE_TAGS,
    MAX_HISTORY_TOKENS,
    MAX_HISTORY_TURNS,
    MODEL_REVISIONS,
    ONNX_FILENAME,
    LSDModelType,
)

# Jinja2 chat template matching Qwen2.5's format
_CHAT_TEMPLATE = (
    "{% for message in messages %}"
    "{{'<|im_start|>' + '<|' + message['role'] + '|>' + message['content'] + '<|im_end|>'}}"
    "{% endfor %}"
)


def _softmax(x: np.ndarray) -> np.ndarray:
    e = np.exp(x - np.max(x))
    return e / e.sum()


def _normalize_text(text: str) -> str:
    """NFKC normalize, lowercase, strip punctuation (preserve apostrophes/hyphens)."""
    if not text:
        return ""
    text = unicodedata.normalize("NFKC", text.lower())
    text = "".join(
        ch
        for ch in text
        if not (unicodedata.category(ch).startswith("P") and ch not in ("'", "-"))
    )
    text = re.sub(r"\s+", " ", text).strip()
    return text


def _combine_adjacent_messages(messages: list[dict[str, str]]) -> list[dict[str, str]]:
    """Merge consecutive messages from the same role."""
    if not messages:
        return []
    combined: list[dict[str, str]] = [messages[0].copy()]
    for msg in messages[1:]:
        if msg["role"] == combined[-1]["role"]:
            combined[-1]["content"] += " " + msg["content"]
        else:
            combined.append(msg.copy())
    return combined


def format_chat_ctx(
    chat_ctx: list[dict[str, str]],
    normalize: bool = True,
) -> str:
    """Format conversation history using Qwen chat template.

    Args:
        chat_ctx: List of {"role": "user"|"assistant", "content": "..."} dicts.
        normalize: Whether to apply text normalization.

    Returns:
        Formatted string ready for tokenization.
    """
    # Filter to user/assistant messages only
    filtered = [m for m in chat_ctx if m.get("role") in ("user", "assistant")]
    # Keep only last N turns
    if len(filtered) > MAX_HISTORY_TURNS:
        filtered = filtered[-MAX_HISTORY_TURNS:]
    # Combine adjacent same-role messages
    combined = _combine_adjacent_messages(filtered)
    # Normalize text if enabled
    if normalize:
        for msg in combined:
            msg["content"] = _normalize_text(msg["content"])
    # Apply Jinja2 chat template
    from jinja2 import BaseLoader, Environment

    env = Environment(loader=BaseLoader())
    template = env.from_string(_CHAT_TEMPLATE)
    return template.render(messages=combined)


class _LSDRunnerBase:
    """Loads ONNX model and runs multi-task inference.

    This class handles the actual model loading, tokenization, and inference.
    It can be used standalone for testing or wrapped in LiveKit's InferenceRunner
    for production use within an agent subprocess.
    """

    def __init__(self, model_type: LSDModelType = "indic") -> None:
        self._model_type = model_type
        self._model_revision = MODEL_REVISIONS[model_type]
        self._session = None
        self._tokenizer = None

    def initialize(self, model_dir: str | None = None) -> None:
        """Load ONNX session and tokenizer.

        Args:
            model_dir: Directory containing model files. If None, downloads from HuggingFace.
        """
        import onnxruntime as ort

        if model_dir:
            onnx_path = os.path.join(model_dir, ONNX_FILENAME)
            tokenizer_dir = model_dir
        else:
            from huggingface_hub import hf_hub_download

            onnx_path = hf_hub_download(
                repo_id=HG_MODEL,
                filename=f"onnx/{ONNX_FILENAME}",
                revision=self._model_revision,
            )
            tokenizer_dir = None  # will use repo_id directly

        sess_options = ort.SessionOptions()
        num_cores = os.cpu_count() or 1
        sess_options.intra_op_num_threads = max(1, min(4, num_cores))
        sess_options.inter_op_num_threads = 1
        sess_options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL

        self._session = ort.InferenceSession(
            onnx_path,
            providers=["CPUExecutionProvider"],
            sess_options=sess_options,
        )

        from transformers import AutoTokenizer

        if tokenizer_dir and os.path.exists(os.path.join(tokenizer_dir, "tokenizer.json")):
            self._tokenizer = AutoTokenizer.from_pretrained(
                tokenizer_dir,
                truncation_side="left",
            )
        else:
            self._tokenizer = AutoTokenizer.from_pretrained(
                HG_MODEL,
                revision=self._model_revision,
                truncation_side="left",
            )

        logger.info(
            "LSD detector initialized (type=%s, revision=%s)",
            self._model_type,
            self._model_revision,
        )

    def predict(self, chat_ctx: list[dict[str, str]]) -> dict[str, Any]:
        """Run multi-task inference on conversation context.

        Args:
            chat_ctx: Conversation history as list of role/content dicts.

        Returns:
            Dict with eou_probability, language, language_confidence,
            emotion, emotion_confidence, duration_ms.
        """
        if self._session is None or self._tokenizer is None:
            raise RuntimeError("Runner not initialized. Call initialize() first.")

        start_time = time.perf_counter()

        text = format_chat_ctx(chat_ctx, normalize=True)

        inputs = self._tokenizer(
            text,
            add_special_tokens=False,
            return_tensors="np",
            max_length=MAX_HISTORY_TOKENS,
            truncation=True,
            padding="max_length",
        )

        input_ids = inputs["input_ids"].astype(np.int64)

        # ONNX model has 3 outputs: eou_probability, lid_logits, emotion_logits
        outputs = self._session.run(None, {"input_ids": input_ids})

        eou_prob = float(outputs[0].flatten()[0])

        lid_logits = outputs[1].flatten()
        lid_probs = _softmax(lid_logits)
        lid_idx = int(np.argmax(lid_probs))
        language = LANGUAGE_TAGS[lid_idx]
        language_confidence = float(lid_probs[lid_idx])

        emotion_logits = outputs[2].flatten()
        emotion_probs = _softmax(emotion_logits)
        emotion_idx = int(np.argmax(emotion_probs))
        emotion = EMOTION_TAGS[emotion_idx]
        emotion_confidence = float(emotion_probs[emotion_idx])

        duration_ms = round((time.perf_counter() - start_time) * 1000, 2)

        return {
            "eou_probability": eou_prob,
            "language": language,
            "language_confidence": language_confidence,
            "emotion": emotion,
            "emotion_confidence": emotion_confidence,
            "duration_ms": duration_ms,
        }

    def run(self, data: bytes) -> bytes:
        """Serialize/deserialize wrapper for IPC use.

        Input: JSON bytes with {"chat_ctx": [...]}
        Output: JSON bytes with prediction results.
        """
        payload = json.loads(data)
        result = self.predict(payload["chat_ctx"])
        return json.dumps(result).encode()


class LSDModelBase:
    """Public API for the LSD turn detector.

    Satisfies LiveKit's _TurnDetector Protocol (predict_end_of_turn,
    unlikely_threshold, supports_language) for drop-in use as a turn detector.

    Also exposes predict_full() for consumers who want language ID and emotion.
    """

    def __init__(
        self,
        model_type: LSDModelType = "indic",
        unlikely_threshold_override: float | None = None,
        model_dir: str | None = None,
    ) -> None:
        self._model_type = model_type
        self._unlikely_threshold_override = unlikely_threshold_override
        self._model_dir = model_dir
        self._runner: _LSDRunnerBase | None = None
        self._lock = asyncio.Lock()
        self._language_thresholds: dict[str, float] = {}
        self._default_threshold = 0.5

    def _ensure_runner(self) -> _LSDRunnerBase:
        if self._runner is None:
            self._runner = _LSDRunnerBase(self._model_type)
            self._runner.initialize(self._model_dir)
            self._load_thresholds()
        return self._runner

    def _load_thresholds(self) -> None:
        """Load per-language EOU thresholds from languages.json."""
        try:
            if self._model_dir:
                path = os.path.join(self._model_dir, "languages.json")
                if os.path.exists(path):
                    with open(path) as f:
                        self._language_thresholds = json.load(f)
                    return

            from huggingface_hub import hf_hub_download

            path = hf_hub_download(
                repo_id=HG_MODEL,
                filename="languages.json",
                revision=MODEL_REVISIONS[self._model_type],
            )
            with open(path) as f:
                self._language_thresholds = json.load(f)
        except Exception:
            logger.warning("Failed to load language thresholds, using default")

    async def unlikely_threshold(self, language: str | None) -> float | None:
        """Return the EOU probability threshold below which a turn end is unlikely."""
        if self._unlikely_threshold_override is not None:
            return self._unlikely_threshold_override

        if language and language in self._language_thresholds:
            return self._language_thresholds[language]

        # Fallback: try base language code (e.g., "hi" from "hi-IN")
        if language and "-" in language:
            base = language.split("-")[0]
            for tag, threshold in self._language_thresholds.items():
                if tag.startswith(base):
                    return threshold

        return self._default_threshold

    async def supports_language(self, language: str | None) -> bool:
        """Check if this model supports the given language."""
        if language is None:
            return True
        # Support exact match or base language match
        if language in LANGUAGE_TAGS:
            return True
        base = language.split("-")[0] if "-" in language else language
        return any(tag.startswith(base) for tag in LANGUAGE_TAGS)

    async def predict_end_of_turn(
        self,
        chat_ctx: Any,
        *,
        timeout: float | None = 3.0,
    ) -> float:
        """Predict end-of-turn probability (LiveKit _TurnDetector Protocol).

        Args:
            chat_ctx: LiveKit ChatContext or list of message dicts.
            timeout: Maximum inference time in seconds.

        Returns:
            Float between 0.0 and 1.0 representing EOU probability.
        """
        prediction = await self.predict_full(chat_ctx, timeout=timeout)
        return prediction.eou_probability

    async def predict_full(
        self,
        chat_ctx: Any,
        *,
        timeout: float | None = 3.0,
    ) -> LSDPrediction:
        """Run full multi-task prediction.

        Returns EOU probability, detected language, and detected emotion
        all from a single forward pass.

        Args:
            chat_ctx: LiveKit ChatContext or list of message dicts.
            timeout: Maximum inference time in seconds.

        Returns:
            LSDPrediction with all three predictions and confidences.
        """
        messages = self._extract_messages(chat_ctx)

        loop = asyncio.get_event_loop()
        runner = self._ensure_runner()

        if timeout:
            result = await asyncio.wait_for(
                loop.run_in_executor(None, runner.predict, messages),
                timeout=timeout,
            )
        else:
            result = await loop.run_in_executor(None, runner.predict, messages)

        return LSDPrediction(
            eou_probability=result["eou_probability"],
            language=result["language"],
            language_confidence=result["language_confidence"],
            emotion=result["emotion"],
            emotion_confidence=result["emotion_confidence"],
            duration_ms=result["duration_ms"],
        )

    @staticmethod
    def _extract_messages(chat_ctx: Any) -> list[dict[str, str]]:
        """Extract message list from ChatContext or raw list."""
        # If it's already a list of dicts, use directly
        if isinstance(chat_ctx, list):
            return chat_ctx

        # If it's a LiveKit ChatContext, extract messages
        if hasattr(chat_ctx, "messages"):
            messages = []
            for msg in chat_ctx.messages:
                role = getattr(msg, "role", None)
                content = getattr(msg, "content", None)
                if role and content:
                    role_str = role.value if hasattr(role, "value") else str(role)
                    messages.append({"role": role_str, "content": content})
            return messages

        raise TypeError(f"Unsupported chat_ctx type: {type(chat_ctx)}")
