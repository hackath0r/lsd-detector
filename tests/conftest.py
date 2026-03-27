from __future__ import annotations

from unittest.mock import MagicMock

import numpy as np
import pytest


@pytest.fixture
def sample_chat_ctx() -> list[dict[str, str]]:
    return [
        {"role": "user", "content": "namaste, aaj ka mausam kaisa hai"},
        {"role": "assistant", "content": "namaste! aaj thoda garmi hai"},
        {"role": "user", "content": "accha, theek hai"},
    ]


@pytest.fixture
def sample_chat_ctx_english() -> list[dict[str, str]]:
    return [
        {"role": "user", "content": "Hello, how are you?"},
        {"role": "assistant", "content": "I'm doing great, thanks!"},
        {"role": "user", "content": "That's good to hear."},
    ]


@pytest.fixture
def sample_chat_ctx_tamil() -> list[dict[str, str]]:
    return [
        {"role": "user", "content": "\u0bb5\u0ba3\u0b95\u0bcd\u0b95\u0bae\u0bcd, \u0b8e\u0baa\u0bcd\u0baa\u0b9f\u0bbf \u0b87\u0bb0\u0bc1\u0b95\u0bcd\u0b95\u0bbf\u0bb1\u0bc0\u0bb0\u0bcd\u0b95\u0bb3\u0bcd"},
        {"role": "assistant", "content": "\u0ba8\u0bbe\u0ba9\u0bcd \u0ba8\u0bb2\u0bcd\u0bb2\u0bbe \u0b87\u0bb0\u0bc1\u0b95\u0bcd\u0b95\u0bbf\u0bb1\u0bc7\u0ba9\u0bcd"},
        {"role": "user", "content": "\u0b9a\u0bb0\u0bbf"},
    ]


@pytest.fixture
def sample_chat_ctx_hinglish() -> list[dict[str, str]]:
    return [
        {"role": "user", "content": "bhai mujhe ek coffee chahiye, large wala"},
        {"role": "assistant", "content": "sure, large coffee aa rahi hai"},
        {"role": "user", "content": "thanks yaar, kitna time lagega"},
    ]


@pytest.fixture
def mock_onnx_session() -> MagicMock:
    """Mock ONNX InferenceSession that returns realistic output shapes."""
    session = MagicMock()

    def mock_run(output_names, input_feed):
        batch_size = input_feed["input_ids"].shape[0]
        eou_prob = np.array([[0.85]], dtype=np.float32)
        lid_logits = np.zeros((batch_size, 25), dtype=np.float32)
        lid_logits[0, 2] = 3.5  # hi-IN has highest logit
        emotion_logits = np.zeros((batch_size, 7), dtype=np.float32)
        emotion_logits[0, 0] = 2.0  # neutral has highest logit
        return [eou_prob, lid_logits, emotion_logits]

    session.run = mock_run
    return session


@pytest.fixture
def mock_tokenizer() -> MagicMock:
    """Mock tokenizer that returns realistic token arrays."""
    tokenizer = MagicMock()

    def mock_call(text, **kwargs):
        max_length = kwargs.get("max_length", 128)
        result = MagicMock()
        result.__getitem__ = lambda self, key: {
            "input_ids": np.ones((1, max_length), dtype=np.int64),
            "attention_mask": np.ones((1, max_length), dtype=np.int64),
        }[key]
        result.keys = lambda: ["input_ids", "attention_mask"]
        return result

    tokenizer.side_effect = mock_call
    return tokenizer
