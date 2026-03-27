from __future__ import annotations

import json
from unittest.mock import patch

import numpy as np
import pytest

from livekit.plugins.lsd_detector.base import _LSDRunnerBase


class TestLSDRunner:
    def _make_runner_with_mocks(self, mock_onnx_session, mock_tokenizer):
        runner = _LSDRunnerBase("indic")
        runner._session = mock_onnx_session
        runner._tokenizer = mock_tokenizer
        return runner

    def test_predict_returns_all_fields(self, mock_onnx_session, mock_tokenizer, sample_chat_ctx):
        runner = self._make_runner_with_mocks(mock_onnx_session, mock_tokenizer)
        result = runner.predict(sample_chat_ctx)

        assert "eou_probability" in result
        assert "language" in result
        assert "language_confidence" in result
        assert "emotion" in result
        assert "emotion_confidence" in result
        assert "duration_ms" in result

    def test_predict_eou_probability_range(
        self, mock_onnx_session, mock_tokenizer, sample_chat_ctx
    ):
        runner = self._make_runner_with_mocks(mock_onnx_session, mock_tokenizer)
        result = runner.predict(sample_chat_ctx)

        assert 0.0 <= result["eou_probability"] <= 1.0

    def test_predict_language_valid(self, mock_onnx_session, mock_tokenizer, sample_chat_ctx):
        runner = self._make_runner_with_mocks(mock_onnx_session, mock_tokenizer)
        result = runner.predict(sample_chat_ctx)

        from livekit.plugins.lsd_detector.models import LANGUAGE_TAGS

        assert result["language"] in LANGUAGE_TAGS
        assert 0.0 <= result["language_confidence"] <= 1.0

    def test_predict_emotion_valid(self, mock_onnx_session, mock_tokenizer, sample_chat_ctx):
        runner = self._make_runner_with_mocks(mock_onnx_session, mock_tokenizer)
        result = runner.predict(sample_chat_ctx)

        from livekit.plugins.lsd_detector.models import EMOTION_TAGS

        assert result["emotion"] in EMOTION_TAGS
        assert 0.0 <= result["emotion_confidence"] <= 1.0

    def test_predict_hindi_detected(self, mock_onnx_session, mock_tokenizer, sample_chat_ctx):
        # Mock gives hi-IN highest logit (index 2)
        runner = self._make_runner_with_mocks(mock_onnx_session, mock_tokenizer)
        result = runner.predict(sample_chat_ctx)

        assert result["language"] == "hi-IN"

    def test_predict_neutral_emotion(self, mock_onnx_session, mock_tokenizer, sample_chat_ctx):
        # Mock gives neutral highest logit (index 0)
        runner = self._make_runner_with_mocks(mock_onnx_session, mock_tokenizer)
        result = runner.predict(sample_chat_ctx)

        assert result["emotion"] == "neutral"

    def test_predict_duration_positive(self, mock_onnx_session, mock_tokenizer, sample_chat_ctx):
        runner = self._make_runner_with_mocks(mock_onnx_session, mock_tokenizer)
        result = runner.predict(sample_chat_ctx)

        assert result["duration_ms"] > 0

    def test_run_json_roundtrip(self, mock_onnx_session, mock_tokenizer, sample_chat_ctx):
        runner = self._make_runner_with_mocks(mock_onnx_session, mock_tokenizer)
        input_bytes = json.dumps({"chat_ctx": sample_chat_ctx}).encode()
        output_bytes = runner.run(input_bytes)
        result = json.loads(output_bytes)

        assert isinstance(result, dict)
        assert "eou_probability" in result
        assert "language" in result
        assert "emotion" in result

    def test_predict_not_initialized_raises(self, sample_chat_ctx):
        runner = _LSDRunnerBase("indic")
        with pytest.raises(RuntimeError, match="not initialized"):
            runner.predict(sample_chat_ctx)
