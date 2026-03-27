from __future__ import annotations

from unittest.mock import MagicMock, patch

import numpy as np
import pytest

from livekit.plugins.lsd_detector.base import LSDModelBase
from livekit.plugins.lsd_detector.datatypes import LSDPrediction


class TestLSDModelBase:
    def _make_model_with_mock_runner(self, mock_onnx_session, mock_tokenizer):
        from livekit.plugins.lsd_detector.base import _LSDRunnerBase

        model = LSDModelBase(model_type="indic")
        runner = _LSDRunnerBase("indic")
        runner._session = mock_onnx_session
        runner._tokenizer = mock_tokenizer
        model._runner = runner
        return model

    @pytest.mark.asyncio
    async def test_predict_end_of_turn_returns_float(
        self, mock_onnx_session, mock_tokenizer, sample_chat_ctx
    ):
        model = self._make_model_with_mock_runner(mock_onnx_session, mock_tokenizer)
        result = await model.predict_end_of_turn(sample_chat_ctx)

        assert isinstance(result, float)
        assert 0.0 <= result <= 1.0

    @pytest.mark.asyncio
    async def test_predict_full_returns_lsd_prediction(
        self, mock_onnx_session, mock_tokenizer, sample_chat_ctx
    ):
        model = self._make_model_with_mock_runner(mock_onnx_session, mock_tokenizer)
        result = await model.predict_full(sample_chat_ctx)

        assert isinstance(result, LSDPrediction)
        assert 0.0 <= result.eou_probability <= 1.0
        assert result.language == "hi-IN"
        assert result.emotion == "neutral"
        assert result.duration_ms > 0

    @pytest.mark.asyncio
    async def test_supports_language_exact(self):
        model = LSDModelBase()
        assert await model.supports_language("hi-IN") is True
        assert await model.supports_language("en-US") is True
        assert await model.supports_language("ta-IN") is True

    @pytest.mark.asyncio
    async def test_supports_language_base_code(self):
        model = LSDModelBase()
        assert await model.supports_language("hi") is True
        assert await model.supports_language("en") is True

    @pytest.mark.asyncio
    async def test_supports_language_none(self):
        model = LSDModelBase()
        assert await model.supports_language(None) is True

    @pytest.mark.asyncio
    async def test_supports_language_unknown(self):
        model = LSDModelBase()
        assert await model.supports_language("xx-YY") is False

    @pytest.mark.asyncio
    async def test_unlikely_threshold_default(self):
        model = LSDModelBase()
        threshold = await model.unlikely_threshold(None)
        assert threshold == 0.5

    @pytest.mark.asyncio
    async def test_unlikely_threshold_override(self):
        model = LSDModelBase(unlikely_threshold_override=0.7)
        threshold = await model.unlikely_threshold("hi-IN")
        assert threshold == 0.7

    @pytest.mark.asyncio
    async def test_extract_messages_from_list(self, sample_chat_ctx):
        messages = LSDModelBase._extract_messages(sample_chat_ctx)
        assert isinstance(messages, list)
        assert len(messages) == 3
        assert messages[0]["role"] == "user"

    @pytest.mark.asyncio
    async def test_extract_messages_from_chat_context(self):
        # Mock LiveKit ChatContext
        mock_ctx = MagicMock()
        mock_msg1 = MagicMock()
        mock_msg1.role = MagicMock(value="user")
        mock_msg1.content = "hello"
        mock_msg2 = MagicMock()
        mock_msg2.role = MagicMock(value="assistant")
        mock_msg2.content = "hi there"
        mock_ctx.messages = [mock_msg1, mock_msg2]

        messages = LSDModelBase._extract_messages(mock_ctx)
        assert len(messages) == 2
        assert messages[0]["role"] == "user"
        assert messages[0]["content"] == "hello"

    @pytest.mark.asyncio
    async def test_extract_messages_invalid_type(self):
        with pytest.raises(TypeError):
            LSDModelBase._extract_messages("not a valid type")
