from livekit.plugins.lsd_detector.base import (
    _combine_adjacent_messages,
    format_chat_ctx,
)


def test_combine_adjacent_same_role():
    messages = [
        {"role": "user", "content": "hello"},
        {"role": "user", "content": "how are you"},
        {"role": "assistant", "content": "fine"},
    ]
    combined = _combine_adjacent_messages(messages)
    assert len(combined) == 2
    assert combined[0]["content"] == "hello how are you"
    assert combined[1]["content"] == "fine"


def test_combine_no_adjacent():
    messages = [
        {"role": "user", "content": "hello"},
        {"role": "assistant", "content": "hi"},
        {"role": "user", "content": "bye"},
    ]
    combined = _combine_adjacent_messages(messages)
    assert len(combined) == 3


def test_combine_empty():
    assert _combine_adjacent_messages([]) == []


def test_format_chat_ctx_basic(sample_chat_ctx):
    result = format_chat_ctx(sample_chat_ctx, normalize=False)
    assert "<|im_start|>" in result
    assert "<|im_end|>" in result
    assert "<|user|>" in result
    assert "<|assistant|>" in result


def test_format_chat_ctx_filters_system():
    messages = [
        {"role": "system", "content": "You are helpful"},
        {"role": "user", "content": "hello"},
        {"role": "assistant", "content": "hi"},
    ]
    result = format_chat_ctx(messages, normalize=False)
    assert "You are helpful" not in result
    assert "hello" in result


def test_format_chat_ctx_truncates_turns():
    messages = [
        {"role": "user", "content": f"msg {i}"}
        for i in range(20)
    ]
    result = format_chat_ctx(messages, normalize=False)
    # Should only contain last MAX_HISTORY_TURNS messages
    assert "msg 19" in result
    assert "msg 0" not in result


def test_format_chat_ctx_normalizes(sample_chat_ctx):
    result = format_chat_ctx(sample_chat_ctx, normalize=True)
    # Should be lowercased, no commas
    assert "Namaste" not in result  # Original had capital N
    # Content should be normalized
    assert "namaste" in result


def test_format_chat_ctx_hindi():
    messages = [
        {"role": "user", "content": "\u0928\u092e\u0938\u094d\u0924\u0947"},
        {"role": "assistant", "content": "\u0928\u092e\u0938\u094d\u0924\u0947! \u0915\u0948\u0938\u0947 \u0939\u0948\u0902?"},
    ]
    result = format_chat_ctx(messages, normalize=True)
    assert "\u0928\u092e\u0938\u094d\u0924\u0947" in result
