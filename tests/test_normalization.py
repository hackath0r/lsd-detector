from livekit.plugins.lsd_detector.base import _normalize_text


def test_lowercase():
    assert _normalize_text("Hello World") == "hello world"


def test_empty():
    assert _normalize_text("") == ""


def test_whitespace_consolidation():
    assert _normalize_text("hello   world") == "hello world"
    assert _normalize_text("  hello  ") == "hello"


def test_punctuation_removal():
    assert _normalize_text("hello, world!") == "hello world"
    assert _normalize_text("what's up?") == "what's up"


def test_preserve_apostrophes_hyphens():
    assert _normalize_text("don't") == "don't"
    assert _normalize_text("well-known") == "well-known"


def test_nfkc_normalization():
    # Full-width to ASCII
    assert _normalize_text("\uff28\uff45\uff4c\uff4c\uff4f") == "hello"


def test_devanagari_preserved():
    text = "\u0928\u092e\u0938\u094d\u0924\u0947"
    result = _normalize_text(text)
    assert "\u0928\u092e\u0938\u094d\u0924\u0947" in result


def test_tamil_preserved():
    text = "\u0bb5\u0ba3\u0b95\u0bcd\u0b95\u0bae\u0bcd"
    result = _normalize_text(text)
    assert "\u0bb5\u0ba3\u0b95\u0bcd\u0b95\u0bae\u0bcd" in result


def test_bengali_preserved():
    text = "\u09a8\u09ae\u09b8\u09cd\u0995\u09be\u09b0"
    result = _normalize_text(text)
    assert "\u09a8\u09ae\u09b8\u09cd\u0995\u09be\u09b0" in result


def test_hinglish_code_mixed():
    text = "Bhai mujhe ek coffee chahiye, large wala"
    result = _normalize_text(text)
    assert result == "bhai mujhe ek coffee chahiye large wala"


def test_mixed_script():
    text = "\u092e\u0948\u0902 fine \u0939\u0942\u0901"
    result = _normalize_text(text)
    assert "\u092e\u0948\u0902" in result
    assert "fine" in result
    assert "\u0939\u0942\u0901" in result
