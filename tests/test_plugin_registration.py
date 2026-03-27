from livekit.plugins.lsd_detector import (
    EMOTION_TAGS,
    LANGUAGE_TAGS,
    IndicModel,
    LSDPrediction,
    __version__,
)
from livekit.plugins.lsd_detector.models import (
    EMOTION_TAG_TO_IDX,
    LANGUAGE_TAG_TO_IDX,
    NUM_EMOTIONS,
    NUM_LANGUAGES,
)


def test_version():
    assert __version__ == "0.1.0"


def test_exports():
    assert IndicModel is not None
    assert LSDPrediction is not None


def test_language_tags_count():
    assert NUM_LANGUAGES == 25
    assert len(LANGUAGE_TAGS) == 25


def test_emotion_tags_count():
    assert NUM_EMOTIONS == 7
    assert len(EMOTION_TAGS) == 7


def test_language_tag_index_mapping():
    assert LANGUAGE_TAG_TO_IDX["en-US"] == 0
    assert LANGUAGE_TAG_TO_IDX["hi-IN"] == 2
    assert LANGUAGE_TAG_TO_IDX["other"] == 24


def test_emotion_tag_index_mapping():
    assert EMOTION_TAG_TO_IDX["neutral"] == 0
    assert EMOTION_TAG_TO_IDX["happy"] == 1
    assert EMOTION_TAG_TO_IDX["disgusted"] == 6


def test_indic_languages_present():
    indic_langs = ["hi-IN", "bn-IN", "ta-IN", "te-IN", "kn-IN", "ml-IN",
                   "mr-IN", "gu-IN", "pa-IN", "or-IN", "as-IN", "ur-IN"]
    for lang in indic_langs:
        assert lang in LANGUAGE_TAGS, f"{lang} missing from LANGUAGE_TAGS"


def test_code_mixed_variants_present():
    code_mixed = ["hi-EN", "bn-EN", "ta-EN", "te-EN", "kn-EN", "ml-EN", "mr-EN"]
    for lang in code_mixed:
        assert lang in LANGUAGE_TAGS, f"{lang} missing from LANGUAGE_TAGS"
