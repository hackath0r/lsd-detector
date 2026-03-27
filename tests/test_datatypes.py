from livekit.plugins.lsd_detector.datatypes import EMOTION_TAGS, LSDPrediction


def test_lsd_prediction_creation():
    pred = LSDPrediction(
        eou_probability=0.85,
        language="hi-IN",
        language_confidence=0.92,
        emotion="neutral",
        emotion_confidence=0.78,
        duration_ms=45.3,
    )
    assert pred.eou_probability == 0.85
    assert pred.language == "hi-IN"
    assert pred.language_confidence == 0.92
    assert pred.emotion == "neutral"
    assert pred.emotion_confidence == 0.78
    assert pred.duration_ms == 45.3


def test_lsd_prediction_frozen():
    pred = LSDPrediction(
        eou_probability=0.5,
        language="en-US",
        language_confidence=0.9,
        emotion="happy",
        emotion_confidence=0.8,
        duration_ms=30.0,
    )
    try:
        pred.eou_probability = 0.9  # type: ignore[misc]
        assert False, "Should be frozen"
    except AttributeError:
        pass


def test_emotion_tags_list():
    assert len(EMOTION_TAGS) == 7
    assert "neutral" in EMOTION_TAGS
    assert "happy" in EMOTION_TAGS
    assert "disgusted" in EMOTION_TAGS
