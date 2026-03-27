"""Prepare Emotion Detection training data.

Processes emotion datasets (EmoInHindi, SemEval, etc.) into unified format.
"""

from __future__ import annotations

import json
import random
from pathlib import Path

# Mapping from various dataset emotion labels to our 7 classes
_EMOTION_MAP = {
    # Standard
    "neutral": "neutral",
    "happy": "happy",
    "sad": "sad",
    "angry": "angry",
    "surprised": "surprised",
    "fearful": "fearful",
    "disgusted": "disgusted",
    # Aliases
    "joy": "happy",
    "happiness": "happy",
    "sadness": "sad",
    "anger": "angry",
    "fear": "fearful",
    "surprise": "surprised",
    "disgust": "disgusted",
    # EmoInHindi labels
    "excitement": "happy",
    "gratitude": "happy",
    "love": "happy",
    "curiosity": "neutral",
    "confusion": "neutral",
    "disappointment": "sad",
    "grief": "sad",
    "remorse": "sad",
    "embarrassment": "fearful",
    "nervousness": "fearful",
    "annoyance": "angry",
    "disapproval": "angry",
    "contempt": "disgusted",
    "amusement": "happy",
    "admiration": "happy",
    "optimism": "happy",
    "caring": "happy",
    "pride": "happy",
    "relief": "happy",
    "approval": "happy",
    "desire": "neutral",
    "realization": "surprised",
}


def normalize_emotion(label: str) -> str | None:
    """Normalize an emotion label to one of our 7 classes."""
    label = label.strip().lower()
    return _EMOTION_MAP.get(label)


def create_emotion_example(
    text: str,
    emotion: str,
    language: str = "en-IN",
) -> dict | None:
    """Create a single emotion training example.

    Args:
        text: The text content.
        emotion: Raw emotion label (will be normalized).
        language: BCP 47 language tag.

    Returns:
        Training example dict or None if emotion can't be mapped.
    """
    normalized = normalize_emotion(emotion)
    if normalized is None:
        return None

    messages = [{"role": "user", "content": text}]

    return {
        "messages": messages,
        "emotion": normalized,
        "language": language,
    }


def process_emoin_hindi(
    input_path: str,
    output_path: str,
    max_samples: int = 20000,
) -> int:
    """Process EmoInHindi dataset.

    Expected format: JSONL with fields: text, emotion (or utterance, label).

    Args:
        input_path: Path to input file.
        output_path: Path to output JSONL file.
        max_samples: Maximum samples.

    Returns:
        Number of examples.
    """
    examples = []

    with open(input_path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            data = json.loads(line)

            text = data.get("text") or data.get("utterance") or data.get("content", "")
            emotion = data.get("emotion") or data.get("label", "")

            ex = create_emotion_example(text, emotion, language="hi-IN")
            if ex:
                examples.append(ex)

    if len(examples) > max_samples:
        examples = random.sample(examples, max_samples)

    with open(output_path, "w", encoding="utf-8") as f:
        for ex in examples:
            f.write(json.dumps(ex, ensure_ascii=False) + "\n")

    return len(examples)


def process_semeval_emotion(
    input_path: str,
    output_path: str,
    language: str = "en-IN",
    max_samples: int = 20000,
) -> int:
    """Process SemEval-style emotion dataset.

    Expected format: TSV with columns: text, emotion_label
    Or JSONL with fields: text, label/emotion

    Args:
        input_path: Path to input file.
        output_path: Path to output JSONL file.
        language: BCP 47 language tag.
        max_samples: Maximum samples.

    Returns:
        Number of examples.
    """
    examples = []
    path = Path(input_path)

    if path.suffix == ".jsonl" or path.suffix == ".json":
        with open(input_path, encoding="utf-8") as f:
            for line in f:
                data = json.loads(line.strip())
                text = data.get("text", "")
                emotion = data.get("label") or data.get("emotion", "")
                ex = create_emotion_example(text, emotion, language)
                if ex:
                    examples.append(ex)
    else:
        # TSV format
        with open(input_path, encoding="utf-8") as f:
            for line in f:
                parts = line.strip().split("\t")
                if len(parts) >= 2:
                    text, emotion = parts[0], parts[1]
                    ex = create_emotion_example(text, emotion, language)
                    if ex:
                        examples.append(ex)

    if len(examples) > max_samples:
        examples = random.sample(examples, max_samples)

    with open(output_path, "w", encoding="utf-8") as f:
        for ex in examples:
            f.write(json.dumps(ex, ensure_ascii=False) + "\n")

    return len(examples)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Prepare emotion training data")
    parser.add_argument("--format", choices=["emoin_hindi", "semeval"], required=True)
    parser.add_argument("--input", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--language", default="en-IN")
    parser.add_argument("--max-samples", type=int, default=20000)
    args = parser.parse_args()

    if args.format == "emoin_hindi":
        count = process_emoin_hindi(args.input, args.output, args.max_samples)
    else:
        count = process_semeval_emotion(
            args.input, args.output, args.language, args.max_samples
        )

    print(f"Generated {count} emotion examples")
