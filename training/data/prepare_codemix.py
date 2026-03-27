"""Prepare code-mixed (Hinglish, Banglish, etc.) training data.

Handles mixed-script and romanized Indic text that's extremely common
in Indian conversational AI scenarios.
"""

from __future__ import annotations

import json
import random
import re
from pathlib import Path


def process_hinglish_corpus(
    input_path: str,
    output_path: str,
    max_samples: int = 15000,
) -> int:
    """Process Hinglish (Hindi-English code-mixed) corpus.

    Supports multiple formats:
    - JSONL: {"text": "...", "label": "..."}
    - TSV: text<TAB>label
    - Plain text: one sentence per line (all labeled as hi-EN)

    Args:
        input_path: Path to input file.
        output_path: Path to output JSONL file.
        max_samples: Maximum samples.

    Returns:
        Number of examples.
    """
    examples = []
    path = Path(input_path)

    if path.suffix in (".jsonl", ".json"):
        with open(input_path, encoding="utf-8") as f:
            for line in f:
                data = json.loads(line.strip())
                text = data.get("text") or data.get("sentence", "")
                if text:
                    examples.append(_make_codemix_example(text, "hi-EN"))
    elif path.suffix in (".tsv", ".csv"):
        delimiter = "\t" if path.suffix == ".tsv" else ","
        with open(input_path, encoding="utf-8") as f:
            for line in f:
                parts = line.strip().split(delimiter)
                if parts:
                    examples.append(_make_codemix_example(parts[0], "hi-EN"))
    else:
        with open(input_path, encoding="utf-8") as f:
            for line in f:
                text = line.strip()
                if text:
                    examples.append(_make_codemix_example(text, "hi-EN"))

    if len(examples) > max_samples:
        examples = random.sample(examples, max_samples)

    with open(output_path, "w", encoding="utf-8") as f:
        for ex in examples:
            f.write(json.dumps(ex, ensure_ascii=False) + "\n")

    return len(examples)


def generate_synthetic_codemix(
    mono_examples: list[dict],
    target_lang: str,
    output_path: str,
    mix_ratio: float = 0.3,
    max_samples: int = 5000,
) -> int:
    """Generate synthetic code-mixed examples from monolingual data.

    Takes monolingual examples and intersperses English words/phrases
    to simulate code-mixing. This is a basic augmentation — real
    code-mixed data should be preferred.

    Args:
        mono_examples: Monolingual training examples.
        target_lang: Base language (e.g., "hi-IN" → generates "hi-EN").
        output_path: Output JSONL file.
        mix_ratio: Probability of replacing a word with English equivalent.
        max_samples: Maximum samples.

    Returns:
        Number of examples.
    """
    # Common English words that naturally appear in code-mixed speech
    english_fillers = [
        "actually", "basically", "like", "you know", "I mean",
        "so", "but", "okay", "fine", "right", "yes", "no",
        "please", "thanks", "sorry", "excuse me", "hello",
        "bye", "meeting", "office", "phone", "message",
        "problem", "solution", "issue", "update", "coffee",
    ]

    base = target_lang.split("-")[0]
    codemix_tag = f"{base}-EN"
    examples = []

    for ex in mono_examples[:max_samples]:
        messages = ex.get("messages", [])
        if not messages:
            continue

        mixed_messages = []
        for msg in messages:
            content = msg["content"]
            words = content.split()
            if len(words) > 3:
                # Insert English filler at random position
                insert_pos = random.randint(1, len(words) - 1)
                filler = random.choice(english_fillers)
                words.insert(insert_pos, filler)
            mixed_messages.append({
                "role": msg["role"],
                "content": " ".join(words),
            })

        examples.append({
            "messages": mixed_messages,
            "language": codemix_tag,
            "eou_label": ex.get("eou_label"),
            "emotion": ex.get("emotion"),
        })

    with open(output_path, "w", encoding="utf-8") as f:
        for ex in examples:
            # Remove None values
            clean = {k: v for k, v in ex.items() if v is not None}
            f.write(json.dumps(clean, ensure_ascii=False) + "\n")

    return len(examples)


def _make_codemix_example(text: str, language: str) -> dict:
    return {
        "messages": [{"role": "user", "content": text}],
        "language": language,
    }


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Prepare code-mixed training data")
    parser.add_argument("--input", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--max-samples", type=int, default=15000)
    args = parser.parse_args()

    count = process_hinglish_corpus(args.input, args.output, args.max_samples)
    print(f"Generated {count} code-mixed examples")
