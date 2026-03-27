"""Prepare End-of-Utterance (EOU) training data.

Generates positive (complete turn) and negative (truncated turn) examples
from conversational datasets for EOU detection training.
"""

from __future__ import annotations

import json
import random
import re
import unicodedata
from pathlib import Path

from chat_template import create_eou_negative, create_eou_positive


def normalize_text(text: str) -> str:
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


def generate_eou_examples(
    conversations: list[list[dict[str, str]]],
    language: str,
    negative_ratios: tuple[float, ...] = (0.3, 0.5, 0.7),
) -> list[dict]:
    """Generate EOU training examples from conversations.

    For each conversation:
    - 1 positive example (complete, eou=1)
    - N negative examples (truncated at different ratios, eou=0)

    Args:
        conversations: List of conversations, each a list of message dicts.
        language: BCP 47 language tag for these conversations.
        negative_ratios: Truncation ratios for negative examples.

    Returns:
        List of training examples with messages, eou_label, language.
    """
    examples = []

    for conv in conversations:
        if not conv or len(conv) < 2:
            continue

        # Normalize all message content
        normalized = [
            {"role": m["role"], "content": normalize_text(m["content"])}
            for m in conv
            if m.get("role") in ("user", "assistant") and m.get("content")
        ]

        if len(normalized) < 2:
            continue

        # Positive example: full conversation
        examples.append({
            "messages": normalized,
            "eou_label": 1,
            "language": language,
        })

        # Negative examples: truncated at various ratios
        for ratio in negative_ratios:
            examples.append({
                "messages": normalized,
                "eou_label": 0,
                "language": language,
                "truncate_ratio": ratio,
            })

        # Hard negative: cut at a conjunction or filler word
        last_msg = normalized[-1]["content"]
        hard_neg = _create_hard_negative(normalized, last_msg)
        if hard_neg:
            examples.append({
                "messages": hard_neg,
                "eou_label": 0,
                "language": language,
            })

    return examples


# Conjunction/filler patterns by language for hard negatives
_CONJUNCTIONS = {
    "hi-IN": ["aur", "lekin", "kyunki", "toh", "par", "phir", "matlab"],
    "bn-IN": ["ar", "kintu", "karon", "tai", "tobe"],
    "ta-IN": ["mattrum", "aanaal", "athanaal", "appo"],
    "te-IN": ["mariyu", "kaani", "endukante", "appudu"],
    "en-IN": ["and", "but", "because", "so", "then", "like", "actually"],
    "en-US": ["and", "but", "because", "so", "then", "like", "actually"],
}


def _create_hard_negative(
    messages: list[dict[str, str]], last_content: str
) -> list[dict[str, str]] | None:
    """Create hard negative by cutting after a conjunction/filler."""
    words = last_content.split()
    if len(words) < 4:
        return None

    # Find a conjunction in the middle of the sentence
    for i, word in enumerate(words[1:-1], start=1):
        if word.lower() in ("and", "but", "because", "so", "then", "or",
                            "aur", "lekin", "kyunki", "toh", "par",
                            "aur", "matlab", "like", "actually"):
            truncated = messages[:-1] + [
                {"role": messages[-1]["role"], "content": " ".join(words[:i + 1])}
            ]
            return truncated

    return None


def process_jsonl_conversations(
    input_path: str,
    output_path: str,
    language: str,
) -> int:
    """Process a JSONL file of conversations into EOU training data.

    Expected input format (one per line):
    {"messages": [{"role": "user", "content": "..."}, {"role": "assistant", "content": "..."}]}

    Args:
        input_path: Path to input JSONL file.
        output_path: Path to output JSONL file.
        language: BCP 47 language tag.

    Returns:
        Number of examples generated.
    """
    conversations = []
    with open(input_path) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            data = json.loads(line)
            if "messages" in data:
                conversations.append(data["messages"])

    examples = generate_eou_examples(conversations, language)
    random.shuffle(examples)

    with open(output_path, "w") as f:
        for ex in examples:
            f.write(json.dumps(ex, ensure_ascii=False) + "\n")

    return len(examples)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Prepare EOU training data")
    parser.add_argument("--input", required=True, help="Input JSONL file")
    parser.add_argument("--output", required=True, help="Output JSONL file")
    parser.add_argument("--language", required=True, help="BCP 47 language tag (e.g., hi-IN)")
    args = parser.parse_args()

    count = process_jsonl_conversations(args.input, args.output, args.language)
    print(f"Generated {count} EOU examples for {args.language}")
