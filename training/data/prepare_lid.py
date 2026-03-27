"""Prepare Language Identification (LID) training data.

Processes various language datasets into the unified LSD training format.
Supports native script text, romanized text, and code-mixed text.
"""

from __future__ import annotations

import json
import random
import re
import unicodedata
from pathlib import Path

# Mapping from dataset-specific language codes to our BCP 47 tags
_LANG_CODE_MAP = {
    # ISO 639-1 to BCP 47
    "hi": "hi-IN",
    "bn": "bn-IN",
    "ta": "ta-IN",
    "te": "te-IN",
    "kn": "kn-IN",
    "ml": "ml-IN",
    "mr": "mr-IN",
    "gu": "gu-IN",
    "pa": "pa-IN",
    "or": "or-IN",
    "as": "as-IN",
    "ur": "ur-IN",
    "sd": "sd-IN",
    "ne": "ne-NP",
    "si": "si-LK",
    "en": "en-IN",
    # Common dataset codes
    "hin": "hi-IN",
    "ben": "bn-IN",
    "tam": "ta-IN",
    "tel": "te-IN",
    "kan": "kn-IN",
    "mal": "ml-IN",
    "mar": "mr-IN",
    "guj": "gu-IN",
    "pan": "pa-IN",
    "ori": "or-IN",
    "asm": "as-IN",
    "urd": "ur-IN",
    "eng": "en-IN",
    "english": "en-IN",
    "hindi": "hi-IN",
}


def detect_code_mixing(text: str, primary_lang: str) -> str | None:
    """Detect if text is code-mixed and return appropriate tag.

    Returns the code-mixed tag (e.g., 'hi-EN' for Hinglish) if mixing
    is detected, or None if text is monolingual.
    """
    if primary_lang not in ("hi-IN", "bn-IN", "ta-IN", "te-IN",
                            "kn-IN", "ml-IN", "mr-IN"):
        return None

    # Count Latin vs non-Latin characters (excluding digits/spaces/punctuation)
    latin_count = 0
    non_latin_count = 0
    for ch in text:
        if ch.isalpha():
            if ord(ch) < 128:
                latin_count += 1
            else:
                non_latin_count += 1

    total = latin_count + non_latin_count
    if total == 0:
        return None

    latin_ratio = latin_count / total

    # Code-mixed if 20-80% Latin characters
    if 0.2 < latin_ratio < 0.8:
        base = primary_lang.split("-")[0]
        return f"{base}-EN"

    # Romanized Indic (mostly Latin, but not English)
    if latin_ratio > 0.8 and _has_indic_transliteration_patterns(text, primary_lang):
        base = primary_lang.split("-")[0]
        return f"{base}-EN"

    return None


def _has_indic_transliteration_patterns(text: str, lang: str) -> bool:
    """Check for common romanized Indic patterns (basic heuristic)."""
    hindi_patterns = [
        r"\b(kya|hai|hain|nahi|mein|ka|ki|ko|se|ne|bhi|aur|par|lekin|toh)\b",
        r"\b(namaste|dhanyavaad|theek|accha|bahut|kaise|kaisa)\b",
    ]
    bengali_patterns = [
        r"\b(ki|kemon|ache|naki|tai|ar|ebong|kintu)\b",
    ]
    tamil_patterns = [
        r"\b(enna|epdi|irukku|nandri|vanakkam|illa)\b",
    ]

    patterns = {
        "hi-IN": hindi_patterns,
        "bn-IN": bengali_patterns,
        "ta-IN": tamil_patterns,
    }

    text_lower = text.lower()
    for pattern in patterns.get(lang, hindi_patterns):
        if re.search(pattern, text_lower):
            return True
    return False


def normalize_lang_code(code: str) -> str:
    """Normalize a language code to our BCP 47 format."""
    code = code.strip().lower()
    if code in _LANG_CODE_MAP:
        return _LANG_CODE_MAP[code]
    # Try as-is if it looks like BCP 47
    if "-" in code and len(code) <= 6:
        return code
    return "other"


def create_lid_example(
    text: str,
    language: str,
    detect_codemix: bool = True,
) -> dict:
    """Create a single LID training example.

    Args:
        text: The text content.
        language: BCP 47 language tag.
        detect_codemix: Whether to auto-detect code-mixing.

    Returns:
        Training example dict.
    """
    if detect_codemix:
        codemixed = detect_code_mixing(text, language)
        if codemixed:
            language = codemixed

    # Wrap as a conversation (user utterance)
    messages = [{"role": "user", "content": text}]

    return {
        "messages": messages,
        "language": language,
    }


def process_indicnlp_corpus(
    input_dir: str,
    output_path: str,
    max_samples_per_lang: int = 10000,
) -> int:
    """Process IndicNLP Corpus format data.

    Expected: One directory per language, containing text files.

    Args:
        input_dir: Root directory of IndicNLP corpus.
        output_path: Output JSONL file path.
        max_samples_per_lang: Maximum samples per language.

    Returns:
        Total number of examples.
    """
    input_path = Path(input_dir)
    examples = []

    for lang_dir in sorted(input_path.iterdir()):
        if not lang_dir.is_dir():
            continue
        lang_code = normalize_lang_code(lang_dir.name)
        if lang_code == "other":
            continue

        lang_texts = []
        for txt_file in lang_dir.glob("*.txt"):
            with open(txt_file, encoding="utf-8", errors="ignore") as f:
                for line in f:
                    line = line.strip()
                    if len(line) > 10:  # Skip very short lines
                        lang_texts.append(line)

        # Sample if too many
        if len(lang_texts) > max_samples_per_lang:
            lang_texts = random.sample(lang_texts, max_samples_per_lang)

        for text in lang_texts:
            examples.append(create_lid_example(text, lang_code))

    random.shuffle(examples)

    with open(output_path, "w", encoding="utf-8") as f:
        for ex in examples:
            f.write(json.dumps(ex, ensure_ascii=False) + "\n")

    return len(examples)


def process_tsv_dataset(
    input_path: str,
    output_path: str,
    text_col: int = 0,
    lang_col: int = 1,
    delimiter: str = "\t",
    max_samples: int = 50000,
) -> int:
    """Process a TSV/CSV dataset with text and language columns.

    Args:
        input_path: Path to input TSV file.
        output_path: Path to output JSONL file.
        text_col: Column index for text.
        lang_col: Column index for language label.
        delimiter: Column delimiter.
        max_samples: Maximum total samples.

    Returns:
        Number of examples.
    """
    examples = []

    with open(input_path, encoding="utf-8", errors="ignore") as f:
        for line in f:
            parts = line.strip().split(delimiter)
            if len(parts) <= max(text_col, lang_col):
                continue
            text = parts[text_col].strip()
            lang = normalize_lang_code(parts[lang_col].strip())
            if text and lang != "other":
                examples.append(create_lid_example(text, lang))

    if len(examples) > max_samples:
        examples = random.sample(examples, max_samples)

    with open(output_path, "w", encoding="utf-8") as f:
        for ex in examples:
            f.write(json.dumps(ex, ensure_ascii=False) + "\n")

    return len(examples)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Prepare LID training data")
    parser.add_argument("--format", choices=["indicnlp", "tsv"], required=True)
    parser.add_argument("--input", required=True, help="Input path")
    parser.add_argument("--output", required=True, help="Output JSONL file")
    parser.add_argument("--max-samples", type=int, default=10000)
    args = parser.parse_args()

    if args.format == "indicnlp":
        count = process_indicnlp_corpus(args.input, args.output, args.max_samples)
    else:
        count = process_tsv_dataset(args.input, args.output, max_samples=args.max_samples)

    print(f"Generated {count} LID examples")
