"""Merge all task-specific datasets into a unified training format.

Combines EOU, LID, and emotion datasets into a single JSONL file
with task masks indicating which labels are available for each example.
"""

from __future__ import annotations

import json
import random
from pathlib import Path

from transformers import AutoTokenizer

# Add parent directory to path for imports
import sys
sys.path.insert(0, str(Path(__file__).parent.parent))

from data.chat_template import create_eou_negative, format_messages


def merge_datasets(
    eou_files: list[str],
    lid_files: list[str],
    emotion_files: list[str],
    output_path: str,
    tokenizer_name: str = "Qwen/Qwen2.5-0.5B-Instruct",
    max_seq_length: int = 128,
    seed: int = 42,
) -> dict[str, int]:
    """Merge all datasets into unified training format.

    Each output example has:
    - input_ids: tokenized conversation
    - attention_mask: padding mask
    - eou_label: 0 or 1 (or -1 if not available)
    - lid_label: language index (or -1 if not available)
    - emotion_label: emotion index (or -1 if not available)
    - task_mask: [has_eou, has_lid, has_emotion]

    Args:
        eou_files: List of EOU JSONL file paths.
        lid_files: List of LID JSONL file paths.
        emotion_files: List of emotion JSONL file paths.
        output_path: Output JSONL file path.
        tokenizer_name: HuggingFace tokenizer to use.
        max_seq_length: Maximum token sequence length.
        seed: Random seed.

    Returns:
        Dict with counts per task.
    """
    random.seed(seed)

    from livekit.plugins.lsd_detector.models import (
        EMOTION_TAG_TO_IDX,
        LANGUAGE_TAG_TO_IDX,
    )

    tokenizer = AutoTokenizer.from_pretrained(tokenizer_name, truncation_side="left")

    stats = {"eou": 0, "lid": 0, "emotion": 0, "total": 0}
    all_examples = []

    # Process EOU examples
    for fpath in eou_files:
        for ex in _read_jsonl(fpath):
            messages = ex.get("messages", [])
            eou_label = ex.get("eou_label", -1)
            language = ex.get("language", "")
            truncate_ratio = ex.get("truncate_ratio")

            if truncate_ratio is not None and eou_label == 0:
                text = create_eou_negative(messages, truncate_ratio)
            else:
                text = format_messages(messages)

            lid_label = LANGUAGE_TAG_TO_IDX.get(language, -1)

            tokens = _tokenize(tokenizer, text, max_seq_length)
            all_examples.append({
                **tokens,
                "eou_label": eou_label,
                "lid_label": lid_label,
                "emotion_label": -1,
                "task_mask": [1, 1 if lid_label >= 0 else 0, 0],
            })
            stats["eou"] += 1
            if lid_label >= 0:
                stats["lid"] += 1

    # Process LID examples
    for fpath in lid_files:
        for ex in _read_jsonl(fpath):
            messages = ex.get("messages", [])
            language = ex.get("language", "")
            lid_label = LANGUAGE_TAG_TO_IDX.get(language, -1)

            if lid_label < 0:
                continue

            text = format_messages(messages)
            tokens = _tokenize(tokenizer, text, max_seq_length)
            all_examples.append({
                **tokens,
                "eou_label": -1,
                "lid_label": lid_label,
                "emotion_label": -1,
                "task_mask": [0, 1, 0],
            })
            stats["lid"] += 1

    # Process emotion examples
    for fpath in emotion_files:
        for ex in _read_jsonl(fpath):
            messages = ex.get("messages", [])
            emotion = ex.get("emotion", "")
            language = ex.get("language", "")

            emotion_label = EMOTION_TAG_TO_IDX.get(emotion, -1)
            if emotion_label < 0:
                continue

            lid_label = LANGUAGE_TAG_TO_IDX.get(language, -1)
            text = format_messages(messages)
            tokens = _tokenize(tokenizer, text, max_seq_length)
            all_examples.append({
                **tokens,
                "eou_label": -1,
                "lid_label": lid_label,
                "emotion_label": emotion_label,
                "task_mask": [0, 1 if lid_label >= 0 else 0, 1],
            })
            stats["emotion"] += 1
            if lid_label >= 0:
                stats["lid"] += 1

    random.shuffle(all_examples)
    stats["total"] = len(all_examples)

    with open(output_path, "w") as f:
        for ex in all_examples:
            f.write(json.dumps(ex) + "\n")

    return stats


def _tokenize(tokenizer, text: str, max_length: int) -> dict:
    """Tokenize text and return input_ids and attention_mask as lists."""
    encoding = tokenizer(
        text,
        add_special_tokens=False,
        max_length=max_length,
        truncation=True,
        padding="max_length",
        return_tensors=None,
    )
    return {
        "input_ids": encoding["input_ids"],
        "attention_mask": encoding["attention_mask"],
    }


def _read_jsonl(path: str):
    """Yield parsed JSON objects from a JSONL file."""
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                yield json.loads(line)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Merge datasets for LSD training")
    parser.add_argument("--eou-files", nargs="*", default=[], help="EOU JSONL files")
    parser.add_argument("--lid-files", nargs="*", default=[], help="LID JSONL files")
    parser.add_argument("--emotion-files", nargs="*", default=[], help="Emotion JSONL files")
    parser.add_argument("--output", required=True, help="Output JSONL file")
    parser.add_argument("--tokenizer", default="Qwen/Qwen2.5-0.5B-Instruct")
    parser.add_argument("--max-seq-length", type=int, default=128)
    args = parser.parse_args()

    stats = merge_datasets(
        eou_files=args.eou_files,
        lid_files=args.lid_files,
        emotion_files=args.emotion_files,
        output_path=args.output,
        tokenizer_name=args.tokenizer,
        max_seq_length=args.max_seq_length,
    )

    print(f"Merged dataset stats: {json.dumps(stats, indent=2)}")
