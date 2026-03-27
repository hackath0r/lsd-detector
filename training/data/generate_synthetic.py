"""Generate synthetic training and evaluation data for pipeline testing.

Creates realistic multi-task examples across all Indic languages
for smoke-testing the training pipeline. For production use,
replace with real datasets (IndicVoices, EmoInHindi, GLUECoS, etc.)
"""

from __future__ import annotations

import json
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from livekit.plugins.lsd_detector.models import (
    EMOTION_TAG_TO_IDX,
    EMOTION_TAGS,
    LANGUAGE_TAG_TO_IDX,
    LANGUAGE_TAGS,
)

from chat_template import create_eou_negative, format_messages

# Sample utterances per language (small set for synthetic data)
SAMPLE_UTTERANCES = {
    "en-US": [
        ("Hello, how are you doing today?", "neutral"),
        ("I'm so happy to hear that!", "happy"),
        ("That's really frustrating, I can't believe it.", "angry"),
        ("Oh no, that's terrible news.", "sad"),
        ("Wow, I didn't expect that at all!", "surprised"),
        ("I'm worried about the upcoming exam.", "fearful"),
        ("The food was absolutely disgusting.", "disgusted"),
        ("Can you help me with my order please?", "neutral"),
        ("Thank you so much, you're amazing!", "happy"),
        ("I've been waiting for over an hour now.", "angry"),
    ],
    "en-IN": [
        ("Hello, how are you? Everything fine na?", "neutral"),
        ("That's wonderful news, I'm so glad!", "happy"),
        ("This is not acceptable at all, please fix it.", "angry"),
        ("I'm feeling quite low today actually.", "sad"),
        ("Oh really? That's quite unexpected!", "surprised"),
        ("I'm a bit nervous about the interview.", "fearful"),
        ("The service quality has gone down terribly.", "disgusted"),
        ("Could you please check my account balance?", "neutral"),
        ("Superb work, keep it up!", "happy"),
        ("Why is my order delayed again?", "angry"),
    ],
    "hi-IN": [
        ("\u0928\u092e\u0938\u094d\u0924\u0947, \u0906\u092a \u0915\u0948\u0938\u0947 \u0939\u0948\u0902?", "neutral"),
        ("\u092c\u0939\u0941\u0924 \u0905\u091a\u094d\u091b\u093e \u0932\u0917\u093e, \u092e\u0948\u0902 \u092c\u0939\u0941\u0924 \u0916\u0941\u0936 \u0939\u0942\u0901!", "happy"),
        ("\u092f\u0947 \u092c\u093f\u0932\u094d\u0915\u0941\u0932 \u0917\u0932\u0924 \u0939\u0948, \u092e\u0941\u091d\u0947 \u092c\u0939\u0941\u0924 \u0917\u0941\u0938\u094d\u0938\u093e \u0906 \u0930\u0939\u093e \u0939\u0948\u0964", "angry"),
        ("\u092e\u0941\u091d\u0947 \u092c\u0939\u0941\u0924 \u0926\u0941\u0916 \u0939\u094b \u0930\u0939\u093e \u0939\u0948 \u0906\u091c\u0964", "sad"),
        ("\u0905\u0930\u0947 \u0935\u093e\u0939, \u092f\u0947 \u0924\u094b \u092e\u0941\u091d\u0947 \u092a\u0924\u093e \u0939\u0940 \u0928\u0939\u0940\u0902 \u0925\u093e!", "surprised"),
        ("\u092e\u0941\u091d\u0947 \u0921\u0930 \u0932\u0917 \u0930\u0939\u093e \u0939\u0948 \u0915\u0932 \u0915\u0947 exam \u0915\u094b \u0932\u0947\u0915\u0930\u0964", "fearful"),
        ("\u092f\u0947 \u0916\u093e\u0928\u093e \u092c\u093f\u0932\u094d\u0915\u0941\u0932 \u0916\u0930\u093e\u092c \u0925\u093e\u0964", "disgusted"),
        ("\u0915\u094d\u092f\u093e \u0906\u092a \u092e\u0947\u0930\u0940 \u092e\u0926\u0926 \u0915\u0930 \u0938\u0915\u0924\u0947 \u0939\u0948\u0902?", "neutral"),
        ("\u0927\u0928\u094d\u092f\u0935\u093e\u0926, \u092c\u0939\u0941\u0924 \u092c\u0922\u093c\u093f\u092f\u093e!", "happy"),
        ("\u092e\u0947\u0930\u093e \u0911\u0930\u094d\u0921\u0930 \u0915\u092c \u0906\u090f\u0917\u093e? \u092c\u0939\u0941\u0924 \u0926\u0947\u0930 \u0939\u094b \u0917\u0908\u0964", "angry"),
    ],
    "bn-IN": [
        ("\u09a8\u09ae\u09b8\u09cd\u0995\u09be\u09b0, \u0986\u09aa\u09a8\u09bf \u0995\u09c7\u09ae\u09a8 \u0986\u099b\u09c7\u09a8?", "neutral"),
        ("\u0985\u09a8\u09c7\u0995 \u09ad\u09be\u09b2\u09cb \u0996\u09ac\u09b0, \u0986\u09ae\u09bf \u0996\u09c1\u09ac \u0996\u09c1\u09b6\u09bf!", "happy"),
        ("\u098f\u099f\u09be \u09ae\u09cb\u099f\u09c7\u0993 \u09a0\u09bf\u0995 \u09a8\u09be, \u0986\u09ae\u09bf \u09b0\u09be\u0997 \u0995\u09b0\u099b\u09bf\u0964", "angry"),
        ("\u0986\u099c \u0986\u09ae\u09be\u09b0 \u09ae\u09a8 \u09ad\u09be\u09b2\u09cb \u09a8\u09c7\u0987\u0964", "sad"),
        ("\u0986\u09b0\u09c7, \u098f\u099f\u09be \u0986\u09ae\u09bf \u099c\u09be\u09a8\u09a4\u09be\u09ae\u0987 \u09a8\u09be!", "surprised"),
        ("\u0986\u09ae\u09bf \u099a\u09bf\u09a8\u09cd\u09a4\u09bf\u09a4 \u0986\u099b\u09bf \u09aa\u09b0\u09c0\u0995\u09cd\u09b7\u09be \u09a8\u09bf\u09af\u09bc\u09c7\u0964", "fearful"),
    ],
    "ta-IN": [
        ("\u0bb5\u0ba3\u0b95\u0bcd\u0b95\u0bae\u0bcd, \u0b8e\u0baa\u0bcd\u0baa\u0b9f\u0bbf \u0b87\u0bb0\u0bc1\u0b95\u0bcd\u0b95\u0bbf\u0bb1\u0bc0\u0bb0\u0bcd\u0b95\u0bb3\u0bcd?", "neutral"),
        ("\u0bae\u0bbf\u0b95\u0bb5\u0bc1\u0bae\u0bcd \u0bae\u0b95\u0bbf\u0bb4\u0bcd\u0b9a\u0bcd\u0b9a\u0bbf, \u0ba8\u0ba9\u0bcd\u0bb1\u0bbf!", "happy"),
        ("\u0b87\u0ba4\u0bc1 \u0b9a\u0bb0\u0bbf\u0baf\u0bb2\u0bcd\u0bb2, \u0b8e\u0ba9\u0b95\u0bcd\u0b95\u0bc1 \u0b95\u0bcb\u0baa\u0bae\u0bbe \u0b87\u0bb0\u0bc1\u0b95\u0bcd\u0b95\u0bc1\u0964", "angry"),
        ("\u0b87\u0ba9\u0bcd\u0bb1\u0bc1 \u0b8e\u0ba9\u0b95\u0bcd\u0b95\u0bc1 \u0bb5\u0bb0\u0bc1\u0ba4\u0bcd\u0ba4\u0bae\u0bbe \u0b87\u0bb0\u0bc1\u0b95\u0bcd\u0b95\u0bc1\u0964", "sad"),
        ("\u0b86\u0bb9\u0bbe, \u0b87\u0ba4\u0bc1 \u0b8e\u0ba9\u0b95\u0bcd\u0b95\u0bc1 \u0ba4\u0bc6\u0bb0\u0bbf\u0baf\u0bbe\u0ba4\u0bc1!", "surprised"),
    ],
    "te-IN": [
        ("\u0c28\u0c2e\u0c38\u0c4d\u0c15\u0c3e\u0c30\u0c02, \u0c2e\u0c40\u0c30\u0c41 \u0c0e\u0c32\u0c3e \u0c09\u0c28\u0c4d\u0c28\u0c3e\u0c30\u0c41?", "neutral"),
        ("\u0c1a\u0c3e\u0c32\u0c3e \u0c38\u0c02\u0c24\u0c4b\u0c37\u0c02\u0c17\u0c3e \u0c09\u0c02\u0c26\u0c3f!", "happy"),
        ("\u0c07\u0c26\u0c3f \u0c38\u0c30\u0c3f\u0c15\u0c3e\u0c26\u0c41, \u0c28\u0c3e\u0c15\u0c41 \u0c15\u0c4b\u0c2a\u0c02 \u0c35\u0c38\u0c4d\u0c24\u0c41\u0c02\u0c26\u0c3f\u0964", "angry"),
        ("\u0c08\u0c30\u0c4b\u0c1c\u0c41 \u0c28\u0c3e\u0c15\u0c41 \u0c2c\u0c3e\u0c27\u0c17\u0c3e \u0c09\u0c02\u0c26\u0c3f\u0964", "sad"),
    ],
    "kn-IN": [
        ("\u0ca8\u0cae\u0cb8\u0ccd\u0c95\u0cbe\u0cb0, \u0cb9\u0cc7\u0c97\u0cbf\u0ca6\u0ccd\u0ca6\u0cc0\u0cb0\u0cbe?", "neutral"),
        ("\u0ca4\u0cc1\u0c82\u0cac\u0cbe \u0c96\u0cc1\u0cb7\u0cbf\u0caf\u0cbe\u0c97\u0cbf\u0ca6\u0cc6!", "happy"),
        ("\u0c87\u0ca6\u0cc1 \u0cb8\u0cb0\u0cbf\u0caf\u0cb2\u0ccd\u0cb2, \u0ca8\u0ca8\u0c97\u0cc6 \u0c95\u0ccb\u0caa \u0cac\u0cb0\u0cc1\u0ca4\u0ccd\u0ca4\u0cbf\u0ca6\u0cc6\u0964", "angry"),
    ],
    "ml-IN": [
        ("\u0d28\u0d2e\u0d38\u0d4d\u0d15\u0d3e\u0d30\u0d02, \u0d38\u0d41\u0d16\u0d2e\u0d3e\u0d23\u0d4b?", "neutral"),
        ("\u0d28\u0d32\u0d4d\u0d32 \u0d35\u0d3e\u0d7c\u0d24\u0d4d\u0d24, \u0d1e\u0d3e\u0d28\u0d4d\u200d \u0d38\u0d28\u0d4d\u0d24\u0d4b\u0d37\u0d3f\u0d1a\u0d4d\u0d1a\u0d41!", "happy"),
        ("\u0d07\u0d24\u0d4d \u0d36\u0d30\u0d3f\u0d2f\u0d32\u0d4d\u0d32, \u0d0e\u0d28\u0d3f\u0d15\u0d4d\u0d15\u0d4d \u0d26\u0d47\u0d37\u0d4d\u0d2f\u0d02 \u0d35\u0d30\u0d41\u0d28\u0d4d\u0d28\u0d41\u0964", "angry"),
    ],
    "mr-IN": [
        ("\u0928\u092e\u0938\u094d\u0915\u093e\u0930, \u0915\u0938\u0947 \u0906\u0939\u093e\u0924?", "neutral"),
        ("\u0916\u0942\u092a \u091b\u093e\u0928 \u0935\u093e\u091f\u0932\u0902, \u092e\u0940 \u0916\u0942\u092a \u0906\u0928\u0902\u0926\u0940 \u0906\u0939\u0947!", "happy"),
        ("\u0939\u0947 \u092c\u0930\u094b\u092c\u0930 \u0928\u093e\u0939\u0940, \u092e\u0932\u093e \u0930\u093e\u0917 \u0906\u0932\u093e \u0906\u0939\u0947\u0964", "angry"),
    ],
    "gu-IN": [
        ("\u0aa8\u0aae\u0ab8\u0acd\u0aa4\u0ac7, \u0a95\u0ac7\u0aae \u0a9b\u0acb?", "neutral"),
        ("\u0aac\u0ab9\u0ac1 \u0ab8\u0abe\u0ab0\u0ac1\u0a82, \u0ab9\u0ac1\u0a82 \u0a96\u0ac2\u0aac \u0a96\u0ac1\u0ab6 \u0a9b\u0ac1\u0a82!", "happy"),
    ],
    "pa-IN": [
        ("\u0a38\u0a24 \u0a38\u0a4d\u0a30\u0a40 \u0a05\u0a15\u0a3e\u0a32, \u0a15\u0a3f\u0a35\u0a47\u0a02 \u0a39\u0a4b?", "neutral"),
        ("\u0a2c\u0a39\u0a41\u0a24 \u0a35\u0a27\u0a40\u0a06, \u0a2e\u0a48\u0a02 \u0a2c\u0a39\u0a41\u0a24 \u0a16\u0a41\u0a36 \u0a39\u0a3e\u0a02!", "happy"),
    ],
    # Code-mixed variants
    "hi-EN": [
        ("bhai mujhe ek coffee chahiye, large wala please", "neutral"),
        ("yaar ye movie bahut amazing thi, I loved it!", "happy"),
        ("ye kya bakwas hai, I'm so frustrated right now", "angry"),
        ("aaj mood bahut down hai, feeling very low", "sad"),
        ("OMG seriously? mujhe toh pata hi nahi tha!", "surprised"),
        ("\u092e\u0941\u091d\u0947 tomorrow ka weather \u092c\u0924\u093e\u0913 please", "neutral"),
        ("kya scene hai, office mein meeting hai but I don't want to go", "neutral"),
        ("thanks yaar, you're the best, \u092c\u0939\u0941\u0924 \u092c\u0922\u093c\u093f\u092f\u093e", "happy"),
    ],
    "bn-EN": [
        ("ami actually office theke late return korbo today", "neutral"),
        ("eta osadharon news, I'm so happy!", "happy"),
        ("ki bolcho, eta to impossible!", "surprised"),
    ],
    "ta-EN": [
        ("naan tomorrow office ku late ah varuvein, meeting irukku", "neutral"),
        ("super ah irukku, I really enjoyed it!", "happy"),
        ("enna da ithu, this is not fair at all", "angry"),
    ],
}

# Assistant responses for multi-turn conversations
ASSISTANT_RESPONSES = {
    "en-US": ["Sure, I can help with that.", "That sounds great!", "I understand how you feel."],
    "en-IN": ["Sure sure, I'll help you.", "That's wonderful!", "I understand, no worries."],
    "hi-IN": ["\u091c\u0940 \u0939\u093e\u0901, \u092e\u0948\u0902 \u092e\u0926\u0926 \u0915\u0930\u0924\u093e \u0939\u0942\u0901\u0964", "\u092c\u0939\u0941\u0924 \u0905\u091a\u094d\u091b\u093e!", "\u092e\u0948\u0902 \u0938\u092e\u091d\u0924\u093e \u0939\u0942\u0901\u0964"],
    "bn-IN": ["\u09b9\u09cd\u09af\u09be\u0981, \u0986\u09ae\u09bf \u09b8\u09be\u09b9\u09be\u09af\u09cd\u09af \u0995\u09b0\u09ac\u09cb\u0964", "\u09a6\u09be\u09b0\u09c1\u09a3!", "\u0986\u09ae\u09bf \u09ac\u09c1\u099d\u09a4\u09c7 \u09aa\u09be\u09b0\u099b\u09bf\u0964"],
    "ta-IN": ["\u0b86\u0bae\u0bbe\u0bae\u0bcd, \u0ba8\u0bbe\u0ba9\u0bcd \u0b89\u0ba4\u0bb5\u0bc1\u0b95\u0bbf\u0bb1\u0bc7\u0ba9\u0bcd.", "\u0bae\u0bbf\u0b95 \u0ba8\u0ba9\u0bcd\u0bb1\u0bbf!", "\u0ba8\u0bbe\u0ba9\u0bcd \u0baa\u0bc1\u0bb0\u0bbf\u0ba8\u0bcd\u0ba4\u0bc1\u0b95\u0bca\u0bb3\u0bcd\u0b95\u0bbf\u0bb1\u0bc7\u0ba9\u0bcd."],
    "te-IN": ["\u0c05\u0c35\u0c41\u0c28\u0c41, \u0c28\u0c47\u0c28\u0c41 \u0c38\u0c39\u0c3e\u0c2f\u0c02 \u0c1a\u0c47\u0c38\u0c4d\u0c24\u0c3e\u0c28\u0c41.", "\u0c1a\u0c3e\u0c32\u0c3e \u0c2c\u0c3e\u0c17\u0c41\u0c02\u0c26\u0c3f!", "\u0c28\u0c3e\u0c15\u0c41 \u0c05\u0c30\u0c4d\u0c25\u0c2e\u0c48\u0c02\u0c26\u0c3f."],
    "kn-IN": ["\u0cb9\u0ccc\u0ca6\u0cc1, \u0ca8\u0cbe\u0ca8\u0cc1 \u0cb8\u0cb9\u0cbe\u0caf \u0cae\u0cbe\u0ca1\u0cc1\u0ca4\u0ccd\u0ca4\u0cc7\u0ca8\u0cc6.", "\u0ca4\u0cc1\u0c82\u0cac\u0cbe \u0c9a\u0cc6\u0ca8\u0ccd\u0ca8\u0cbe\u0c97\u0cbf\u0ca6\u0cc6!"],
    "ml-IN": ["\u0d36\u0d30\u0d3f, \u0d1e\u0d3e\u0d28\u0d4d\u200d \u0d38\u0d39\u0d3e\u0d2f\u0d3f\u0d15\u0d4d\u0d15\u0d3e\u0d02.", "\u0d28\u0d32\u0d4d\u0d32\u0d24\u0d4d!"],
    "mr-IN": ["\u0939\u094b, \u092e\u0940 \u092e\u0926\u0924 \u0915\u0930\u0924\u094b.", "\u091b\u093e\u0928!"],
    "gu-IN": ["\u0ab9\u0abe, \u0ab9\u0ac1\u0a82 \u0aae\u0aa6\u0aa6 \u0a95\u0ab0\u0ac0\u0ab6.", "\u0aac\u0ab9\u0ac1 \u0ab8\u0abe\u0ab0\u0ac1\u0a82!"],
    "pa-IN": ["\u0a39\u0a3e\u0a02 \u0a1c\u0a40, \u0a2e\u0a48\u0a02 \u0a2e\u0a26\u0a26 \u0a15\u0a30\u0a3e\u0a02\u0a17\u0a3e.", "\u0a2c\u0a39\u0a41\u0a24 \u0a35\u0a27\u0a40\u0a06!"],
    "hi-EN": ["haan sure, main help karta hoon", "awesome yaar!", "samajh sakta hoon"],
    "bn-EN": ["haan, ami help korbo", "darun!", "ami bujhte parchi"],
    "ta-EN": ["sari, naan help panren", "super!", "naan purinjukitren"],
}


def create_conversation(lang: str, num_turns: int = 3) -> tuple[list[dict], str, str]:
    """Create a multi-turn conversation.

    Returns (messages, language, emotion_of_last_utterance).
    """
    utterances = SAMPLE_UTTERANCES.get(lang, SAMPLE_UTTERANCES["en-US"])
    responses = ASSISTANT_RESPONSES.get(lang, ASSISTANT_RESPONSES["en-US"])

    messages = []
    last_emotion = "neutral"

    for i in range(num_turns):
        text, emotion = random.choice(utterances)
        messages.append({"role": "user", "content": text})
        last_emotion = emotion

        if i < num_turns - 1:
            messages.append({"role": "assistant", "content": random.choice(responses)})

    return messages, lang, last_emotion


def generate_dataset(
    output_path: str,
    num_examples: int = 5000,
    tokenizer_name: str = "Qwen/Qwen2.5-0.5B-Instruct",
    max_seq_length: int = 128,
) -> dict[str, int]:
    """Generate a full synthetic training dataset.

    Args:
        output_path: Output JSONL file.
        num_examples: Approximate number of examples.
        tokenizer_name: Tokenizer to use.
        max_seq_length: Max token sequence length.

    Returns:
        Stats dict.
    """
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(tokenizer_name, truncation_side="left")

    languages = list(SAMPLE_UTTERANCES.keys())
    examples = []
    stats = {"eou_pos": 0, "eou_neg": 0, "lid": 0, "emotion": 0, "total": 0}

    examples_per_lang = num_examples // len(languages)

    for lang in languages:
        for _ in range(examples_per_lang):
            num_turns = random.choice([1, 2, 3])
            messages, language, emotion = create_conversation(lang, num_turns)

            lid_label = LANGUAGE_TAG_TO_IDX.get(language, -1)
            emotion_label = EMOTION_TAG_TO_IDX.get(emotion, -1)

            # Positive EOU example
            text = format_messages(messages)
            tokens = tokenizer(
                text, add_special_tokens=False, max_length=max_seq_length,
                truncation=True, padding="max_length", return_tensors=None,
            )
            examples.append({
                "input_ids": tokens["input_ids"],
                "attention_mask": tokens["attention_mask"],
                "eou_label": 1,
                "lid_label": lid_label,
                "emotion_label": emotion_label,
                "task_mask": [1, 1 if lid_label >= 0 else 0, 1 if emotion_label >= 0 else 0],
            })
            stats["eou_pos"] += 1
            if lid_label >= 0:
                stats["lid"] += 1
            if emotion_label >= 0:
                stats["emotion"] += 1

            # Negative EOU example (truncated)
            ratio = random.choice([0.3, 0.5, 0.7])
            neg_text = create_eou_negative(messages, ratio)
            neg_tokens = tokenizer(
                neg_text, add_special_tokens=False, max_length=max_seq_length,
                truncation=True, padding="max_length", return_tensors=None,
            )
            examples.append({
                "input_ids": neg_tokens["input_ids"],
                "attention_mask": neg_tokens["attention_mask"],
                "eou_label": 0,
                "lid_label": lid_label,
                "emotion_label": -1,  # Emotion less reliable in truncated text
                "task_mask": [1, 1 if lid_label >= 0 else 0, 0],
            })
            stats["eou_neg"] += 1
            if lid_label >= 0:
                stats["lid"] += 1

    random.shuffle(examples)
    stats["total"] = len(examples)

    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w") as f:
        for ex in examples:
            f.write(json.dumps(ex) + "\n")

    return stats


def main():
    import argparse

    parser = argparse.ArgumentParser(description="Generate synthetic LSD training data")
    parser.add_argument("--output-train", default="generated_train.jsonl")
    parser.add_argument("--output-eval", default="generated_eval.jsonl")
    parser.add_argument("--train-size", type=int, default=5000)
    parser.add_argument("--eval-size", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    random.seed(args.seed)

    print("Generating training data...")
    train_stats = generate_dataset(args.output_train, args.train_size)
    print(f"Training: {json.dumps(train_stats, indent=2)}")

    print("\nGenerating eval data...")
    random.seed(args.seed + 1)
    eval_stats = generate_dataset(args.output_eval, args.eval_size)
    print(f"Eval: {json.dumps(eval_stats, indent=2)}")


if __name__ == "__main__":
    main()
