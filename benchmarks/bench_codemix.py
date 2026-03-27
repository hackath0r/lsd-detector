"""Code-mixing specific benchmarks for LSD-Detector.

Tests accuracy when conversations switch languages mid-turn
or contain Hinglish/Banglish/Tanglish code-mixed text.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent.parent))

from livekit.plugins.lsd_detector.base import format_chat_ctx
from livekit.plugins.lsd_detector.models import LANGUAGE_TAGS


def _softmax(x):
    e = np.exp(x - np.max(x))
    return e / e.sum()


# Curated code-mixed test cases
CODEMIX_TEST_CASES = [
    # Hinglish
    {
        "messages": [{"role": "user", "content": "bhai mujhe ek coffee chahiye, large wala please"}],
        "expected_lang": "hi-EN",
        "description": "Hinglish: romanized Hindi + English",
    },
    {
        "messages": [{"role": "user", "content": "yaar ye meeting bahut boring thi, I couldn't focus at all"}],
        "expected_lang": "hi-EN",
        "description": "Hinglish: mixed sentence",
    },
    {
        "messages": [{"role": "user", "content": "\u092e\u0941\u091d\u0947 tomorrow ka weather \u092c\u0924\u093e\u0913"}],
        "expected_lang": "hi-EN",
        "description": "Hinglish: Devanagari + English words",
    },
    # Banglish
    {
        "messages": [{"role": "user", "content": "ami actually office theke late return korbo today"}],
        "expected_lang": "bn-EN",
        "description": "Banglish: romanized Bengali + English",
    },
    # Tanglish
    {
        "messages": [{"role": "user", "content": "naan tomorrow office ku late ah varuvein, meeting irukku"}],
        "expected_lang": "ta-EN",
        "description": "Tanglish: romanized Tamil + English",
    },
    # Pure Hindi (should NOT be classified as code-mixed)
    {
        "messages": [{"role": "user", "content": "\u0928\u092e\u0938\u094d\u0924\u0947, \u0906\u091c \u0915\u093e \u092e\u094c\u0938\u092e \u0915\u0948\u0938\u093e \u0939\u0948"}],
        "expected_lang": "hi-IN",
        "description": "Pure Hindi: native script only",
    },
    # Pure English
    {
        "messages": [{"role": "user", "content": "Hello, how is the weather today?"}],
        "expected_lang": "en-US",
        "description": "Pure English",
    },
    # Language switch mid-conversation
    {
        "messages": [
            {"role": "user", "content": "Hi, I need help with my order"},
            {"role": "assistant", "content": "Sure, how can I help?"},
            {"role": "user", "content": "\u0939\u093e\u0901, \u092e\u0947\u0930\u093e order cancel \u0915\u0930\u0928\u093e \u0939\u0948"},
        ],
        "expected_lang": "hi-EN",
        "description": "Language switch: English → Hinglish",
    },
    # Pure Tamil
    {
        "messages": [{"role": "user", "content": "\u0bb5\u0ba3\u0b95\u0bcd\u0b95\u0bae\u0bcd, \u0b8e\u0baa\u0bcd\u0baa\u0b9f\u0bbf \u0b87\u0bb0\u0bc1\u0b95\u0bcd\u0b95\u0bbf\u0bb1\u0bc0\u0bb0\u0bcd\u0b95\u0bb3\u0bcd"}],
        "expected_lang": "ta-IN",
        "description": "Pure Tamil: native script",
    },
]


def run_codemix_benchmark(model_path: str) -> dict:
    """Run code-mixing benchmark on curated test cases.

    Args:
        model_path: Path to ONNX model.

    Returns:
        Benchmark results with per-case accuracy.
    """
    import onnxruntime as ort
    from transformers import AutoTokenizer

    from livekit.plugins.lsd_detector.models import HG_MODEL, MAX_HISTORY_TOKENS

    session = ort.InferenceSession(model_path, providers=["CPUExecutionProvider"])

    # Try loading tokenizer from model dir first, then from HF
    model_dir = str(Path(model_path).parent)
    try:
        tokenizer = AutoTokenizer.from_pretrained(model_dir, truncation_side="left")
    except Exception:
        tokenizer = AutoTokenizer.from_pretrained(
            HG_MODEL, revision="v0.1.0-indic", truncation_side="left"
        )

    results = []
    correct = 0

    for case in CODEMIX_TEST_CASES:
        text = format_chat_ctx(case["messages"], normalize=True)
        inputs = tokenizer(
            text,
            add_special_tokens=False,
            return_tensors="np",
            max_length=MAX_HISTORY_TOKENS,
            truncation=True,
            padding="max_length",
        )
        input_ids = inputs["input_ids"].astype(np.int64)

        outputs = session.run(None, {"input_ids": input_ids})
        lid_logits = outputs[1].flatten()
        lid_probs = _softmax(lid_logits)
        predicted_idx = int(np.argmax(lid_probs))
        predicted_lang = LANGUAGE_TAGS[predicted_idx]
        confidence = float(lid_probs[predicted_idx])

        is_correct = predicted_lang == case["expected_lang"]
        if is_correct:
            correct += 1

        results.append({
            "description": case["description"],
            "expected": case["expected_lang"],
            "predicted": predicted_lang,
            "confidence": round(confidence, 4),
            "correct": is_correct,
        })

    accuracy = correct / len(CODEMIX_TEST_CASES) if CODEMIX_TEST_CASES else 0

    return {
        "overall_accuracy": accuracy,
        "correct": correct,
        "total": len(CODEMIX_TEST_CASES),
        "cases": results,
    }


def run_codemix_dataset_benchmark(
    model_path: str,
    eval_data_path: str,
) -> dict:
    """Run benchmark on a code-mixed evaluation dataset.

    Args:
        model_path: Path to ONNX model.
        eval_data_path: Path to evaluation JSONL.

    Returns:
        Metrics focused on code-mixed examples.
    """
    import onnxruntime as ort
    from sklearn.metrics import accuracy_score, f1_score

    session = ort.InferenceSession(model_path, providers=["CPUExecutionProvider"])

    codemix_preds = []
    codemix_labels = []
    codemix_tags = set(t for t in LANGUAGE_TAGS if "-EN" in t)
    codemix_indices = set(i for i, t in enumerate(LANGUAGE_TAGS) if "-EN" in t)

    with open(eval_data_path) as f:
        for line in f:
            ex = json.loads(line.strip())
            lid_label = ex.get("lid_label", -1)
            if lid_label < 0:
                continue

            input_ids = np.array([ex["input_ids"]], dtype=np.int64)
            outputs = session.run(None, {"input_ids": input_ids})
            lid_pred = int(np.argmax(outputs[1].flatten()))

            # Only include code-mixed examples
            if lid_label in codemix_indices:
                codemix_preds.append(lid_pred)
                codemix_labels.append(lid_label)

    if not codemix_labels:
        return {"error": "No code-mixed examples in eval data"}

    preds = np.array(codemix_preds)
    labels = np.array(codemix_labels)

    # Is it at least identified as code-mixed (any -EN tag)?
    codemix_detected = np.array([p in codemix_indices for p in preds])

    return {
        "exact_accuracy": float(accuracy_score(labels, preds)),
        "codemix_detection_rate": float(codemix_detected.mean()),
        "macro_f1": float(f1_score(labels, preds, average="macro", zero_division=0)),
        "n_samples": len(labels),
    }


def print_report(results: dict) -> None:
    """Print formatted code-mix benchmark report."""
    print("=" * 70)
    print("LSD-Detector Code-Mix Benchmark Report")
    print("=" * 70)

    print(f"\nOverall accuracy: {results['overall_accuracy']:.1%} "
          f"({results['correct']}/{results['total']})")

    print(f"\n{'Description':<45} {'Expected':<10} {'Predicted':<10} {'Conf':>6} {'':>4}")
    print("-" * 78)
    for case in results["cases"]:
        mark = "OK" if case["correct"] else "FAIL"
        print(f"{case['description']:<45} {case['expected']:<10} "
              f"{case['predicted']:<10} {case['confidence']:>6.2%} {mark:>4}")


def main():
    parser = argparse.ArgumentParser(description="Code-mixing benchmark")
    parser.add_argument("--model", required=True, help="Path to ONNX model")
    parser.add_argument("--eval-data", default=None, help="Optional eval dataset")
    parser.add_argument("--output", default=None, help="Save results to JSON")
    args = parser.parse_args()

    # Curated test cases
    results = run_codemix_benchmark(args.model)
    print_report(results)

    # Dataset benchmark
    if args.eval_data:
        print("\n--- Dataset Benchmark ---")
        ds_results = run_codemix_dataset_benchmark(args.model, args.eval_data)
        for k, v in ds_results.items():
            print(f"  {k}: {v}")
        results["dataset_benchmark"] = ds_results

    if args.output:
        with open(args.output, "w") as f:
            json.dump(results, f, indent=2, ensure_ascii=False)
        print(f"\nResults saved to {args.output}")


if __name__ == "__main__":
    main()
