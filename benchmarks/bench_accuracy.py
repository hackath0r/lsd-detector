"""Accuracy benchmarking for LSD-Detector.

Evaluates EOU, LID, and Emotion accuracy per-language on ONNX model.
Generates comprehensive reports with confusion matrices and threshold analysis.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from livekit.plugins.lsd_detector.models import EMOTION_TAGS, LANGUAGE_TAGS


def _softmax(x: np.ndarray) -> np.ndarray:
    e = np.exp(x - np.max(x, axis=-1, keepdims=True))
    return e / e.sum(axis=-1, keepdims=True)


def evaluate_onnx(
    model_path: str,
    eval_data_path: str,
) -> dict:
    """Evaluate ONNX model on eval dataset.

    Args:
        model_path: Path to ONNX model.
        eval_data_path: Path to evaluation JSONL (pre-tokenized).

    Returns:
        Comprehensive metrics dict.
    """
    import onnxruntime as ort
    from sklearn.metrics import (
        accuracy_score,
        classification_report,
        confusion_matrix,
        f1_score,
        precision_recall_curve,
        roc_auc_score,
    )

    session = ort.InferenceSession(model_path, providers=["CPUExecutionProvider"])

    # Load eval data
    examples = []
    with open(eval_data_path) as f:
        for line in f:
            line = line.strip()
            if line:
                examples.append(json.loads(line))

    # Collect predictions
    eou_probs, eou_labels = [], []
    lid_preds, lid_labels = [], []
    emo_preds, emo_labels = [], []
    lid_labels_for_eou = []

    for ex in examples:
        input_ids = np.array([ex["input_ids"]], dtype=np.int64)
        outputs = session.run(None, {"input_ids": input_ids})

        eou_prob = float(outputs[0].flatten()[0])
        lid_logit = outputs[1].flatten()
        emo_logit = outputs[2].flatten()

        lid_pred = int(np.argmax(lid_logit))
        emo_pred = int(np.argmax(emo_logit))

        task_mask = ex.get("task_mask", [0, 0, 0])

        if task_mask[0] and ex.get("eou_label", -1) >= 0:
            eou_probs.append(eou_prob)
            eou_labels.append(ex["eou_label"])
            lid_labels_for_eou.append(ex.get("lid_label", -1))

        if task_mask[1] and ex.get("lid_label", -1) >= 0:
            lid_preds.append(lid_pred)
            lid_labels.append(ex["lid_label"])

        if task_mask[2] and ex.get("emotion_label", -1) >= 0:
            emo_preds.append(emo_pred)
            emo_labels.append(ex["emotion_label"])

    results = {}

    # === EOU Metrics ===
    if eou_labels:
        eou_probs_arr = np.array(eou_probs)
        eou_labels_arr = np.array(eou_labels)

        # Find optimal threshold
        thresholds = np.arange(0.1, 0.95, 0.05)
        best_f1, best_thresh = 0, 0.5
        for t in thresholds:
            preds = (eou_probs_arr > t).astype(int)
            f1 = f1_score(eou_labels_arr, preds)
            if f1 > best_f1:
                best_f1 = f1
                best_thresh = t

        eou_preds = (eou_probs_arr > best_thresh).astype(int)

        results["eou"] = {
            "best_threshold": float(best_thresh),
            "accuracy": float(accuracy_score(eou_labels_arr, eou_preds)),
            "f1": float(best_f1),
            "auc_roc": float(roc_auc_score(eou_labels_arr, eou_probs_arr)),
            "tpr": float((eou_preds[eou_labels_arr == 1] == 1).mean()) if (eou_labels_arr == 1).any() else 0,
            "tnr": float((eou_preds[eou_labels_arr == 0] == 0).mean()) if (eou_labels_arr == 0).any() else 0,
            "n_samples": len(eou_labels_arr),
        }

        # Per-language EOU
        lid_for_eou = np.array(lid_labels_for_eou)
        per_lang = {}
        for idx in np.unique(lid_for_eou):
            if idx < 0 or idx >= len(LANGUAGE_TAGS):
                continue
            mask = lid_for_eou == idx
            lang = LANGUAGE_TAGS[idx]
            l_labels = eou_labels_arr[mask]
            l_probs = eou_probs_arr[mask]

            # Find per-language optimal threshold
            best_lt, best_lf1 = best_thresh, 0
            for t in thresholds:
                p = (l_probs > t).astype(int)
                f = f1_score(l_labels, p, zero_division=0)
                if f > best_lf1:
                    best_lf1 = f
                    best_lt = t

            l_preds = (l_probs > best_lt).astype(int)
            per_lang[lang] = {
                "threshold": float(best_lt),
                "accuracy": float(accuracy_score(l_labels, l_preds)),
                "f1": float(best_lf1),
                "tpr": float((l_preds[l_labels == 1] == 1).mean()) if (l_labels == 1).any() else 0,
                "tnr": float((l_preds[l_labels == 0] == 0).mean()) if (l_labels == 0).any() else 0,
                "n_samples": int(mask.sum()),
            }
        results["eou"]["per_language"] = per_lang

    # === LID Metrics ===
    if lid_labels:
        lid_preds_arr = np.array(lid_preds)
        lid_labels_arr = np.array(lid_labels)

        results["lid"] = {
            "accuracy": float(accuracy_score(lid_labels_arr, lid_preds_arr)),
            "macro_f1": float(f1_score(lid_labels_arr, lid_preds_arr, average="macro", zero_division=0)),
            "weighted_f1": float(f1_score(lid_labels_arr, lid_preds_arr, average="weighted", zero_division=0)),
            "n_samples": len(lid_labels_arr),
        }

        # Per-language accuracy
        per_lang = {}
        for idx in np.unique(lid_labels_arr):
            if idx < 0 or idx >= len(LANGUAGE_TAGS):
                continue
            mask = lid_labels_arr == idx
            lang = LANGUAGE_TAGS[idx]
            per_lang[lang] = {
                "accuracy": float((lid_preds_arr[mask] == idx).mean()),
                "n_samples": int(mask.sum()),
                "most_confused_with": _most_confused(lid_preds_arr[mask], idx),
            }
        results["lid"]["per_language"] = per_lang

        # Confusion matrix
        cm = confusion_matrix(lid_labels_arr, lid_preds_arr)
        results["lid"]["confusion_matrix"] = cm.tolist()

    # === Emotion Metrics ===
    if emo_labels:
        emo_preds_arr = np.array(emo_preds)
        emo_labels_arr = np.array(emo_labels)

        results["emotion"] = {
            "accuracy": float(accuracy_score(emo_labels_arr, emo_preds_arr)),
            "macro_f1": float(f1_score(emo_labels_arr, emo_preds_arr, average="macro", zero_division=0)),
            "weighted_f1": float(f1_score(emo_labels_arr, emo_preds_arr, average="weighted", zero_division=0)),
            "n_samples": len(emo_labels_arr),
        }

        per_emo = {}
        for idx in np.unique(emo_labels_arr):
            if idx < 0 or idx >= len(EMOTION_TAGS):
                continue
            mask = emo_labels_arr == idx
            emo = EMOTION_TAGS[idx]
            per_emo[emo] = {
                "accuracy": float((emo_preds_arr[mask] == idx).mean()),
                "n_samples": int(mask.sum()),
            }
        results["emotion"]["per_emotion"] = per_emo

    return results


def _most_confused(preds: np.ndarray, true_idx: int) -> str | None:
    """Find which class this is most often confused with."""
    wrong = preds[preds != true_idx]
    if len(wrong) == 0:
        return None
    vals, counts = np.unique(wrong, return_counts=True)
    confused_idx = vals[np.argmax(counts)]
    if confused_idx < len(LANGUAGE_TAGS):
        return LANGUAGE_TAGS[int(confused_idx)]
    return str(confused_idx)


def print_report(results: dict) -> None:
    """Print a formatted benchmark report."""
    print("=" * 70)
    print("LSD-Detector Accuracy Benchmark Report")
    print("=" * 70)

    if "eou" in results:
        r = results["eou"]
        print(f"\n--- EOU Detection ---")
        print(f"  AUC-ROC: {r['auc_roc']:.4f}  |  F1: {r['f1']:.4f}  |  Threshold: {r['best_threshold']:.2f}")
        print(f"  TPR: {r['tpr']:.4f}  |  TNR: {r['tnr']:.4f}  |  Samples: {r['n_samples']}")

        if "per_language" in r:
            print(f"\n  Per-Language EOU:")
            print(f"  {'Language':<12} {'TPR':>8} {'TNR':>8} {'F1':>8} {'Thresh':>8} {'N':>6}")
            print(f"  {'-'*52}")
            for lang, m in sorted(r["per_language"].items()):
                status = "OK" if m["tpr"] > 0.98 and m["tnr"] > 0.85 else "!!"
                print(f"  {lang:<12} {m['tpr']:>8.4f} {m['tnr']:>8.4f} {m['f1']:>8.4f} {m['threshold']:>8.2f} {m['n_samples']:>6} {status}")

    if "lid" in results:
        r = results["lid"]
        print(f"\n--- Language Identification ---")
        print(f"  Accuracy: {r['accuracy']:.4f}  |  Macro F1: {r['macro_f1']:.4f}  |  Samples: {r['n_samples']}")

        if "per_language" in r:
            print(f"\n  Per-Language LID:")
            print(f"  {'Language':<12} {'Accuracy':>10} {'N':>6} {'Confused With':<15}")
            print(f"  {'-'*48}")
            for lang, m in sorted(r["per_language"].items()):
                confused = m.get("most_confused_with") or "-"
                print(f"  {lang:<12} {m['accuracy']:>10.4f} {m['n_samples']:>6} {confused:<15}")

    if "emotion" in results:
        r = results["emotion"]
        print(f"\n--- Emotion Detection ---")
        print(f"  Accuracy: {r['accuracy']:.4f}  |  Macro F1: {r['macro_f1']:.4f}  |  Samples: {r['n_samples']}")

        if "per_emotion" in r:
            print(f"\n  Per-Emotion:")
            for emo, m in sorted(r["per_emotion"].items()):
                print(f"  {emo:<12} accuracy={m['accuracy']:.4f}  n={m['n_samples']}")


def main():
    parser = argparse.ArgumentParser(description="Benchmark LSD-Detector accuracy")
    parser.add_argument("--model", required=True, help="Path to ONNX model")
    parser.add_argument("--eval-data", required=True, help="Evaluation JSONL file")
    parser.add_argument("--output", default=None, help="Save results to JSON")
    args = parser.parse_args()

    results = evaluate_onnx(args.model, args.eval_data)
    print_report(results)

    if args.output:
        with open(args.output, "w") as f:
            json.dump(results, f, indent=2)
        print(f"\nResults saved to {args.output}")


if __name__ == "__main__":
    main()
