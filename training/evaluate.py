"""Evaluation script for LSD-Detector.

Computes per-task, per-language metrics for all three tasks.
"""

from __future__ import annotations

import argparse
import json
import logging
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    roc_auc_score,
)
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class EvalDataset(Dataset):
    def __init__(self, path: str):
        self.examples = []
        with open(path) as f:
            for line in f:
                line = line.strip()
                if line:
                    self.examples.append(json.loads(line))

    def __len__(self):
        return len(self.examples)

    def __getitem__(self, idx):
        ex = self.examples[idx]
        return {
            "input_ids": torch.tensor(ex["input_ids"], dtype=torch.long),
            "attention_mask": torch.tensor(ex["attention_mask"], dtype=torch.long),
            "eou_label": ex["eou_label"],
            "lid_label": ex["lid_label"],
            "emotion_label": ex["emotion_label"],
            "task_mask": ex["task_mask"],
        }


def evaluate(
    model_path: str,
    eval_data_path: str,
    batch_size: int = 64,
    device: str = "cpu",
) -> dict:
    """Run full evaluation and return metrics.

    Args:
        model_path: Path to saved model checkpoint.
        eval_data_path: Path to evaluation JSONL.
        batch_size: Batch size for evaluation.
        device: Device to run on.

    Returns:
        Dict with per-task metrics.
    """
    import sys
    sys.path.insert(0, str(Path(__file__).parent))

    from model.multitask_head import LSDMultiTaskModel

    # Load model
    logger.info(f"Loading model from {model_path}")
    model = torch.load(f"{model_path}/pytorch_model.bin", map_location=device)
    if not isinstance(model, LSDMultiTaskModel):
        # If it's a state dict, create model and load
        m = LSDMultiTaskModel()
        m.load_state_dict(model)
        model = m
    model.eval()
    model.to(device)

    # Load data
    dataset = EvalDataset(eval_data_path)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False)

    # Collect predictions
    all_eou_probs = []
    all_eou_labels = []
    all_lid_preds = []
    all_lid_labels = []
    all_emotion_preds = []
    all_emotion_labels = []
    all_lid_labels_for_eou = []  # Language of each EOU example (for per-lang EOU)

    from livekit.plugins.lsd_detector.models import LANGUAGE_TAGS, EMOTION_TAGS

    with torch.no_grad():
        for batch in tqdm(loader, desc="Evaluating"):
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)

            outputs = model(input_ids=input_ids, attention_mask=attention_mask)

            eou_probs = torch.sigmoid(outputs["eou_logit"]).cpu().numpy().flatten()
            lid_preds = outputs["lid_logits"].cpu().numpy().argmax(axis=-1)
            emotion_preds = outputs["emotion_logits"].cpu().numpy().argmax(axis=-1)

            for i in range(len(batch["eou_label"])):
                eou_label = batch["eou_label"][i]
                lid_label = batch["lid_label"][i]
                emotion_label = batch["emotion_label"][i]
                task_mask = batch["task_mask"][i]

                if task_mask[0] > 0 and eou_label >= 0:
                    all_eou_probs.append(eou_probs[i])
                    all_eou_labels.append(eou_label)
                    all_lid_labels_for_eou.append(lid_label)

                if task_mask[1] > 0 and lid_label >= 0:
                    all_lid_preds.append(lid_preds[i])
                    all_lid_labels.append(lid_label)

                if task_mask[2] > 0 and emotion_label >= 0:
                    all_emotion_preds.append(emotion_preds[i])
                    all_emotion_labels.append(emotion_label)

    results = {}

    # EOU metrics
    if all_eou_labels:
        eou_probs = np.array(all_eou_probs)
        eou_labels = np.array(all_eou_labels)
        eou_preds = (eou_probs > 0.5).astype(int)

        results["eou"] = {
            "accuracy": float(accuracy_score(eou_labels, eou_preds)),
            "f1": float(f1_score(eou_labels, eou_preds)),
            "auc_roc": float(roc_auc_score(eou_labels, eou_probs)),
            "tpr": float((eou_preds[eou_labels == 1] == 1).mean()) if (eou_labels == 1).any() else 0,
            "tnr": float((eou_preds[eou_labels == 0] == 0).mean()) if (eou_labels == 0).any() else 0,
            "n_samples": len(eou_labels),
        }

        # Per-language EOU metrics
        lid_for_eou = np.array(all_lid_labels_for_eou)
        per_lang_eou = {}
        for lid_idx in np.unique(lid_for_eou):
            if lid_idx < 0:
                continue
            mask = lid_for_eou == lid_idx
            lang_tag = LANGUAGE_TAGS[lid_idx] if lid_idx < len(LANGUAGE_TAGS) else "unknown"
            lang_labels = eou_labels[mask]
            lang_preds = eou_preds[mask]
            per_lang_eou[lang_tag] = {
                "accuracy": float(accuracy_score(lang_labels, lang_preds)),
                "tpr": float((lang_preds[lang_labels == 1] == 1).mean()) if (lang_labels == 1).any() else 0,
                "tnr": float((lang_preds[lang_labels == 0] == 0).mean()) if (lang_labels == 0).any() else 0,
                "n_samples": int(mask.sum()),
            }
        results["eou"]["per_language"] = per_lang_eou

    # LID metrics
    if all_lid_labels:
        lid_preds_arr = np.array(all_lid_preds)
        lid_labels_arr = np.array(all_lid_labels)

        results["lid"] = {
            "accuracy": float(accuracy_score(lid_labels_arr, lid_preds_arr)),
            "macro_f1": float(f1_score(lid_labels_arr, lid_preds_arr, average="macro", zero_division=0)),
            "weighted_f1": float(f1_score(lid_labels_arr, lid_preds_arr, average="weighted", zero_division=0)),
            "n_samples": len(lid_labels_arr),
        }

        # Per-language LID metrics
        per_lang_lid = {}
        for lid_idx in np.unique(lid_labels_arr):
            if lid_idx < 0 or lid_idx >= len(LANGUAGE_TAGS):
                continue
            lang_tag = LANGUAGE_TAGS[lid_idx]
            mask = lid_labels_arr == lid_idx
            per_lang_lid[lang_tag] = {
                "accuracy": float((lid_preds_arr[mask] == lid_idx).mean()),
                "n_samples": int(mask.sum()),
            }
        results["lid"]["per_language"] = per_lang_lid

        # Confusion matrix
        results["lid"]["confusion_matrix"] = confusion_matrix(
            lid_labels_arr, lid_preds_arr
        ).tolist()

    # Emotion metrics
    if all_emotion_labels:
        emo_preds_arr = np.array(all_emotion_preds)
        emo_labels_arr = np.array(all_emotion_labels)

        results["emotion"] = {
            "accuracy": float(accuracy_score(emo_labels_arr, emo_preds_arr)),
            "macro_f1": float(f1_score(emo_labels_arr, emo_preds_arr, average="macro", zero_division=0)),
            "weighted_f1": float(f1_score(emo_labels_arr, emo_preds_arr, average="weighted", zero_division=0)),
            "n_samples": len(emo_labels_arr),
        }

        # Per-emotion metrics
        per_emotion = {}
        for emo_idx in np.unique(emo_labels_arr):
            if emo_idx < 0 or emo_idx >= len(EMOTION_TAGS):
                continue
            emo_tag = EMOTION_TAGS[emo_idx]
            mask = emo_labels_arr == emo_idx
            per_emotion[emo_tag] = {
                "accuracy": float((emo_preds_arr[mask] == emo_idx).mean()),
                "n_samples": int(mask.sum()),
            }
        results["emotion"]["per_emotion"] = per_emotion

    return results


def main():
    parser = argparse.ArgumentParser(description="Evaluate LSD-Detector")
    parser.add_argument("--model", required=True, help="Path to model checkpoint")
    parser.add_argument("--eval-data", required=True, help="Evaluation JSONL file")
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--output", default=None, help="Save results to JSON file")
    args = parser.parse_args()

    results = evaluate(args.model, args.eval_data, args.batch_size)

    print(json.dumps(results, indent=2))

    if args.output:
        with open(args.output, "w") as f:
            json.dump(results, f, indent=2)
        logger.info(f"Results saved to {args.output}")


if __name__ == "__main__":
    main()
