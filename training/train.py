"""Main training script for LSD-Detector multi-task model.

Uses HuggingFace Trainer with LoRA adapters and 3 classification heads.
Supports uncertainty-weighted multi-task learning.

Usage:
    python train.py --config configs/multitask_lora.yaml --train-data data/merged_train.jsonl --eval-data data/merged_eval.jsonl
"""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

import numpy as np
import torch
import yaml
from torch.utils.data import Dataset
from transformers import (
    AutoTokenizer,
    Trainer,
    TrainingArguments,
)
from peft import get_peft_model

from model.multitask_head import LSDMultiTaskModel
from model.loss import MultiTaskLoss
from model.lora_config import get_lora_config

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class LSDDataset(Dataset):
    """Dataset for multi-task LSD training.

    Reads pre-tokenized JSONL files with fields:
    input_ids, attention_mask, eou_label, lid_label, emotion_label, task_mask
    """

    def __init__(self, path: str):
        self.examples = []
        with open(path) as f:
            for line in f:
                line = line.strip()
                if line:
                    self.examples.append(json.loads(line))
        logger.info(f"Loaded {len(self.examples)} examples from {path}")

    def __len__(self) -> int:
        return len(self.examples)

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        ex = self.examples[idx]
        return {
            "input_ids": torch.tensor(ex["input_ids"], dtype=torch.long),
            "attention_mask": torch.tensor(ex["attention_mask"], dtype=torch.long),
            "eou_label": torch.tensor(ex["eou_label"], dtype=torch.long),
            "lid_label": torch.tensor(ex["lid_label"], dtype=torch.long),
            "emotion_label": torch.tensor(ex["emotion_label"], dtype=torch.long),
            "task_mask": torch.tensor(ex["task_mask"], dtype=torch.float),
        }


class LSDTrainer(Trainer):
    """Custom trainer for multi-task learning with uncertainty weighting."""

    # Columns that are labels, not model inputs
    _label_columns = ("eou_label", "lid_label", "emotion_label", "task_mask")

    def __init__(self, loss_fn: MultiTaskLoss, **kwargs):
        super().__init__(**kwargs)
        self.loss_fn = loss_fn
        # Register loss_fn parameters for optimization
        self.loss_fn.to(self.args.device)

    def prediction_step(self, model, inputs, prediction_loss_only, ignore_keys=None):
        """Override to separate label columns from model inputs."""
        inputs = self._prepare_inputs(inputs)

        # Extract labels before passing to model
        labels = {k: inputs.pop(k) for k in list(inputs.keys()) if k in self._label_columns}

        with torch.no_grad():
            outputs = model(input_ids=inputs["input_ids"], attention_mask=inputs["attention_mask"])
            losses = self.loss_fn(
                eou_logit=outputs["eou_logit"],
                lid_logits=outputs["lid_logits"],
                emotion_logits=outputs["emotion_logits"],
                eou_label=labels["eou_label"],
                lid_label=labels["lid_label"],
                emotion_label=labels["emotion_label"],
                task_mask=labels["task_mask"],
            )
            loss = losses["total_loss"]

        if prediction_loss_only:
            return (loss, None, None)

        # Return logits as tuple for metric computation
        logits = (
            outputs["eou_logit"],
            outputs["lid_logits"],
            outputs["emotion_logits"],
        )

        # Stack labels for metric computation
        label_tensor = torch.stack([
            labels["eou_label"].float(),
            labels["lid_label"].float(),
            labels["emotion_label"].float(),
        ], dim=-1)

        return (loss, logits, label_tensor)

    def compute_loss(self, model, inputs, return_outputs=False, **kwargs):
        input_ids = inputs["input_ids"]
        attention_mask = inputs["attention_mask"]
        eou_label = inputs["eou_label"]
        lid_label = inputs["lid_label"]
        emotion_label = inputs["emotion_label"]
        task_mask = inputs["task_mask"]

        outputs = model(input_ids=input_ids, attention_mask=attention_mask)

        losses = self.loss_fn(
            eou_logit=outputs["eou_logit"],
            lid_logits=outputs["lid_logits"],
            emotion_logits=outputs["emotion_logits"],
            eou_label=eou_label,
            lid_label=lid_label,
            emotion_label=emotion_label,
            task_mask=task_mask,
        )

        total_loss = losses["total_loss"]

        # Log individual task losses
        if self.state.global_step % self.args.logging_steps == 0:
            for key, value in losses.items():
                if key != "total_loss":
                    self.log({f"train/{key}": value.item()})

        if return_outputs:
            return total_loss, outputs
        return total_loss

    def create_optimizer(self):
        """Create optimizer with separate learning rates for heads and LoRA."""
        # Separate parameters into groups
        lora_params = []
        head_params = []
        loss_params = list(self.loss_fn.parameters())

        for name, param in self.model.named_parameters():
            if not param.requires_grad:
                continue
            if "lora_" in name:
                lora_params.append(param)
            elif any(h in name for h in ("eou_head", "lid_head", "emotion_head")):
                head_params.append(param)

        optimizer_grouped_parameters = [
            {"params": lora_params, "lr": self.args.learning_rate},
            {"params": head_params, "lr": self.args.learning_rate * 2.5},
            {"params": loss_params, "lr": self.args.learning_rate},
        ]

        from torch.optim import AdamW
        self.optimizer = AdamW(
            optimizer_grouped_parameters,
            weight_decay=self.args.weight_decay,
        )
        return self.optimizer


def compute_metrics(eval_pred) -> dict[str, float]:
    """Compute per-task metrics during evaluation."""
    predictions, labels = eval_pred

    # predictions is a tuple of (eou_logit, lid_logits, emotion_logits)
    # labels is a dict or tuple depending on Trainer setup
    # This is simplified — actual implementation depends on label format

    metrics = {}

    if isinstance(predictions, tuple) and len(predictions) == 3:
        eou_logits, lid_logits, emotion_logits = predictions

        # EOU accuracy
        eou_preds = (torch.sigmoid(torch.tensor(eou_logits)).numpy() > 0.5).astype(int).flatten()
        eou_labels = labels[:, 0] if labels.ndim > 1 else labels
        valid_eou = eou_labels >= 0
        if valid_eou.any():
            metrics["eou_accuracy"] = (eou_preds[valid_eou] == eou_labels[valid_eou]).mean()

        # LID accuracy
        lid_preds = np.argmax(lid_logits, axis=-1)
        lid_labels = labels[:, 1] if labels.ndim > 1 else np.full(len(labels), -1)
        valid_lid = lid_labels >= 0
        if valid_lid.any():
            metrics["lid_accuracy"] = (lid_preds[valid_lid] == lid_labels[valid_lid]).mean()

        # Emotion accuracy
        emo_preds = np.argmax(emotion_logits, axis=-1)
        emo_labels = labels[:, 2] if labels.ndim > 1 else np.full(len(labels), -1)
        valid_emo = emo_labels >= 0
        if valid_emo.any():
            metrics["emotion_accuracy"] = (emo_preds[valid_emo] == emo_labels[valid_emo]).mean()

    return metrics


def main():
    parser = argparse.ArgumentParser(description="Train LSD-Detector")
    parser.add_argument("--config", required=True, help="Path to YAML config file")
    parser.add_argument("--train-data", required=True, help="Training JSONL file")
    parser.add_argument("--eval-data", required=True, help="Evaluation JSONL file")
    parser.add_argument("--resume-from", default=None, help="Resume from checkpoint")
    args = parser.parse_args()

    with open(args.config) as f:
        config = yaml.safe_load(f)

    # Build model
    logger.info(f"Loading base model: {config['base_model']}")
    model = LSDMultiTaskModel(
        base_model_name=config["base_model"],
        num_languages=config["heads"]["num_languages"],
        num_emotions=config["heads"]["num_emotions"],
        hidden_dim=config["heads"]["hidden_dim"],
        dropout=config["heads"]["dropout"],
    )

    # Apply LoRA to encoder
    lora_cfg = config["lora"]
    lora_config = get_lora_config(
        r=lora_cfg["r"],
        alpha=lora_cfg["alpha"],
        dropout=lora_cfg["dropout"],
    )
    model.encoder = get_peft_model(model.encoder, lora_config)
    model.encoder.print_trainable_parameters()

    # Multi-task loss
    loss_fn = MultiTaskLoss()

    # Datasets
    train_dataset = LSDDataset(args.train_data)
    eval_dataset = LSDDataset(args.eval_data)

    # Training arguments
    train_cfg = config["training"]
    eval_cfg = config["eval"]

    training_args = TrainingArguments(
        output_dir=config["output_dir"],
        logging_dir=config.get("logging_dir", "./logs"),
        num_train_epochs=train_cfg["num_epochs"],
        per_device_train_batch_size=train_cfg["batch_size"],
        per_device_eval_batch_size=train_cfg["batch_size"],
        gradient_accumulation_steps=train_cfg["gradient_accumulation_steps"],
        learning_rate=train_cfg["learning_rate"],
        weight_decay=train_cfg["weight_decay"],
        warmup_ratio=train_cfg["warmup_ratio"],
        fp16=train_cfg.get("fp16", False),
        bf16=train_cfg.get("bf16", False),
        max_grad_norm=train_cfg.get("max_grad_norm", 1.0),
        seed=train_cfg.get("seed", 42),
        dataloader_num_workers=train_cfg.get("dataloader_num_workers", 4),
        eval_strategy="steps",
        eval_steps=eval_cfg["eval_steps"],
        save_steps=eval_cfg["save_steps"],
        logging_steps=eval_cfg["logging_steps"],
        save_total_limit=3,
        load_best_model_at_end=True,
        metric_for_best_model=eval_cfg.get("metric_for_best_model", "eval_loss"),
        report_to="wandb",
        run_name="lsd-detector-indic",
        remove_unused_columns=False,
    )

    trainer = LSDTrainer(
        loss_fn=loss_fn,
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
    )

    # Train
    logger.info("Starting training...")
    trainer.train(resume_from_checkpoint=args.resume_from)

    # Save
    logger.info(f"Saving model to {config['output_dir']}/best")
    trainer.save_model(f"{config['output_dir']}/best")

    logger.info("Training complete!")


if __name__ == "__main__":
    main()
