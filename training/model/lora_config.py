"""LoRA adapter configuration for LSD-Detector fine-tuning."""

from __future__ import annotations

from peft import LoraConfig, TaskType


def get_lora_config(
    r: int = 16,
    alpha: int = 32,
    dropout: float = 0.05,
) -> LoraConfig:
    """Create LoRA configuration for Qwen2.5 fine-tuning.

    Targets all attention and MLP projection layers.

    Args:
        r: LoRA rank.
        alpha: LoRA scaling factor.
        dropout: LoRA dropout.

    Returns:
        LoraConfig for use with get_peft_model().
    """
    return LoraConfig(
        r=r,
        lora_alpha=alpha,
        target_modules=[
            "q_proj",
            "k_proj",
            "v_proj",
            "o_proj",
            "gate_proj",
            "up_proj",
            "down_proj",
        ],
        lora_dropout=dropout,
        bias="none",
        task_type=TaskType.FEATURE_EXTRACTION,
    )
