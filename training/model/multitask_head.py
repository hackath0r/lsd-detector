"""Multi-task model: shared Qwen2.5 backbone with 3 classification heads.

Architecture:
    Input tokens → Qwen2.5 Encoder → hidden_states
        ├── last_token → EOU Head (sigmoid) → EOU probability
        ├── mean_pool  → LID Head (softmax) → language class
        └── last_token → Emotion Head (softmax) → emotion class
"""

from __future__ import annotations

import torch
import torch.nn as nn
from transformers import AutoModel, AutoConfig


class ClassificationHead(nn.Module):
    """Two-layer MLP classification head with dropout."""

    def __init__(self, input_dim: int, hidden_dim: int, num_classes: int, dropout: float = 0.1):
        super().__init__()
        self.dense = nn.Linear(input_dim, hidden_dim)
        self.activation = nn.GELU()
        self.dropout = nn.Dropout(dropout)
        self.classifier = nn.Linear(hidden_dim, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.dense(x)
        x = self.activation(x)
        x = self.dropout(x)
        return self.classifier(x)


class LSDMultiTaskModel(nn.Module):
    """Multi-task model for EOU, Language ID, and Emotion detection.

    Uses Qwen2.5-0.5B as a shared encoder with three task-specific
    classification heads. The encoder can be frozen or fine-tuned with LoRA.

    Args:
        base_model_name: HuggingFace model name for the shared encoder.
        num_languages: Number of language classes.
        num_emotions: Number of emotion classes.
        hidden_dim: Hidden dimension for classification heads.
        dropout: Dropout rate for classification heads.
    """

    def __init__(
        self,
        base_model_name: str = "Qwen/Qwen2.5-0.5B-Instruct",
        num_languages: int = 25,
        num_emotions: int = 7,
        hidden_dim: int = 256,
        dropout: float = 0.1,
    ):
        super().__init__()

        config = AutoConfig.from_pretrained(base_model_name)
        self.encoder = AutoModel.from_pretrained(base_model_name, config=config)
        encoder_dim = config.hidden_size  # 896 for Qwen2.5-0.5B

        # EOU head: binary classification using last token
        self.eou_head = ClassificationHead(encoder_dim, hidden_dim, 1, dropout)

        # LID head: multi-class using mean pooling
        self.lid_head = ClassificationHead(encoder_dim, hidden_dim, num_languages, dropout)

        # Emotion head: multi-class using last token
        self.emotion_head = ClassificationHead(encoder_dim, hidden_dim, num_emotions, dropout)

    def forward(
        self,
        input_ids: torch.LongTensor,
        attention_mask: torch.LongTensor | None = None,
    ) -> dict[str, torch.Tensor]:
        """Forward pass through shared encoder and all heads.

        Args:
            input_ids: Token IDs [batch, seq_len].
            attention_mask: Attention mask [batch, seq_len].

        Returns:
            Dict with:
                - eou_logit: [batch, 1] raw logit for EOU
                - lid_logits: [batch, num_languages] raw logits
                - emotion_logits: [batch, num_emotions] raw logits
        """
        outputs = self.encoder(input_ids=input_ids, attention_mask=attention_mask)
        hidden_states = outputs.last_hidden_state  # [batch, seq_len, hidden_dim]

        # Last token representation (for EOU and emotion)
        if attention_mask is not None:
            # Find the position of the last non-padding token
            seq_lengths = attention_mask.sum(dim=1) - 1  # [batch]
            batch_idx = torch.arange(hidden_states.size(0), device=hidden_states.device)
            last_token = hidden_states[batch_idx, seq_lengths]  # [batch, hidden_dim]
        else:
            last_token = hidden_states[:, -1]  # [batch, hidden_dim]

        # Mean pooling (for LID)
        if attention_mask is not None:
            mask_expanded = attention_mask.unsqueeze(-1).float()  # [batch, seq_len, 1]
            sum_hidden = (hidden_states * mask_expanded).sum(dim=1)  # [batch, hidden_dim]
            counts = mask_expanded.sum(dim=1).clamp(min=1)  # [batch, 1]
            mean_pool = sum_hidden / counts  # [batch, hidden_dim]
        else:
            mean_pool = hidden_states.mean(dim=1)  # [batch, hidden_dim]

        eou_logit = self.eou_head(last_token)  # [batch, 1]
        lid_logits = self.lid_head(mean_pool)  # [batch, num_languages]
        emotion_logits = self.emotion_head(last_token)  # [batch, num_emotions]

        return {
            "eou_logit": eou_logit,
            "lid_logits": lid_logits,
            "emotion_logits": emotion_logits,
        }

    def get_eou_probability(self, eou_logit: torch.Tensor) -> torch.Tensor:
        """Convert raw EOU logit to probability."""
        return torch.sigmoid(eou_logit)
