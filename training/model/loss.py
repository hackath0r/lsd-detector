"""Multi-task loss with uncertainty weighting (Kendall et al., 2018).

Automatically balances EOU, LID, and Emotion losses by learning
task-specific uncertainty parameters during training.

Loss = (1/2σ²_eou)·L_eou + (1/2σ²_lid)·L_lid + (1/2σ²_emo)·L_emo
       + log(σ_eou) + log(σ_lid) + log(σ_emo)
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class MultiTaskLoss(nn.Module):
    """Uncertainty-weighted multi-task loss.

    Learns log-variance parameters for each task to automatically
    balance their contributions to the total loss.
    """

    def __init__(self):
        super().__init__()
        # Learnable log-variance parameters (initialized to 0 → equal weighting)
        self.log_var_eou = nn.Parameter(torch.zeros(1))
        self.log_var_lid = nn.Parameter(torch.zeros(1))
        self.log_var_emotion = nn.Parameter(torch.zeros(1))

    def forward(
        self,
        eou_logit: torch.Tensor,
        lid_logits: torch.Tensor,
        emotion_logits: torch.Tensor,
        eou_label: torch.Tensor,
        lid_label: torch.Tensor,
        emotion_label: torch.Tensor,
        task_mask: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        """Compute weighted multi-task loss.

        Args:
            eou_logit: [batch, 1] raw EOU logits.
            lid_logits: [batch, num_languages] raw LID logits.
            emotion_logits: [batch, num_emotions] raw emotion logits.
            eou_label: [batch] binary EOU labels (0/1, -1 for unavailable).
            lid_label: [batch] language class indices (-1 for unavailable).
            emotion_label: [batch] emotion class indices (-1 for unavailable).
            task_mask: [batch, 3] binary mask indicating valid labels.

        Returns:
            Dict with total_loss and per-task losses for logging.
        """
        device = eou_logit.device
        total_loss = torch.tensor(0.0, device=device)
        losses = {}

        # EOU loss (binary cross-entropy)
        eou_mask = task_mask[:, 0].bool()
        if eou_mask.any():
            eou_loss = F.binary_cross_entropy_with_logits(
                eou_logit[eou_mask].squeeze(-1),
                eou_label[eou_mask].float(),
                reduction="mean",
            )
            precision_eou = torch.exp(-self.log_var_eou)
            weighted_eou = 0.5 * precision_eou * eou_loss + 0.5 * self.log_var_eou
            total_loss = total_loss + weighted_eou.squeeze()
            losses["eou_loss"] = eou_loss.detach()

        # LID loss (cross-entropy)
        lid_mask = task_mask[:, 1].bool()
        if lid_mask.any():
            lid_loss = F.cross_entropy(
                lid_logits[lid_mask],
                lid_label[lid_mask],
                reduction="mean",
            )
            precision_lid = torch.exp(-self.log_var_lid)
            weighted_lid = 0.5 * precision_lid * lid_loss + 0.5 * self.log_var_lid
            total_loss = total_loss + weighted_lid.squeeze()
            losses["lid_loss"] = lid_loss.detach()

        # Emotion loss (cross-entropy)
        emotion_mask = task_mask[:, 2].bool()
        if emotion_mask.any():
            emotion_loss = F.cross_entropy(
                emotion_logits[emotion_mask],
                emotion_label[emotion_mask],
                reduction="mean",
            )
            precision_emotion = torch.exp(-self.log_var_emotion)
            weighted_emotion = 0.5 * precision_emotion * emotion_loss + 0.5 * self.log_var_emotion
            total_loss = total_loss + weighted_emotion.squeeze()
            losses["emotion_loss"] = emotion_loss.detach()

        losses["total_loss"] = total_loss
        losses["log_var_eou"] = self.log_var_eou.detach()
        losses["log_var_lid"] = self.log_var_lid.detach()
        losses["log_var_emotion"] = self.log_var_emotion.detach()

        return losses
