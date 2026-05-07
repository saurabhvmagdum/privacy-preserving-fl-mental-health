"""
Regression Head for GAD-7 / PHQ-9 Score Prediction
====================================================
Replaces the classification head with a dual-output regression head
for predicting Anxiety and Depression scores from the secondary dataset.
"""

import logging
from typing import Dict

import torch
import torch.nn as nn
from transformers import DistilBertModel

logger = logging.getLogger(__name__)


class DualRegressionHead(nn.Module):
    """
    DistilBERT + dual regression head for predicting:
      - Anxiety Score (0-20, GAD-7 style)
      - Depression Score (0-20, PHQ-9 style)
    """

    def __init__(
        self,
        model_dir: str,
        hidden_dim: int = 768,
        dropout: float = 0.2,
    ):
        super().__init__()

        # Load DistilBERT encoder (without classification head)
        self.distilbert = DistilBertModel.from_pretrained(model_dir)

        # Shared projection
        self.pre_classifier = nn.Linear(hidden_dim, hidden_dim)
        self.dropout = nn.Dropout(dropout)
        self.relu = nn.ReLU()

        # Separate heads
        self.anxiety_head = nn.Linear(hidden_dim, 1)
        self.depression_head = nn.Linear(hidden_dim, 1)

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
    ) -> Dict[str, torch.Tensor]:
        """
        Forward pass.

        Returns:
            Dict with "anxiety_pred" and "depression_pred" (shape: (B,))
        """
        outputs = self.distilbert(
            input_ids=input_ids, attention_mask=attention_mask
        )

        # Use [CLS] token representation
        hidden_state = outputs.last_hidden_state[:, 0]  # (B, 768)

        # Shared projection
        projected = self.pre_classifier(hidden_state)
        projected = self.relu(projected)
        projected = self.dropout(projected)

        # Separate predictions
        anxiety_pred = self.anxiety_head(projected).squeeze(-1)
        depression_pred = self.depression_head(projected).squeeze(-1)

        return {
            "anxiety_pred": anxiety_pred,
            "depression_pred": depression_pred,
        }


class RegressionTrainer:
    """Training and evaluation for dual regression."""

    def __init__(
        self,
        model: DualRegressionHead,
        config: dict,
        anxiety_weight: float = 0.5,
        depression_weight: float = 0.5,
        device: str = None,
    ):
        self.model = model
        self.config = config
        self.device = device or config["training"]["device"]
        self.anxiety_weight = anxiety_weight
        self.depression_weight = depression_weight
        self.mse_loss = nn.MSELoss()

    def compute_loss(
        self,
        predictions: Dict[str, torch.Tensor],
        anxiety_targets: torch.Tensor,
        depression_targets: torch.Tensor,
    ) -> torch.Tensor:
        """Weighted MSE loss for dual targets."""
        anxiety_loss = self.mse_loss(predictions["anxiety_pred"], anxiety_targets)
        depression_loss = self.mse_loss(predictions["depression_pred"], depression_targets)
        return (
            self.anxiety_weight * anxiety_loss +
            self.depression_weight * depression_loss
        )

    def train_epoch(
        self,
        dataloader: torch.utils.data.DataLoader,
        optimizer: torch.optim.Optimizer,
    ) -> Dict[str, float]:
        """Train for one epoch."""
        self.model.train()
        total_loss = 0.0
        total_anx_mae = 0.0
        total_dep_mae = 0.0
        n = 0

        for batch in dataloader:
            input_ids = batch["input_ids"].to(self.device)
            attention_mask = batch["attention_mask"].to(self.device)
            anxiety_targets = batch["anxiety_score"].to(self.device)
            depression_targets = batch["depression_score"].to(self.device)

            predictions = self.model(input_ids, attention_mask)
            loss = self.compute_loss(predictions, anxiety_targets, depression_targets)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            bs = input_ids.size(0)
            total_loss += loss.item() * bs
            total_anx_mae += (predictions["anxiety_pred"] - anxiety_targets).abs().sum().item()
            total_dep_mae += (predictions["depression_pred"] - depression_targets).abs().sum().item()
            n += bs

        return {
            "loss": total_loss / n,
            "anxiety_mae": total_anx_mae / n,
            "depression_mae": total_dep_mae / n,
        }

    @torch.no_grad()
    def evaluate(
        self, dataloader: torch.utils.data.DataLoader
    ) -> Dict[str, float]:
        """Evaluate model."""
        self.model.eval()
        total_loss = 0.0
        total_anx_mae = 0.0
        total_dep_mae = 0.0
        n = 0

        for batch in dataloader:
            input_ids = batch["input_ids"].to(self.device)
            attention_mask = batch["attention_mask"].to(self.device)
            anxiety_targets = batch["anxiety_score"].to(self.device)
            depression_targets = batch["depression_score"].to(self.device)

            predictions = self.model(input_ids, attention_mask)
            loss = self.compute_loss(predictions, anxiety_targets, depression_targets)

            bs = input_ids.size(0)
            total_loss += loss.item() * bs
            total_anx_mae += (predictions["anxiety_pred"] - anxiety_targets).abs().sum().item()
            total_dep_mae += (predictions["depression_pred"] - depression_targets).abs().sum().item()
            n += bs

        return {
            "loss": total_loss / n,
            "anxiety_mae": total_anx_mae / n,
            "depression_mae": total_dep_mae / n,
        }
