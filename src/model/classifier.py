"""
Classification Wrapper
=======================
Wraps DistilBERT with label smoothing, weighted cross-entropy,
and training/evaluation utilities for 7-class mental health classification.
"""

import logging
from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from sklearn.metrics import (
    accuracy_score, f1_score, precision_score, recall_score,
    classification_report, confusion_matrix,
)

logger = logging.getLogger(__name__)


class LabelSmoothingLoss(nn.Module):
    """Cross-entropy with label smoothing (ε=0.1)."""

    def __init__(
        self,
        num_classes: int = 7,
        smoothing: float = 0.1,
        weight: Optional[torch.Tensor] = None,
    ):
        super().__init__()
        self.num_classes = num_classes
        self.smoothing = smoothing
        self.confidence = 1.0 - smoothing
        self.weight = weight

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        """
        Args:
            pred: (B, num_classes) logits
            target: (B,) class indices
        """
        log_probs = F.log_softmax(pred, dim=-1)

        # Smooth labels
        smooth_targets = torch.full_like(log_probs, self.smoothing / (self.num_classes - 1))
        smooth_targets.scatter_(1, target.unsqueeze(1), self.confidence)

        if self.weight is not None:
            # Apply class weights
            w = self.weight.to(pred.device)
            sample_weights = w[target]
            loss = -(smooth_targets * log_probs).sum(dim=-1) * sample_weights
        else:
            loss = -(smooth_targets * log_probs).sum(dim=-1)

        return loss.mean()


class ClassificationTrainer:
    """Training and evaluation for the 7-class mental health classifier."""

    LABEL_NAMES = [
        "Anxiety", "Bipolar", "Depression", "Normal",
        "Personality Disorder", "Stress", "Suicidal"
    ]

    def __init__(
        self,
        model: nn.Module,
        config: dict,
        class_weights: Optional[Dict[int, float]] = None,
        device: str = None,
    ):
        self.model = model
        self.config = config
        self.device = device or config["training"]["device"]
        self.num_labels = config["model"]["num_labels"]
        self.label_smoothing = config["model"].get("label_smoothing", 0.1)

        # Loss function
        weight_tensor = None
        if class_weights:
            weight_tensor = torch.tensor(
                [class_weights.get(i, 1.0) for i in range(self.num_labels)],
                dtype=torch.float32,
            )
        self.criterion = LabelSmoothingLoss(
            num_classes=self.num_labels,
            smoothing=self.label_smoothing,
            weight=weight_tensor,
        )

    def train_epoch(
        self,
        dataloader: torch.utils.data.DataLoader,
        optimizer: torch.optim.Optimizer,
        scheduler=None,
        max_grad_norm: float = 1.0,
    ) -> Dict[str, float]:
        """Train for one epoch. Returns metrics dict."""
        self.model.train()
        total_loss = 0.0
        all_preds = []
        all_labels = []

        for batch in dataloader:
            input_ids = batch["input_ids"].to(self.device)
            attention_mask = batch["attention_mask"].to(self.device)
            labels = batch["label"].to(self.device)

            # Forward
            outputs = self.model(input_ids=input_ids, attention_mask=attention_mask)
            loss = self.criterion(outputs.logits, labels)

            # Backward
            optimizer.zero_grad()
            loss.backward()

            # Gradient clipping (required for DP compatibility)
            torch.nn.utils.clip_grad_norm_(
                self.model.parameters(), max_grad_norm
            )

            optimizer.step()
            if scheduler is not None:
                scheduler.step()

            total_loss += loss.item() * labels.size(0)
            preds = outputs.logits.argmax(dim=-1).cpu().numpy()
            all_preds.extend(preds)
            all_labels.extend(labels.cpu().numpy())

        n = len(all_labels)
        metrics = {
            "loss": total_loss / n,
            "accuracy": accuracy_score(all_labels, all_preds),
            "f1_macro": f1_score(all_labels, all_preds, average="macro", zero_division=0),
            "f1_weighted": f1_score(all_labels, all_preds, average="weighted", zero_division=0),
        }
        return metrics

    @torch.no_grad()
    def evaluate(
        self, dataloader: torch.utils.data.DataLoader
    ) -> Dict[str, float]:
        """Evaluate model. Returns metrics dict."""
        self.model.eval()
        total_loss = 0.0
        all_preds = []
        all_labels = []

        for batch in dataloader:
            input_ids = batch["input_ids"].to(self.device)
            attention_mask = batch["attention_mask"].to(self.device)
            labels = batch["label"].to(self.device)

            outputs = self.model(input_ids=input_ids, attention_mask=attention_mask)
            loss = self.criterion(outputs.logits, labels)

            total_loss += loss.item() * labels.size(0)
            preds = outputs.logits.argmax(dim=-1).cpu().numpy()
            all_preds.extend(preds)
            all_labels.extend(labels.cpu().numpy())

        n = len(all_labels)
        metrics = {
            "loss": total_loss / n,
            "accuracy": accuracy_score(all_labels, all_preds),
            "f1_macro": f1_score(all_labels, all_preds, average="macro", zero_division=0),
            "f1_weighted": f1_score(all_labels, all_preds, average="weighted", zero_division=0),
            "precision_macro": precision_score(all_labels, all_preds, average="macro", zero_division=0),
            "recall_macro": recall_score(all_labels, all_preds, average="macro", zero_division=0),
        }
        return metrics

    def detailed_report(
        self, dataloader: torch.utils.data.DataLoader
    ) -> str:
        """Generate a full classification report."""
        self.model.eval()
        all_preds = []
        all_labels = []

        with torch.no_grad():
            for batch in dataloader:
                input_ids = batch["input_ids"].to(self.device)
                attention_mask = batch["attention_mask"].to(self.device)
                labels = batch["label"].to(self.device)

                outputs = self.model(input_ids=input_ids, attention_mask=attention_mask)
                preds = outputs.logits.argmax(dim=-1).cpu().numpy()
                all_preds.extend(preds)
                all_labels.extend(labels.cpu().numpy())

        report = classification_report(
            all_labels, all_preds,
            target_names=self.LABEL_NAMES,
            digits=4,
        )
        return report
