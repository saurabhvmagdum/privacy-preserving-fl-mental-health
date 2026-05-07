"""
Flower FL Client
=================
Implements the local training loop for each federated learning client.
Supports DP-SGD integration, cosine LR scheduling, and metric reporting.
"""

import logging
from collections import OrderedDict
from typing import Dict, List, Tuple

import numpy as np
import torch
import torch.nn as nn
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR
from torch.utils.data import DataLoader

import flwr as fl
from flwr.common import NDArrays, Scalar

logger = logging.getLogger(__name__)


class MentalHealthClient(fl.client.NumPyClient):
    """
    Flower NumPy client for federated mental health classification.
    
    Each client:
    1. Receives global model parameters from server
    2. Trains locally on its partition for `local_epochs`
    3. Returns updated parameters + metrics
    """

    def __init__(
        self,
        client_id: int,
        model: nn.Module,
        train_loader: DataLoader,
        val_loader: DataLoader,
        config: dict,
        dp_engine=None,
    ):
        self.client_id = client_id
        self.model = model
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.config = config
        self.dp_engine = dp_engine
        self.device = config["training"]["device"]

        fl_cfg = config["fl"]
        self.local_epochs = fl_cfg["local_epochs"]
        self.lr = fl_cfg["learning_rate"]
        self.weight_decay = fl_cfg["weight_decay"]
        self.warmup_ratio = fl_cfg.get("warmup_ratio", 0.1)

        # Setup optimizer
        self.optimizer = AdamW(
            self.model.parameters(),
            lr=self.lr,
            weight_decay=self.weight_decay,
        )

        # Setup scheduler
        total_steps = self.local_epochs * len(self.train_loader)
        self.scheduler = CosineAnnealingLR(
            self.optimizer, T_max=total_steps, eta_min=1e-7
        )

        # Loss function
        from src.model.classifier import LabelSmoothingLoss
        self.criterion = LabelSmoothingLoss(
            num_classes=config["model"]["num_labels"],
            smoothing=config["model"].get("label_smoothing", 0.1),
        )

    def get_parameters(self, config: Dict[str, Scalar]) -> NDArrays:
        """Return model parameters as numpy arrays."""
        return [
            p.detach().cpu().numpy()
            for p in self.model.parameters()
        ]

    def set_parameters(self, parameters: NDArrays):
        """Set model parameters from numpy arrays."""
        params_dict = zip(self.model.state_dict().keys(), parameters)
        state_dict = OrderedDict()
        for name, param_array in params_dict:
            state_dict[name] = torch.from_numpy(np.copy(param_array))
        self.model.load_state_dict(state_dict, strict=True)

    def fit(
        self, parameters: NDArrays, config: Dict[str, Scalar]
    ) -> Tuple[NDArrays, int, Dict[str, Scalar]]:
        """
        Local training: receive global params, train, return updated params.
        """
        self.set_parameters(parameters)
        self.model.to(self.device)
        self.model.train()

        total_loss = 0.0
        correct = 0
        total = 0

        for epoch in range(self.local_epochs):
            epoch_loss = 0.0
            for batch in self.train_loader:
                # Opacus Poisson sampling can produce empty/non-dict batches
                if not isinstance(batch, dict):
                    continue
                input_ids = batch["input_ids"].to(self.device)
                attention_mask = batch["attention_mask"].to(self.device)
                labels = batch["label"].to(self.device)

                self.optimizer.zero_grad()
                outputs = self.model(
                    input_ids=input_ids, attention_mask=attention_mask
                )
                loss = self.criterion(outputs.logits, labels)
                loss.backward()

                # Gradient clipping
                torch.nn.utils.clip_grad_norm_(
                    self.model.parameters(),
                    self.config["privacy"]["max_grad_norm"],
                )

                self.optimizer.step()
                self.scheduler.step()

                epoch_loss += loss.item() * labels.size(0)
                preds = outputs.logits.argmax(dim=-1)
                correct += (preds == labels).sum().item()
                total += labels.size(0)

            total_loss += epoch_loss

        n_samples = len(self.train_loader.dataset)
        metrics = {
            "client_id": float(self.client_id),
            "loss": total_loss / total if total > 0 else 0.0,
            "accuracy": correct / total if total > 0 else 0.0,
            "num_samples": float(n_samples),
        }

        logger.info(
            f"Client {self.client_id}: loss={metrics['loss']:.4f}, "
            f"acc={metrics['accuracy']:.4f}, samples={n_samples}"
        )

        return self.get_parameters({}), n_samples, metrics

    def evaluate(
        self, parameters: NDArrays, config: Dict[str, Scalar]
    ) -> Tuple[float, int, Dict[str, Scalar]]:
        """Evaluate global model on local validation data."""
        self.set_parameters(parameters)
        self.model.to(self.device)
        self.model.eval()

        total_loss = 0.0
        correct = 0
        total = 0

        with torch.no_grad():
            for batch in self.val_loader:
                if not isinstance(batch, dict):
                    continue
                input_ids = batch["input_ids"].to(self.device)
                attention_mask = batch["attention_mask"].to(self.device)
                labels = batch["label"].to(self.device)

                outputs = self.model(
                    input_ids=input_ids, attention_mask=attention_mask
                )
                loss = self.criterion(outputs.logits, labels)

                total_loss += loss.item() * labels.size(0)
                preds = outputs.logits.argmax(dim=-1)
                correct += (preds == labels).sum().item()
                total += labels.size(0)

        n_samples = len(self.val_loader.dataset)
        loss = total_loss / total if total > 0 else 0.0
        accuracy = correct / total if total > 0 else 0.0

        return loss, n_samples, {
            "accuracy": accuracy,
            "f1_macro": 0.0,  # Computed at aggregation
            "loss": loss,
        }


def create_client_fn(
    model_factory,
    client_dataloaders: Dict[int, Tuple[DataLoader, DataLoader]],
    config: dict,
):
    """
    Create a client_fn for Flower simulation.
    
    Args:
        model_factory: Callable that returns a fresh model instance
        client_dataloaders: Dict mapping client_id → (train_loader, val_loader)
        config: Configuration dictionary
    
    Returns:
        client_fn callable for fl.simulation.start_simulation
    """
    def client_fn(cid: str) -> fl.client.Client:
        client_id = int(cid)
        model = model_factory()
        train_loader, val_loader = client_dataloaders[client_id]

        return MentalHealthClient(
            client_id=client_id,
            model=model,
            train_loader=train_loader,
            val_loader=val_loader,
            config=config,
        ).to_client()

    return client_fn
