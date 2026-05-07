"""
Custom FL Aggregation Strategy
================================
Privacy-aware FedAvg with optional blockchain hooks and 
federated evaluation reporting.
"""

import logging
from typing import Callable, Dict, List, Optional, Tuple, Union

import numpy as np
import flwr as fl
from flwr.common import (
    FitRes, Parameters, Scalar, ndarrays_to_parameters,
    parameters_to_ndarrays, EvaluateRes,
)
from flwr.server.client_proxy import ClientProxy
from flwr.server.strategy import FedAvg

logger = logging.getLogger(__name__)


class PrivacyAwareFedAvg(FedAvg):
    """
    Extended FedAvg strategy with:
    - Per-round privacy budget tracking
    - Early stopping based on validation accuracy
    - Optional blockchain audit logging
    - Detailed per-round metrics logging
    """

    def __init__(
        self,
        *args,
        early_stopping_patience: int = 5,
        blockchain_logger=None,
        privacy_accountant=None,
        save_callback: Optional[Callable] = None,
        **kwargs,
    ):
        super().__init__(*args, **kwargs)
        self.early_stopping_patience = early_stopping_patience
        self.blockchain_logger = blockchain_logger
        self.privacy_accountant = privacy_accountant
        self.save_callback = save_callback

        # Tracking
        self.best_accuracy = 0.0
        self.rounds_without_improvement = 0
        self.round_metrics_history: List[Dict] = []

    def aggregate_fit(
        self,
        server_round: int,
        results: List[Tuple[ClientProxy, FitRes]],
        failures: List[Union[Tuple[ClientProxy, FitRes], BaseException]],
    ) -> Tuple[Optional[Parameters], Dict[str, Scalar]]:
        """
        Aggregate client updates with privacy tracking.
        """
        if not results:
            return None, {}

        # Log participating clients
        client_ids = []
        for client, fit_res in results:
            cid = fit_res.metrics.get("client_id", -1)
            client_ids.append(int(cid))

        logger.info(
            f"Round {server_round}: aggregating {len(results)} clients "
            f"({len(failures)} failures). Clients: {client_ids}"
        )

        # Standard FedAvg aggregation
        aggregated_parameters, metrics = super().aggregate_fit(
            server_round, results, failures
        )

        # Track per-round client metrics
        round_data = {
            "round": server_round,
            "num_clients": len(results),
            "num_failures": len(failures),
            "client_ids": client_ids,
        }

        # Collect client losses and accuracies
        losses = []
        accuracies = []
        for _, fit_res in results:
            losses.append(fit_res.metrics.get("loss", 0))
            accuracies.append(fit_res.metrics.get("accuracy", 0))

        round_data["avg_client_loss"] = float(np.mean(losses)) if losses else 0
        round_data["avg_client_accuracy"] = float(np.mean(accuracies)) if accuracies else 0
        self.round_metrics_history.append(round_data)

        # Privacy accounting
        if self.privacy_accountant:
            try:
                epsilon = self.privacy_accountant.get_epsilon()
                round_data["epsilon"] = epsilon
                logger.info(f"  Privacy budget spent: ε={epsilon:.4f}")
            except Exception as e:
                logger.warning(f"  Privacy accounting failed: {e}")

        # Blockchain logging
        if self.blockchain_logger:
            try:
                self.blockchain_logger.log_round(
                    round_number=server_round,
                    num_clients=len(results),
                    avg_loss=round_data["avg_client_loss"],
                    avg_accuracy=round_data["avg_client_accuracy"],
                )
            except Exception as e:
                logger.warning(f"  Blockchain logging failed: {e}")

        # Save checkpoint
        if self.save_callback and aggregated_parameters:
            self.save_callback(
                parameters=aggregated_parameters,
                round_number=server_round,
                metrics=round_data,
            )

        return aggregated_parameters, metrics

    def aggregate_evaluate(
        self,
        server_round: int,
        results: List[Tuple[ClientProxy, EvaluateRes]],
        failures: List[Union[Tuple[ClientProxy, EvaluateRes], BaseException]],
    ) -> Tuple[Optional[float], Dict[str, Scalar]]:
        """Aggregate evaluation with early stopping check."""
        if not results:
            return None, {}

        aggregated_loss, metrics = super().aggregate_evaluate(
            server_round, results, failures
        )

        # Check for early stopping
        current_accuracy = metrics.get("accuracy", 0)
        if current_accuracy > self.best_accuracy:
            self.best_accuracy = current_accuracy
            self.rounds_without_improvement = 0
            logger.info(
                f"  Round {server_round}: New best accuracy: "
                f"{self.best_accuracy:.4f}"
            )
        else:
            self.rounds_without_improvement += 1
            logger.info(
                f"  Round {server_round}: No improvement "
                f"({self.rounds_without_improvement}/{self.early_stopping_patience})"
            )

        metrics["best_accuracy"] = self.best_accuracy
        metrics["rounds_without_improvement"] = float(self.rounds_without_improvement)

        return aggregated_loss, metrics

    def get_metrics_history(self) -> List[Dict]:
        """Return all round metrics for visualization."""
        return self.round_metrics_history
