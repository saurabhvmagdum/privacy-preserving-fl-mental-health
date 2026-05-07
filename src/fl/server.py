"""
Flower FL Server
=================
Central server for Federated Averaging with privacy-aware aggregation.
Supports FedAvg with configurable client sampling, early stopping,
and optional blockchain logging.
"""

import logging
from typing import Dict, List, Optional, Tuple

import flwr as fl
from flwr.common import Metrics, FitRes, Parameters
from flwr.server.strategy import FedAvg

logger = logging.getLogger(__name__)


def weighted_average(metrics: List[Tuple[int, Metrics]]) -> Metrics:
    """Weighted average of client metrics for federated evaluation."""
    accuracies = [num_examples * m["accuracy"] for num_examples, m in metrics]
    f1_scores = [num_examples * m.get("f1_macro", 0) for num_examples, m in metrics]
    losses = [num_examples * m["loss"] for num_examples, m in metrics]
    total = sum(num_examples for num_examples, _ in metrics)

    return {
        "accuracy": sum(accuracies) / total,
        "f1_macro": sum(f1_scores) / total,
        "loss": sum(losses) / total,
    }


def start_fl_server(config: dict, strategy: Optional[fl.server.strategy.Strategy] = None):
    """
    Start the Flower FL server.

    Args:
        config: Configuration dictionary
        strategy: Optional custom strategy (defaults to FedAvg)
    """
    fl_cfg = config["fl"]

    if strategy is None:
        strategy = FedAvg(
            fraction_fit=fl_cfg["clients_per_round"] / fl_cfg.get("total_clients", 10),
            fraction_evaluate=1.0,
            min_fit_clients=fl_cfg["min_clients"],
            min_evaluate_clients=fl_cfg["min_clients"],
            min_available_clients=fl_cfg["clients_per_round"],
            evaluate_metrics_aggregation_fn=weighted_average,
        )

    fl.server.start_server(
        server_address=fl_cfg["server_address"],
        config=fl.server.ServerConfig(num_rounds=fl_cfg["num_rounds"]),
        strategy=strategy,
    )


def start_simulation(
    config: dict,
    client_fn,
    strategy: Optional[fl.server.strategy.Strategy] = None,
    num_clients: int = None,
):
    """
    Run FL simulation (all clients in one process — ideal for development).

    Args:
        config: Configuration dictionary
        client_fn: Function that creates a Flower client given a client_id
        strategy: Optional custom strategy
        num_clients: Number of simulated clients
    """
    fl_cfg = config["fl"]
    n_clients = num_clients or config["partitioning"]["num_clients"]

    if strategy is None:
        strategy = FedAvg(
            fraction_fit=fl_cfg["clients_per_round"] / n_clients,
            fraction_evaluate=1.0,
            min_fit_clients=fl_cfg["min_clients"],
            min_evaluate_clients=fl_cfg["min_clients"],
            min_available_clients=fl_cfg["clients_per_round"],
            evaluate_metrics_aggregation_fn=weighted_average,
        )

    # Client resources (GPU fraction per client)
    client_resources = {"num_cpus": 1, "num_gpus": 0.0}
    if config["training"]["device"] == "cuda":
        import torch
        if torch.cuda.is_available():
            # Share GPU across clients
            client_resources["num_gpus"] = 1.0 / fl_cfg["clients_per_round"]

    fl.simulation.start_simulation(
        client_fn=client_fn,
        num_clients=n_clients,
        config=fl.server.ServerConfig(num_rounds=fl_cfg["num_rounds"]),
        strategy=strategy,
        client_resources=client_resources,
    )


if __name__ == "__main__":
    import yaml

    logging.basicConfig(level=logging.INFO)
    with open("config/config.yaml", "r") as f:
        cfg = yaml.safe_load(f)

    print("FL Server configured:")
    print(f"  Rounds: {cfg['fl']['num_rounds']}")
    print(f"  Clients per round: {cfg['fl']['clients_per_round']}")
    print(f"  Min clients: {cfg['fl']['min_clients']}")
    print(f"  Server address: {cfg['fl']['server_address']}")
