"""
Main Experiment Runner
=======================
Entry point for running the full privacy-preserving FL pipeline.

Usage:
    python run_experiment.py                    # Full pipeline
    python run_experiment.py --phase data       # Only data pipeline
    python run_experiment.py --phase model      # Only model loading
    python run_experiment.py --phase fl         # Only FL training
    python run_experiment.py --epsilon 2.0      # Specific ε
"""

import argparse
import copy
import json
import logging
import os
import sys
import time
from typing import Dict, List

import yaml
import torch
import numpy as np
from sklearn.metrics import f1_score, accuracy_score
from sklearn.model_selection import train_test_split

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))


def setup_logging(level: str = "INFO"):
    """Configure logging."""
    logging.basicConfig(
        level=getattr(logging, level.upper()),
        format="%(asctime)s | %(levelname)-8s | %(name)-30s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )


def load_config(path: str = "config/config.yaml") -> dict:
    """Load configuration."""
    with open(path, "r") as f:
        return yaml.safe_load(f)


def set_seed(seed: int):
    """Set random seeds for reproducibility."""
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def run_data_pipeline(config: dict):
    """Phase 1: Data preprocessing, serialization, partitioning, and test holdout."""
    from src.data.preprocessing import DataPreprocessor
    from src.data.serialization import TabularSerializer
    from src.data.partitioner import DataPartitioner

    logger = logging.getLogger("DataPipeline")
    logger.info("=" * 60)
    logger.info("PHASE 1: DATA PIPELINE")
    logger.info("=" * 60)

    # Preprocess
    preprocessor = DataPreprocessor(config)
    primary_df, secondary_df = preprocessor.run()

    # Serialize
    serializer = TabularSerializer(config)
    primary_texts = serializer.serialize_dataframe(primary_df, "primary")
    secondary_texts = serializer.serialize_dataframe(secondary_df, "secondary")

    # Generate labels
    labels = primary_df["label"].values

    # Apply max_samples limit if set (for fast testing)
    max_samples = config.get("_max_samples", None)
    if max_samples and len(primary_texts) > max_samples:
        logger.info(f"Limiting dataset to {max_samples} samples (from {len(primary_texts)})")
        primary_texts = primary_texts[:max_samples]
        labels = labels[:max_samples]
        primary_df = primary_df.iloc[:max_samples].reset_index(drop=True)

    # ── Global test holdout BEFORE partitioning ──
    test_ratio = config["data"].get("test_ratio", 0.15)
    seed = config["data"]["random_seed"]

    train_texts, test_texts, train_labels, test_labels = train_test_split(
        primary_texts, labels.tolist(),
        test_size=test_ratio,
        random_state=seed,
        stratify=labels,
    )
    logger.info(f"Global split: {len(train_texts)} train, {len(test_texts)} test (ratio={test_ratio})")

    # Compute class weights from training portion
    import pandas as pd
    class_weights = preprocessor.compute_class_weights(pd.Series(train_labels))

    # Build a DataFrame-like index mapping for partitioning
    # (Partitioner expects a DataFrame — create a minimal one with integer index)
    train_labels_arr = np.array(train_labels)
    train_df = pd.DataFrame({"label": train_labels_arr})

    # Partition training data across clients
    partitioner = DataPartitioner(config)
    partitions = partitioner.partition(train_df, labels=train_labels_arr)
    partitioner.save_partitions(partitions, "primary_dirichlet")

    logger.info(f"Primary: {len(primary_texts)} total, {len(train_texts)} train, {len(test_texts)} test")
    logger.info(f"Classes: {len(np.unique(labels))}")
    logger.info(f"Secondary: {len(secondary_texts)} texts")
    logger.info(f"Partitions: {len(partitions)} clients")

    return {
        "train_texts": train_texts,
        "train_labels": train_labels,
        "test_texts": test_texts,
        "test_labels": test_labels,
        # Keep full set references for backward compatibility
        "primary_texts": train_texts,
        "primary_labels": train_labels,
        "secondary_texts": secondary_texts,
        "secondary_df": secondary_df,
        "class_weights": class_weights,
        "partitions": partitions,
    }


def run_model_setup(config: dict):
    """Phase 2: Load and prepare model."""
    from src.model.model_loader import (
        load_model_and_tokenizer, freeze_layers, prepare_for_opacus,
    )

    logger = logging.getLogger("ModelSetup")
    logger.info("=" * 60)
    logger.info("PHASE 2: MODEL SETUP")
    logger.info("=" * 60)

    device = config["training"]["device"]
    if device == "cuda" and not torch.cuda.is_available():
        logger.warning("CUDA not available, falling back to CPU")
        device = "cpu"
        config["training"]["device"] = "cpu"

    model, tokenizer = load_model_and_tokenizer(config, device=device)
    model = freeze_layers(model, config["model"]["freeze_layers"])

    if config["privacy"]["enabled"]:
        model = prepare_for_opacus(model)

    return model, tokenizer


def evaluate_global_model(model, test_loader, criterion, device):
    """Evaluate the global model on held-out test data.
    
    Returns dict with test_accuracy, test_f1_macro, test_loss.
    """
    model.eval()
    total_loss = 0.0
    all_preds = []
    all_labels = []

    with torch.no_grad():
        for batch in test_loader:
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            labels = batch["label"].to(device)

            outputs = model(input_ids=input_ids, attention_mask=attention_mask)
            loss = criterion(outputs.logits, labels)

            total_loss += loss.item() * labels.size(0)
            preds = outputs.logits.argmax(dim=-1)
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())

    n = len(all_labels)
    return {
        "test_accuracy": accuracy_score(all_labels, all_preds),
        "test_f1_macro": f1_score(all_labels, all_preds, average="macro", zero_division=0),
        "test_loss": total_loss / max(n, 1),
    }


def run_fl_training(config: dict, data: dict, model, tokenizer):
    """Phase 3-4: Federated learning with real DP-SGD (direct sequential loop)."""
    from src.data.dataset import create_client_dataloaders, create_test_dataloader
    from src.model.model_loader import get_model_params, set_model_params, freeze_layers
    from src.model.classifier import LabelSmoothingLoss
    from src.privacy.dp_engine import DPEngine

    logger = logging.getLogger("FLTraining")
    logger.info("=" * 60)
    logger.info("PHASE 3-4: FEDERATED LEARNING (Sequential)")
    logger.info("=" * 60)

    device = config["training"]["device"]
    fl_cfg = config["fl"]
    num_rounds = fl_cfg["num_rounds"]
    num_clients = config["partitioning"]["num_clients"]
    clients_per_round = fl_cfg["clients_per_round"]
    local_epochs = fl_cfg["local_epochs"]
    lr = fl_cfg["learning_rate"]
    dp_enabled = config["privacy"]["enabled"]

    # Create client dataloaders (training data only)
    logger.info("Creating client dataloaders...")
    client_loaders = create_client_dataloaders(
        texts=data["train_texts"],
        labels=data["train_labels"],
        partition_indices=data["partitions"],
        tokenizer=tokenizer,
        config=config,
    )

    # Create global test dataloader
    logger.info("Creating global test dataloader...")
    test_loader = create_test_dataloader(
        texts=data["test_texts"],
        labels=data["test_labels"],
        tokenizer=tokenizer,
        config=config,
    )
    logger.info(f"  Test set: {len(data['test_texts'])} samples")

    # Loss function
    criterion = LabelSmoothingLoss(
        num_classes=config["model"]["num_labels"],
        smoothing=config["model"].get("label_smoothing", 0.1),
    )

    # Get initial global parameters
    global_params = [p.detach().cpu().clone() for p in model.parameters()]

    # Tracking
    round_metrics = []
    best_accuracy = 0.0

    logger.info(f"Starting FL: {num_rounds} rounds, {clients_per_round}/{num_clients} clients/round")
    logger.info(f"DP enabled: {dp_enabled}, target ε: {config['privacy']['target_epsilon']}")

    for rnd in range(1, num_rounds + 1):
        logger.info(f"\n--- Round {rnd}/{num_rounds} ---")
        rnd_start = time.time()

        # Sample clients
        rng = np.random.default_rng(config["experiment"]["seed"] + rnd)
        selected = rng.choice(num_clients, size=clients_per_round, replace=False).tolist()
        logger.info(f"  Selected clients: {selected}")

        # Collect updated parameters from each client
        client_updates = []
        client_sizes = []
        client_accs = []
        client_losses = []
        client_f1s = []
        round_epsilon_spent = float("inf")

        for cid in selected:
            # Clone global model
            client_model = copy.deepcopy(model)

            # Load global params
            for p, gp in zip(client_model.parameters(), global_params):
                p.data = gp.clone().to(device)

            # Local training setup
            client_model.train()
            optimizer = torch.optim.AdamW(
                [p for p in client_model.parameters() if p.requires_grad],
                lr=lr, weight_decay=fl_cfg["weight_decay"]
            )

            train_loader, val_loader = client_loaders[cid]

            # ── Apply DP-SGD via Opacus ──
            dp_engine = None
            if dp_enabled:
                dp_engine = DPEngine(config)
                client_model = dp_engine.validate_and_fix_model(client_model)
                client_model, optimizer, train_loader = dp_engine.make_private(
                    model=client_model,
                    optimizer=optimizer,
                    data_loader=train_loader,
                    epochs=local_epochs,
                    target_epsilon=config["privacy"]["target_epsilon"],
                )
                logger.info(f"  Client {cid}: DP-SGD attached")

            total_correct = 0
            total_samples = 0
            total_loss = 0.0
            all_preds = []
            all_labels_local = []

            for epoch in range(local_epochs):
                for batch in train_loader:
                    # Opacus Poisson sampling can produce empty batches
                    # (returned as a list instead of a dict) — skip them.
                    if not isinstance(batch, dict):
                        continue
                    input_ids = batch["input_ids"].to(device)
                    attention_mask = batch["attention_mask"].to(device)
                    batch_labels = batch["label"].to(device)

                    optimizer.zero_grad()
                    outputs = client_model(input_ids=input_ids, attention_mask=attention_mask)
                    loss = criterion(outputs.logits, batch_labels)
                    loss.backward()

                    # If DP is NOT enabled, apply manual gradient clipping
                    # (Opacus handles clipping + noise when DP IS enabled)
                    if not dp_enabled:
                        torch.nn.utils.clip_grad_norm_(
                            client_model.parameters(), config["privacy"]["max_grad_norm"]
                        )

                    optimizer.step()

                    preds = outputs.logits.argmax(dim=-1).detach().cpu().numpy()
                    all_preds.extend(preds)
                    all_labels_local.extend(batch_labels.cpu().numpy())
                    total_correct += (outputs.logits.argmax(dim=-1) == batch_labels).sum().item()
                    total_samples += batch_labels.size(0)
                    total_loss += loss.item() * batch_labels.size(0)

            # Get ε spent for this client
            client_eps = float("inf")
            if dp_engine:
                client_eps = dp_engine.get_epsilon()
                round_epsilon_spent = min(round_epsilon_spent, client_eps)

            # Collect updated parameters
            # For Opacus-wrapped models, extract the underlying module
            if dp_enabled and hasattr(client_model, '_module'):
                raw_model = client_model._module
            else:
                raw_model = client_model

            updated_params = [p.detach().cpu().clone() for p in raw_model.parameters()]
            n_samples = total_samples // local_epochs if local_epochs > 0 else total_samples
            client_updates.append((updated_params, n_samples))
            client_sizes.append(n_samples)

            acc = total_correct / max(total_samples, 1)
            avg_loss_client = total_loss / max(total_samples, 1)
            f1_m = f1_score(all_labels_local, all_preds, average="macro", zero_division=0)

            client_accs.append(acc)
            client_losses.append(avg_loss_client)
            client_f1s.append(f1_m)

            eps_str = f", ε_spent={client_eps:.2f}" if dp_enabled else ""
            logger.info(
                f"  Client {cid}: loss={avg_loss_client:.4f}, train_acc={acc:.4f}, "
                f"train_f1={f1_m:.4f}, samples={n_samples}{eps_str}"
            )

            # Free memory
            del client_model, raw_model
            if dp_engine:
                del dp_engine
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

        # FedAvg aggregation
        total_size = sum(client_sizes)
        new_global_params = []
        for param_idx in range(len(global_params)):
            weighted_sum = torch.zeros_like(global_params[param_idx])
            for (params, n_samples) in client_updates:
                weighted_sum += params[param_idx] * (n_samples / total_size)
            new_global_params.append(weighted_sum)
        global_params = new_global_params

        # Update global model with aggregated params
        for p, gp in zip(model.parameters(), global_params):
            p.data = gp.to(device)

        # ── Evaluate on held-out TEST set ──
        test_metrics = evaluate_global_model(model, test_loader, criterion, device)
        test_acc = test_metrics["test_accuracy"]
        test_f1 = test_metrics["test_f1_macro"]
        test_loss = test_metrics["test_loss"]

        # Track best
        if test_acc > best_accuracy:
            best_accuracy = test_acc

        rnd_time = time.time() - rnd_start

        # Round summary
        avg_train_acc = float(np.mean(client_accs))
        avg_train_loss = float(np.mean(client_losses))
        avg_train_f1 = float(np.mean(client_f1s))

        logger.info(
            f"  Round {rnd} complete: "
            f"train_acc={avg_train_acc:.4f}, "
            f"TEST_acc={test_acc:.4f}, TEST_f1={test_f1:.4f}, "
            f"time={rnd_time:.1f}s"
        )
        if dp_enabled:
            logger.info(f"  ε spent this round: {round_epsilon_spent:.4f}")

        round_metrics.append({
            "round": rnd,
            "avg_accuracy": float(test_acc),             # PRIMARY METRIC: test accuracy
            "avg_loss": float(test_loss),                 # test loss
            "avg_f1_macro": float(test_f1),               # REAL F1 from test set
            "avg_train_accuracy": float(avg_train_acc),   # training accuracy (for reference)
            "avg_train_loss": float(avg_train_loss),
            "avg_train_f1_macro": float(avg_train_f1),
            "epsilon_spent": float(round_epsilon_spent) if dp_enabled else float("inf"),
            "clients": selected,
            "time_s": rnd_time,
        })

    # Final summary
    logger.info(f"\nFL Training complete. Best TEST accuracy: {best_accuracy:.4f}")
    logger.info(f"Total rounds: {num_rounds}")

    # Save results
    os.makedirs("experiments/results", exist_ok=True)
    with open("experiments/results/training_metrics.json", "w") as f:
        json.dump({
            "accuracy": [m["avg_accuracy"] for m in round_metrics],
            "loss": [m["avg_loss"] for m in round_metrics],
            "f1_macro": [m["avg_f1_macro"] for m in round_metrics],
            "epsilon_spent": [m["epsilon_spent"] for m in round_metrics],
            "round_details": round_metrics,
        }, f, indent=2)
    logger.info("Saved training metrics to experiments/results/training_metrics.json")

    return round_metrics


def main():
    """Main entry point."""
    parser = argparse.ArgumentParser(
        description="Privacy-Preserving FL for Mental Health"
    )
    parser.add_argument(
        "--config", type=str, default="config/config.yaml",
        help="Path to config file"
    )
    parser.add_argument(
        "--phase", type=str, default="all",
        choices=["all", "data", "model", "fl"],
        help="Which phase to run"
    )
    parser.add_argument(
        "--epsilon", type=float, default=None,
        help="Override target epsilon"
    )
    parser.add_argument(
        "--rounds", type=int, default=None,
        help="Override number of FL rounds"
    )
    parser.add_argument(
        "--device", type=str, default=None,
        choices=["cuda", "cpu"],
        help="Override device"
    )
    parser.add_argument(
        "--max-samples", type=int, default=None,
        help="Limit total samples (for fast testing)"
    )
    parser.add_argument(
        "--no-dp", action="store_true",
        help="Disable differential privacy (for baselines)"
    )
    parser.add_argument(
        "--freeze-layers", type=int, default=None,
        help="Override number of frozen transformer layers"
    )
    parser.add_argument(
        "--seed", type=int, default=None,
        help="Override random seed"
    )
    args = parser.parse_args()

    # Load config
    config = load_config(args.config)
    setup_logging(config["experiment"]["log_level"])

    # Apply seed override BEFORE set_seed
    if args.seed is not None:
        config["experiment"]["seed"] = args.seed
        config["data"]["random_seed"] = args.seed
    set_seed(config["experiment"]["seed"])

    # Apply overrides
    if args.epsilon is not None:
        config["privacy"]["target_epsilon"] = args.epsilon
    if args.rounds is not None:
        config["fl"]["num_rounds"] = args.rounds
    if args.device is not None:
        config["training"]["device"] = args.device
    if args.max_samples is not None:
        config["_max_samples"] = args.max_samples
    if args.no_dp:
        config["privacy"]["enabled"] = False
    if args.freeze_layers is not None:
        config["model"]["freeze_layers"] = args.freeze_layers

    logger = logging.getLogger("Main")
    logger.info("=" * 60)
    logger.info("Privacy-Preserving Federated Learning")
    logger.info("for Mental Health Recommendations")
    logger.info("=" * 60)
    logger.info(f"Config: {args.config}")
    logger.info(f"Phase: {args.phase}")
    logger.info(f"Device: {config['training']['device']}")
    if config["privacy"]["enabled"]:
        logger.info(f"Target ε: {config['privacy']['target_epsilon']}")

    start_time = time.time()

    # Phase 1: Data pipeline
    if args.phase in ["all", "data"]:
        data = run_data_pipeline(config)
        if args.phase == "data":
            logger.info("Data pipeline complete. Exiting.")
            return

    # Phase 2: Model setup
    if args.phase in ["all", "model"]:
        model, tokenizer = run_model_setup(config)
        if args.phase == "model":
            logger.info("Model setup complete. Exiting.")
            return

    # Phase 3-4: FL training
    if args.phase in ["all", "fl"]:
        if args.phase == "fl":
            data = run_data_pipeline(config)
            model, tokenizer = run_model_setup(config)
        metrics_history = run_fl_training(config, data, model, tokenizer)

    elapsed = time.time() - start_time
    logger.info(f"Total time: {elapsed:.1f}s ({elapsed/60:.1f}min)")


if __name__ == "__main__":
    main()
