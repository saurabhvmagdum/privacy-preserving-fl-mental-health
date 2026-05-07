"""
Centralized Baseline Training
==============================
Train a single DistilBERT model (no FL, no DP) on the full dataset.
This establishes the upper-bound performance for the thesis.

Usage:
    python experiments/centralized_baseline.py --seeds 42 123 456 --device cuda
"""

import argparse
import csv
import json
import logging
import os
import sys
import time
from pathlib import Path

import yaml
import torch
import numpy as np
from sklearn.metrics import f1_score, accuracy_score

# Add project root
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from run_experiment import load_config, setup_logging, set_seed, run_data_pipeline, run_model_setup
from src.data.dataset import create_test_dataloader, MentalHealthDataset
from torch.utils.data import DataLoader


def train_centralized(config, model, tokenizer, train_texts, train_labels,
                      test_texts, test_labels, device, epochs=10):
    """Train a single model on the entire training set (no FL partitioning)."""
    logger = logging.getLogger("CentralizedTrain")

    batch_size = config["data"]["batch_size"]
    lr = config["fl"]["learning_rate"]
    weight_decay = config["fl"]["weight_decay"]
    max_length = config["model"]["max_seq_length"]

    # Create datasets and loaders
    train_ds = MentalHealthDataset(train_texts, train_labels, tokenizer, max_length)
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True,
                              num_workers=0, pin_memory=torch.cuda.is_available(),
                              drop_last=True)

    test_loader = create_test_dataloader(test_texts, test_labels, tokenizer, config)

    model = model.to(device)
    optimizer = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad],
        lr=lr, weight_decay=weight_decay
    )
    criterion = torch.nn.CrossEntropyLoss()

    best_acc = 0.0
    best_f1 = 0.0
    patience = config["fl"].get("early_stopping_patience", 5)
    no_improve = 0

    for epoch in range(1, epochs + 1):
        model.train()
        total_loss = 0.0
        total_correct = 0
        total_samples = 0

        for batch in train_loader:
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            labels = batch["label"].to(device)

            optimizer.zero_grad()
            outputs = model(input_ids=input_ids, attention_mask=attention_mask)
            loss = criterion(outputs.logits, labels)
            loss.backward()
            optimizer.step()

            total_loss += loss.item() * labels.size(0)
            preds = outputs.logits.argmax(dim=-1)
            total_correct += (preds == labels).sum().item()
            total_samples += labels.size(0)

        train_acc = total_correct / total_samples
        train_loss = total_loss / total_samples

        # Test evaluation
        model.eval()
        all_preds = []
        all_labels = []
        test_loss_val = 0.0

        with torch.no_grad():
            for batch in test_loader:
                input_ids = batch["input_ids"].to(device)
                attention_mask = batch["attention_mask"].to(device)
                labels_batch = batch["label"].to(device)

                outputs = model(input_ids=input_ids, attention_mask=attention_mask)
                loss = criterion(outputs.logits, labels_batch)
                test_loss_val += loss.item() * labels_batch.size(0)

                preds = outputs.logits.argmax(dim=-1)
                all_preds.extend(preds.cpu().numpy())
                all_labels.extend(labels_batch.cpu().numpy())

        test_acc = accuracy_score(all_labels, all_preds)
        test_f1 = f1_score(all_labels, all_preds, average="macro")
        test_loss_val = test_loss_val / len(all_labels)

        logger.info(
            f"  Epoch {epoch}/{epochs}: "
            f"train_loss={train_loss:.4f}, train_acc={train_acc:.4f}, "
            f"test_acc={test_acc:.4f}, test_f1={test_f1:.4f}"
        )

        if test_acc > best_acc:
            best_acc = test_acc
            best_f1 = test_f1
            no_improve = 0
        else:
            no_improve += 1
            if no_improve >= patience:
                logger.info(f"  Early stopping at epoch {epoch}")
                break

    return {
        "test_accuracy": float(best_acc),
        "test_f1_macro": float(best_f1),
        "epochs_trained": epoch,
    }


def main():
    parser = argparse.ArgumentParser(description="Centralized (non-FL, non-DP) baseline")
    parser.add_argument("--config", type=str, default="config/config.yaml")
    parser.add_argument("--device", type=str, default="cuda", choices=["cuda", "cpu"])
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 123, 456])
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--max-samples", type=int, default=None)
    parser.add_argument("--reset", action="store_true", help="Clear checkpoint and start fresh")
    args = parser.parse_args()

    config = load_config(args.config)
    setup_logging(config["experiment"]["log_level"])
    logger = logging.getLogger("CentralizedBaseline")

    config["privacy"]["enabled"] = False
    config["training"]["device"] = args.device
    if args.max_samples:
        config["_max_samples"] = args.max_samples

    # Checkpoint setup
    ckpt_dir = os.path.join("experiments", "results", "checkpoints")
    ckpt_file = os.path.join(ckpt_dir, "ckpt_centralized_baseline.json")

    if args.reset and os.path.exists(ckpt_file):
        os.remove(ckpt_file)
        logger.info("Checkpoint cleared.")

    checkpoint = {}
    if os.path.exists(ckpt_file):
        with open(ckpt_file, "r") as f:
            checkpoint = json.load(f)

    def save_ckpt():
        os.makedirs(ckpt_dir, exist_ok=True)
        tmp = ckpt_file + ".tmp"
        with open(tmp, "w") as f:
            json.dump(checkpoint, f, indent=2)
        os.replace(tmp, ckpt_file)

    results = []

    for seed in args.seeds:
        ckpt_key = f"seed={seed}"

        # --- Resume: skip completed seeds ---
        if ckpt_key in checkpoint:
            logger.info(f"\nCentralized baseline: seed={seed} — SKIP (already completed)")
            results.append(checkpoint[ckpt_key])
            continue

        logger.info(f"\n{'='*60}")
        logger.info(f"Centralized baseline: seed={seed}")
        logger.info(f"{'='*60}")

        config["experiment"]["seed"] = seed
        config["data"]["random_seed"] = seed
        set_seed(seed)

        # Run data pipeline (gets texts + labels + test split)
        data = run_data_pipeline(config)
        train_texts = data["train_texts"]
        train_labels = data["train_labels"]
        test_texts = data["test_texts"]
        test_labels = data["test_labels"]

        logger.info(f"  Train: {len(train_texts)}, Test: {len(test_texts)}")

        # Load fresh model
        model, tokenizer = run_model_setup(config)

        start_t = time.time()
        result = train_centralized(
            config, model, tokenizer,
            train_texts, train_labels, test_texts, test_labels,
            device=args.device, epochs=args.epochs
        )
        result["seed"] = seed
        result["time_s"] = round(time.time() - start_t, 1)
        results.append(result)

        # --- Checkpoint ---
        checkpoint[ckpt_key] = result
        save_ckpt()
        logger.info(f"  ✓ Checkpointed {ckpt_key}")

        logger.info(f"  Result: acc={result['test_accuracy']:.4f}, f1={result['test_f1_macro']:.4f}")

        del model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    # Aggregate
    accs = [r["test_accuracy"] for r in results]
    f1s = [r["test_f1_macro"] for r in results]

    summary = {
        "experiment": "centralized_non_dp_baseline",
        "accuracy_mean": float(np.mean(accs)),
        "accuracy_std": float(np.std(accs)),
        "f1_macro_mean": float(np.mean(f1s)),
        "f1_macro_std": float(np.std(f1s)),
        "seeds": args.seeds,
        "per_seed": results,
    }

    logger.info(f"\n{'='*60}")
    logger.info("CENTRALIZED BASELINE SUMMARY")
    logger.info(f"  Accuracy: {summary['accuracy_mean']:.4f} +/- {summary['accuracy_std']:.4f}")
    logger.info(f"  F1 Macro: {summary['f1_macro_mean']:.4f} +/- {summary['f1_macro_std']:.4f}")
    logger.info(f"{'='*60}")

    # Save results
    os.makedirs("experiments/results", exist_ok=True)

    with open("experiments/results/baseline_centralized_non_dp.json", "w") as f:
        json.dump(summary, f, indent=2)

    with open("experiments/results/baseline_centralized_non_dp.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["seed", "test_accuracy", "test_f1_macro", "epochs_trained", "time_s"])
        writer.writeheader()
        for r in results:
            writer.writerow(r)

    logger.info("Saved to experiments/results/baseline_centralized_non_dp.{json,csv}")


if __name__ == "__main__":
    main()
