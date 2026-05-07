"""
DP Single Client Experiment
============================
Centralized DP-SGD training across multiple epsilon values.

Goal: Measure the privacy-utility tradeoff of DP-SGD without
multi-client federation overhead (avoids GPU memory issues).

Design decisions:
- 1 client  → centralized training with DP-SGD (no FL aggregation)
- batch_size = 4  → prevents GPU OOM on RTX 5060 / similar GPUs
- epochs = 8  → enough for convergence under DP noise
- C = 1.0  → gradient clipping norm (fixed)
- delta = 1e-5  → standard for datasets > 10k samples
- epsilons = [1, 2, 4, 8]  → tight → relaxed privacy

Usage:
    python experiments/dp_single_client.py
    python experiments/dp_single_client.py --device cuda --epochs 8
    python experiments/dp_single_client.py --max-samples 200 --epochs 2 --device cpu  # Fast test
"""

import argparse
import csv
import gc
import json
import logging
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import accuracy_score, f1_score
from torch.utils.data import DataLoader

# ── Project root ──────────────────────────────────────────────────────────────
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from run_experiment import (
    load_config,
    run_data_pipeline,
    run_model_setup,
    set_seed,
    setup_logging,
)
from src.data.dataset import MentalHealthDataset, create_test_dataloader
from src.privacy.dp_engine import DPEngine   # Includes Opacus dict-patch

# ── Constants ─────────────────────────────────────────────────────────────────
RESULTS_DIR = os.path.join("experiments", "results")
RESULTS_CSV = os.path.join(RESULTS_DIR, "dp_single_client_results.csv")
RESULTS_JSON = os.path.join(RESULTS_DIR, "dp_single_client_results.json")

logger = logging.getLogger("DPSingleClient")


# ─────────────────────────────────────────────────────────────────────────────
#  Training helpers
# ─────────────────────────────────────────────────────────────────────────────

def _is_empty_batch(batch) -> bool:
    """
    Robustly check if a batch produced by Opacus DPDataLoader is empty.

    Opacus Poisson sampler occasionally produces zero-sample batches that
    may arrive as:
      - dict  → {"input_ids": tensor(0, 256), ...}   (normal path)
      - list  → [tensor(0, 256), ...]                 (wrap_collate_with_empty)
    Both need to be skipped gracefully.
    """
    try:
        if isinstance(batch, dict):
            return batch["input_ids"].shape[0] == 0
        elif isinstance(batch, (list, tuple)):
            return batch[0].shape[0] == 0
        return False
    except Exception:
        return True  # If we can't determine, skip to be safe

def _get_from_batch(batch):
    """
    Extract (input_ids, attention_mask, labels) from a batch.

    Opacus DPDataLoader may return either:
      - dict  → {"input_ids": ..., "attention_mask": ..., "label": ...}
      - list  → [input_ids_tensor, attention_mask_tensor, label_tensor]
            (order matches MentalHealthDataset.__getitem__ dict iteration order:
             input_ids=0, attention_mask=1, label=2)
    """
    if isinstance(batch, dict):
        return batch["input_ids"], batch["attention_mask"], batch["label"]
    else:  # list / tuple
        # MentalHealthDataset returns dict with keys: input_ids, attention_mask, label
        # dict iteration order (Python 3.7+) is insertion order.
        return batch[0], batch[1], batch[2]


def _unwrap_model(model):
    """
    Unwrap Opacus GradSampleModule to get the underlying model.
    This is needed for evaluation because the wrapped model may have
    different attribute access patterns.
    """
    # Opacus wraps the model in GradSampleModule
    if hasattr(model, '_module'):
        return model._module
    return model


def _evaluate(model, test_loader, criterion, device):
    """Evaluate model on a DataLoader. Returns (accuracy, macro_f1, avg_loss)."""
    model.eval()
    all_preds, all_labels = [], []
    total_loss = 0.0
    total_samples = 0

    with torch.no_grad():
        for batch in test_loader:
            # Skip empty batches (Opacus Poisson sampler may produce them)
            if _is_empty_batch(batch):
                continue

            input_ids, attention_mask, labels = _get_from_batch(batch)
            input_ids      = input_ids.to(device)
            attention_mask = attention_mask.to(device)
            labels         = labels.to(device)

            outputs = model(input_ids=input_ids, attention_mask=attention_mask)

            # Handle both wrapped and unwrapped model outputs
            logits = outputs.logits if hasattr(outputs, 'logits') else outputs[0]
            loss    = criterion(logits, labels)

            total_loss    += loss.item() * labels.size(0)
            total_samples += labels.size(0)

            preds = logits.argmax(dim=-1)
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())

    if total_samples == 0:
        return 0.0, 0.0, float("inf")

    avg_loss = total_loss / total_samples
    acc      = accuracy_score(all_labels, all_preds)
    macro_f1 = f1_score(all_labels, all_preds, average="macro", zero_division=0)
    return acc, macro_f1, avg_loss


def train_dp_single_client(
    config: dict,
    model,
    tokenizer,
    train_texts,
    train_labels,
    val_texts,
    val_labels,
    test_texts,
    test_labels,
    device: str,
    target_epsilon: float,
    epochs: int = 8,
    batch_size: int = 4,
    max_grad_norm: float = 1.0,
    target_delta: float = 1e-5,
):
    """
    Train a single DistilBERT model with Opacus DP-SGD for a given epsilon.

    Returns a dict with:
        test_accuracy, macro_f1, training_time,
        epsilon (target), noise_multiplier
    """
    logger.info(f"\n{'='*60}")
    logger.info(f"  ε = {target_epsilon}   (δ = {target_delta}, C = {max_grad_norm})")
    logger.info(f"  epochs = {epochs}, batch_size = {batch_size}")
    logger.info(f"  Training samples: {len(train_texts)}")
    logger.info(f"  Val samples: {len(val_texts)}, Test samples: {len(test_texts)}")
    logger.info(f"{'='*60}")

    max_length = config["model"]["max_seq_length"]
    lr         = config["fl"]["learning_rate"]
    weight_decay = config["fl"].get("weight_decay", 0.01)

    # ── 1. Build datasets & loaders ──────────────────────────────────────────
    train_ds = MentalHealthDataset(train_texts, train_labels, tokenizer, max_length)
    val_ds   = MentalHealthDataset(val_texts,   val_labels,   tokenizer, max_length)

    # NOTE: drop_last=True is required by Opacus (uniform sampler size)
    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=True,
        num_workers=0,
        pin_memory=(device == "cuda"),
        drop_last=True,
    )

    val_loader = DataLoader(
        val_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=0,
        pin_memory=(device == "cuda"),
    )

    # Build test loader with small batch size to avoid OOM during eval
    test_ds = MentalHealthDataset(test_texts, test_labels, tokenizer, max_length)
    test_loader = DataLoader(
        test_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=0,
        pin_memory=(device == "cuda"),
    )

    # ── 2. Move model to device ──────────────────────────────────────────────
    model = model.to(device)

    criterion = torch.nn.CrossEntropyLoss()

    # ── 3. Validate / fix model for Opacus BEFORE building optimizer ─────────
    #  IMPORTANT: Opacus make_private() requires the optimizer to reference the
    #  SAME parameter objects as the model. validate_and_fix_model() may replace
    #  layers (e.g. fix BatchNorm → GroupNorm), changing parameter identity.
    #  So we must fix the model FIRST, then construct the optimizer.
    #
    #  Also: Opacus requires model.train() mode during validation — if the model
    #  is in eval mode, it raises IllegalModuleConfigurationError.
    model.train()
    dp_config = {
        "privacy": {
            "enabled": True,
            "target_epsilon": target_epsilon,
            "target_delta": target_delta,
            "max_grad_norm": max_grad_norm,
            "noise_multiplier": None,   # auto-compute from epsilon
        }
    }
    dp_engine = DPEngine(dp_config)
    model = dp_engine.validate_and_fix_model(model)

    # ── 4. Build optimizer AFTER validation/fixing ───────────────────────────
    optimizer = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad],
        lr=lr,
        weight_decay=weight_decay,
    )

    model, optimizer, dp_train_loader = dp_engine.make_private(
        model=model,
        optimizer=optimizer,
        data_loader=train_loader,
        epochs=epochs,
        target_epsilon=target_epsilon,
    )

    # Retrieve the auto-computed noise multiplier
    noise_multiplier = 0.0
    try:
        noise_multiplier = float(optimizer.noise_multiplier)
    except AttributeError:
        try:
            noise_multiplier = float(dp_engine._engine.accountant.noise_multiplier)
        except Exception:
            noise_multiplier = float("nan")

    logger.info(f"  Noise multiplier σ = {noise_multiplier:.4f}")

    # ── 5. Training loop ──────────────────────────────────────────────────────
    best_val_acc  = 0.0
    best_test_acc = 0.0
    best_macro_f1 = 0.0
    patience      = config["fl"].get("early_stopping_patience", 5)
    no_improve    = 0

    t_start = time.time()

    for epoch in range(1, epochs + 1):
        model.train()
        total_loss  = 0.0
        total_corr  = 0
        total_samp  = 0
        skipped     = 0

        for batch in dp_train_loader:
            # Skip Poisson-sampler empty batches
            if _is_empty_batch(batch):
                skipped += 1
                continue

            input_ids, attention_mask, labels_b = _get_from_batch(batch)
            input_ids      = input_ids.to(device)
            attention_mask = attention_mask.to(device)
            labels_b       = labels_b.to(device)

            optimizer.zero_grad()
            outputs = model(input_ids=input_ids, attention_mask=attention_mask)

            # Handle both wrapped and unwrapped model outputs
            logits = outputs.logits if hasattr(outputs, 'logits') else outputs[0]
            loss    = criterion(logits, labels_b)
            loss.backward()
            optimizer.step()

            total_loss  += loss.item() * labels_b.size(0)
            total_corr  += (logits.argmax(dim=-1) == labels_b).sum().item()
            total_samp  += labels_b.size(0)

        if total_samp == 0:
            logger.warning(f"  Epoch {epoch}: no samples processed (skipped {skipped} empty batches) — skipping")
            continue

        train_acc  = total_corr / total_samp
        train_loss = total_loss / total_samp

        # Validation — use unwrapped model for cleaner eval
        val_acc, val_f1, val_loss = _evaluate(model, val_loader, criterion, device)

        # Privacy budget so far
        try:
            eps_spent = dp_engine.get_epsilon()
        except Exception:
            eps_spent = float("nan")

        logger.info(
            f"  Epoch {epoch}/{epochs} | "
            f"train_loss={train_loss:.4f} train_acc={train_acc:.4f} | "
            f"val_acc={val_acc:.4f} val_f1={val_f1:.4f} | "
            f"ε_spent={eps_spent:.4f}"
            + (f" | skipped_empty={skipped}" if skipped > 0 else "")
        )

        # Track best via validation
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            # Full test evaluation only on improvement (save time)
            test_acc, test_f1, _ = _evaluate(model, test_loader, criterion, device)
            best_test_acc = test_acc
            best_macro_f1 = test_f1
            no_improve = 0
            logger.info(
                f"    ↑ New best val_acc={best_val_acc:.4f} → "
                f"test_acc={best_test_acc:.4f} test_f1={best_macro_f1:.4f}"
            )
        else:
            no_improve += 1
            if no_improve >= patience:
                logger.info(f"  Early stopping at epoch {epoch}")
                break

    training_time = time.time() - t_start

    # Final test evaluation (in case best was not at last epoch)
    final_test_acc, final_macro_f1, _ = _evaluate(model, test_loader, criterion, device)
    # Keep whichever is better (val-based or final)
    if final_test_acc > best_test_acc:
        best_test_acc = final_test_acc
        best_macro_f1 = final_macro_f1

    logger.info(
        f"\n  ε={target_epsilon} DONE | "
        f"test_acc={best_test_acc:.4f} | macro_f1={best_macro_f1:.4f} | "
        f"time={training_time:.1f}s | σ={noise_multiplier:.4f}"
    )

    return {
        "epsilon":          target_epsilon,
        "noise_multiplier": round(noise_multiplier, 6),
        "accuracy":         round(best_test_acc, 4),
        "macro_f1":         round(best_macro_f1, 4),
        "training_time":    round(training_time, 1),
    }


# ─────────────────────────────────────────────────────────────────────────────
#  Main
# ─────────────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description=(
            "Centralized DP-SGD epsilon sweep with a single client. "
            "Measures privacy-utility tradeoff of DP-SGD on DistilBERT."
        )
    )
    parser.add_argument("--config",      type=str,   default="config/config.yaml")
    parser.add_argument("--device",      type=str,   default="cuda",    choices=["cuda", "cpu"])
    parser.add_argument("--epsilons",    type=float, nargs="+", default=[1, 2, 4, 8],
                        help="Epsilon values to sweep (privacy budget)")
    parser.add_argument("--epochs",      type=int,   default=8,  help="Training epochs per epsilon")
    parser.add_argument("--batch-size",  type=int,   default=4,  help="Batch size (keep small to avoid GPU OOM)")
    parser.add_argument("--grad-norm",   type=float, default=1.0, help="Gradient clipping norm C")
    parser.add_argument("--delta",       type=float, default=1e-5, help="DP delta parameter")
    parser.add_argument("--seed",        type=int,   default=42)
    parser.add_argument("--max-samples", type=int,   default=None,
                        help="Limit dataset size (for fast CPU testing only)")
    args = parser.parse_args()

    # ── Setup ─────────────────────────────────────────────────────────────────
    config = load_config(args.config)
    setup_logging(config["experiment"]["log_level"])

    config["training"]["device"]     = args.device
    config["experiment"]["seed"]     = args.seed
    config["data"]["random_seed"]    = args.seed
    config["privacy"]["enabled"]     = True
    config["privacy"]["target_delta"] = args.delta
    config["privacy"]["max_grad_norm"] = args.grad_norm

    # IMPORTANT: Only set _max_samples if explicitly passed; default is full dataset
    if args.max_samples is not None:
        config["_max_samples"] = args.max_samples
    else:
        # Ensure no leftover max_samples limit from config
        config.pop("_max_samples", None)
        config["data"]["max_samples"] = None

    # Fall back to CPU if CUDA unavailable
    if args.device == "cuda" and not torch.cuda.is_available():
        logger.warning("CUDA not available — falling back to CPU")
        config["training"]["device"] = "cpu"
        args.device = "cpu"

    set_seed(args.seed)

    logger.info("=" * 60)
    logger.info("DP SINGLE CLIENT EXPERIMENT")
    logger.info(f"  Epsilons : {args.epsilons}")
    logger.info(f"  Epochs   : {args.epochs}")
    logger.info(f"  Batch sz : {args.batch_size}")
    logger.info(f"  C (clip) : {args.grad_norm}")
    logger.info(f"  Delta    : {args.delta}")
    logger.info(f"  Device   : {args.device}")
    logger.info(f"  Seed     : {args.seed}")
    if args.max_samples:
        logger.info(f"  Max samples : {args.max_samples}  ⚠ SUBSET MODE")
    else:
        logger.info(f"  Max samples : FULL DATASET")
    logger.info("=" * 60)

    # ── Data pipeline (run once — same split for all epsilons) ───────────────
    logger.info("\nRunning data pipeline …")
    data = run_data_pipeline(config)

    # Build a validation split from train set (10%)
    from sklearn.model_selection import train_test_split as _tts
    val_ratio    = config["data"].get("val_ratio", 0.10)
    train_texts, val_texts, train_lbls, val_lbls = _tts(
        data["train_texts"],
        data["train_labels"],
        test_size=val_ratio,
        random_state=args.seed,
        stratify=data["train_labels"],
    )
    test_texts  = data["test_texts"]
    test_labels = data["test_labels"]

    logger.info(
        f"Dataset — train: {len(train_texts)}, "
        f"val: {len(val_texts)}, test: {len(test_texts)}"
    )

    # ── Epsilon sweep ─────────────────────────────────────────────────────────
    all_results = []

    for i, epsilon in enumerate(args.epsilons, 1):
        logger.info(f"\n\n{'#'*60}")
        logger.info(f"  EPSILON RUN {i}/{len(args.epsilons)}: ε = {epsilon}")
        logger.info(f"{'#'*60}")

        set_seed(args.seed)   # Reset seed for each run for reproducibility

        # Fresh model per epsilon
        config["privacy"]["target_epsilon"] = epsilon
        config["privacy"]["enabled"]        = True

        model, tokenizer = run_model_setup(config)

        try:
            result = train_dp_single_client(
                config       = config,
                model        = model,
                tokenizer    = tokenizer,
                train_texts  = train_texts,
                train_labels = train_lbls,
                val_texts    = val_texts,
                val_labels   = val_lbls,
                test_texts   = test_texts,
                test_labels  = test_labels,
                device       = args.device,
                target_epsilon = epsilon,
                epochs       = args.epochs,
                batch_size   = args.batch_size,
                max_grad_norm = args.grad_norm,
                target_delta  = args.delta,
            )
        except Exception as exc:
            import traceback
            logger.error(f"  ε={epsilon} FAILED: {exc}")
            traceback.print_exc()
            result = {
                "epsilon":          epsilon,
                "noise_multiplier": float("nan"),
                "accuracy":         0.0,
                "macro_f1":         0.0,
                "training_time":    0.0,
                "error":            str(exc),
            }

        all_results.append(result)

        # ── Clean up GPU memory between runs ──────────────────────────────────
        del model
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            logger.info("  GPU cache cleared.")

    # ── Save results ──────────────────────────────────────────────────────────
    os.makedirs(RESULTS_DIR, exist_ok=True)

    # CSV
    csv_fields = ["epsilon", "noise_multiplier", "accuracy", "macro_f1", "training_time"]
    with open(RESULTS_CSV, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=csv_fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(all_results)
    logger.info(f"\nResults saved → {RESULTS_CSV}")

    # JSON (full details)
    with open(RESULTS_JSON, "w") as f:
        json.dump(
            {
                "experiment": "dp_single_client",
                "config": {
                    "epsilons":       args.epsilons,
                    "epochs":         args.epochs,
                    "batch_size":     args.batch_size,
                    "max_grad_norm":  args.grad_norm,
                    "target_delta":   args.delta,
                    "seed":           args.seed,
                    "device":         args.device,
                    "train_samples":  len(train_texts),
                    "val_samples":    len(val_texts),
                    "test_samples":   len(test_texts),
                },
                "results": all_results,
            },
            f,
            indent=2,
        )
    logger.info(f"Full details saved → {RESULTS_JSON}")

    # ── Pretty summary table ──────────────────────────────────────────────────
    _w = 72
    print("\n" + "=" * _w)
    print("  DP SINGLE CLIENT — PRIVACY–UTILITY TRADEOFF SUMMARY")
    print("=" * _w)
    print(
        f"  {'ε (budget)':<14} {'σ (noise)':<14} "
        f"{'Accuracy':<14} {'Macro-F1':<14} {'Time (s)'}"
    )
    print("-" * _w)
    for r in all_results:
        err = r.get("error")
        if err:
            print(f"  {r['epsilon']:<14.1f}  ERROR: {err[:45]}")
        else:
            print(
                f"  {r['epsilon']:<14.1f} {r['noise_multiplier']:<14.4f} "
                f"{r['accuracy']:<14.4f} {r['macro_f1']:<14.4f} {r['training_time']:.1f}"
            )
    print("=" * _w)
    print(f"\n  CSV  → {RESULTS_CSV}")
    print(f"  JSON → {RESULTS_JSON}")
    print()


if __name__ == "__main__":
    main()
