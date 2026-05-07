"""
Epsilon Sweep Experiment
=========================
Runs FL training across multiple privacy budgets (ε values)
to generate privacy-utility trade-off curves.

Supports multi-seed runs for statistical reliability.

Usage:
    python experiments/epsilon_sweep.py
    python experiments/epsilon_sweep.py --max-samples 1000  # Fast CPU test
    python experiments/epsilon_sweep.py --seeds 42 123 456  # Multi-seed
"""

import argparse
import json
import logging
import os
import sys
import time

import yaml
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from run_experiment import (
    setup_logging, load_config, set_seed,
    run_data_pipeline, run_model_setup, run_fl_training,
)

logger = logging.getLogger("EpsilonSweep")

CKPT_DIR = os.path.join("experiments", "results", "checkpoints")
CKPT_FILE = os.path.join(CKPT_DIR, "ckpt_epsilon_sweep.json")


def _load_checkpoint():
    """Load checkpoint of completed runs."""
    if os.path.exists(CKPT_FILE):
        with open(CKPT_FILE, "r") as f:
            return json.load(f)
    return {}


def _save_checkpoint(ckpt: dict):
    """Save checkpoint to disk (atomic write)."""
    os.makedirs(CKPT_DIR, exist_ok=True)
    tmp = CKPT_FILE + ".tmp"
    with open(tmp, "w") as f:
        json.dump(ckpt, f, indent=2)
    os.replace(tmp, CKPT_FILE)


def run_sweep(config: dict, epsilons: list, rounds: int = 4, seeds: list = None):
    """Run FL training for each epsilon value (and optionally multiple seeds)."""
    if seeds is None:
        seeds = [config["experiment"]["seed"]]

    checkpoint = _load_checkpoint()
    results = []

    logger.info("=" * 60)
    logger.info("EPSILON SWEEP EXPERIMENT")
    logger.info(f"  ε values: {epsilons}")
    logger.info(f"  Seeds: {seeds}")
    logger.info(f"  Rounds per ε: {rounds}")
    logger.info("=" * 60)

    for epsilon in epsilons:
        logger.info(f"\n{'='*60}")
        logger.info(f"Running with ε = {epsilon}")
        logger.info(f"{'='*60}")

        seed_results = []

        for seed in seeds:
            ckpt_key = f"eps={epsilon}_seed={seed}"

            # --- Resume: skip completed runs ---
            if ckpt_key in checkpoint:
                logger.info(f"\n  --- Seed {seed} --- SKIP (already completed)")
                seed_results.append(checkpoint[ckpt_key])
                continue

            logger.info(f"\n  --- Seed {seed} ---")

            # Set seed
            set_seed(seed)
            config["experiment"]["seed"] = seed

            # Override epsilon and rounds
            config["privacy"]["target_epsilon"] = epsilon
            config["fl"]["num_rounds"] = rounds

            try:
                # Run data pipeline (re-run per seed for different partitioning)
                data = run_data_pipeline(config)

                # Load fresh model for each (ε, seed) pair
                model, tokenizer = run_model_setup(config)

                # Train
                round_metrics = run_fl_training(config, data, model, tokenizer)

                # Extract final metrics (test set metrics)
                final_acc = round_metrics[-1]["avg_accuracy"]
                final_loss = round_metrics[-1]["avg_loss"]
                final_f1 = round_metrics[-1]["avg_f1_macro"]
                best_acc = max(m["avg_accuracy"] for m in round_metrics)
                epsilon_spent = round_metrics[-1].get("epsilon_spent", float("inf"))

                run_result = {
                    "seed": seed,
                    "accuracy": final_acc,
                    "f1_macro": final_f1,
                    "best_accuracy": best_acc,
                    "loss": final_loss,
                    "epsilon_spent": epsilon_spent,
                    "round_history": [m["avg_accuracy"] for m in round_metrics],
                }
                seed_results.append(run_result)

                # --- Checkpoint: save immediately ---
                checkpoint[ckpt_key] = run_result
                _save_checkpoint(checkpoint)
                logger.info(f"  ✓ Checkpointed {ckpt_key}")

                logger.info(
                    f"  ε={epsilon}, seed={seed}: "
                    f"test_acc={final_acc:.4f}, test_f1={final_f1:.4f}, "
                    f"best={best_acc:.4f}, ε_spent={epsilon_spent:.4f}"
                )

            except Exception as e:
                logger.error(f"  Failed for ε={epsilon}, seed={seed}: {e}")
                import traceback
                traceback.print_exc()
                seed_results.append({
                    "seed": seed,
                    "accuracy": 0.0,
                    "best_accuracy": 0.0,
                    "loss": float("inf"),
                    "error": str(e),
                })

        # Aggregate across seeds
        valid_results = [r for r in seed_results if "error" not in r]

        if valid_results:
            accs = [r["accuracy"] for r in valid_results]
            f1s = [r.get("f1_macro", 0.0) for r in valid_results]
            mean_acc = float(np.mean(accs))
            std_acc = float(np.std(accs)) if len(accs) > 1 else 0.0
            mean_f1 = float(np.mean(f1s))
            std_f1 = float(np.std(f1s)) if len(f1s) > 1 else 0.0
        else:
            mean_acc = std_acc = mean_f1 = std_f1 = 0.0

        results.append({
            "epsilon": epsilon,
            "accuracy": mean_acc,
            "accuracy_std": std_acc,
            "f1_macro": mean_f1,
            "f1_macro_std": std_f1,
            "best_accuracy": max([r.get("best_accuracy", 0) for r in seed_results]),
            "loss": float(np.mean([r["loss"] for r in valid_results])) if valid_results else float("inf"),
            "rounds": rounds,
            "num_seeds": len(seeds),
            "per_seed_results": seed_results,
            # Use round history from first valid seed for backward compat
            "round_history": valid_results[0]["round_history"] if valid_results else [],
        })

        logger.info(
            f"\n  ε={epsilon} SUMMARY: "
            f"acc={mean_acc:.4f}±{std_acc:.4f}, f1={mean_f1:.4f}±{std_f1:.4f}"
        )

    return results


def main():
    parser = argparse.ArgumentParser(description="Epsilon Sweep")
    parser.add_argument(
        "--config", type=str, default="config/config.yaml",
    )
    parser.add_argument(
        "--epsilons", type=float, nargs="+",
        default=[1.0, 4.0, 8.0],
        help="Epsilon values to sweep",
    )
    parser.add_argument(
        "--rounds", type=int, default=5,
        help="Rounds per epsilon",
    )
    parser.add_argument(
        "--seeds", type=int, nargs="+",
        default=[42],
        help="Seeds for multi-seed runs (e.g. --seeds 42 123 456)",
    )
    parser.add_argument(
        "--max-samples", type=int, default=None,
        help="Limit samples for fast testing",
    )
    parser.add_argument(
        "--device", type=str, default="cpu",
    )
    parser.add_argument(
        "--reset", action="store_true",
        help="Clear checkpoint and start fresh",
    )
    args = parser.parse_args()

    config = load_config(args.config)
    setup_logging(config["experiment"]["log_level"])
    set_seed(config["experiment"]["seed"])

    config["training"]["device"] = args.device
    if args.max_samples:
        config["_max_samples"] = args.max_samples

    # Clear checkpoint if --reset
    if args.reset and os.path.exists(CKPT_FILE):
        os.remove(CKPT_FILE)
        logger.info("Checkpoint cleared.")

    results = run_sweep(config, args.epsilons, args.rounds, args.seeds)

    # Save results
    os.makedirs("experiments/results", exist_ok=True)
    output_path = "experiments/results/epsilon_sweep.json"
    with open(output_path, "w") as f:
        json.dump(results, f, indent=2)
    logger.info(f"\nSaved sweep results to {output_path}")

    # Print summary table
    print("\n" + "=" * 70)
    print("EPSILON SWEEP SUMMARY")
    print("=" * 70)
    print(f"{'eps':>8} | {'Accuracy':>12} | {'F1 Macro':>12} | {'Best Acc':>10} | {'Loss':>10}")
    print("-" * 70)
    for r in results:
        std_str = f"+/-{r.get('accuracy_std', 0):.4f}" if r.get("accuracy_std", 0) > 0 else "        "
        f1_std = f"+/-{r.get('f1_macro_std', 0):.4f}" if r.get("f1_macro_std", 0) > 0 else "        "
        print(
            f"{r['epsilon']:>8.1f} | "
            f"{r['accuracy']:>5.4f}{std_str} | "
            f"{r.get('f1_macro', 0):>5.4f}{f1_std} | "
            f"{r.get('best_accuracy', 0):>10.4f} | "
            f"{r['loss']:>10.4f}"
        )


if __name__ == "__main__":
    main()
