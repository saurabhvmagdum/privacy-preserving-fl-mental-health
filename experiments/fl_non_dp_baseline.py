"""
FL Non-DP Baseline
===================
Run FL training WITHOUT differential privacy to establish FL upper-bound.

Usage:
    python experiments/fl_non_dp_baseline.py --seeds 42 123 456 --device cuda
"""

import argparse
import csv
import json
import logging
import os
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from run_experiment import (load_config, setup_logging, set_seed,
                            run_data_pipeline, run_model_setup, run_fl_training)


def main():
    parser = argparse.ArgumentParser(description="FL non-DP baseline")
    parser.add_argument("--config", type=str, default="config/config.yaml")
    parser.add_argument("--device", type=str, default="cuda", choices=["cuda", "cpu"])
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 123, 456])
    parser.add_argument("--rounds", type=int, default=10)
    parser.add_argument("--max-samples", type=int, default=None)
    parser.add_argument("--reset", action="store_true", help="Clear checkpoint and start fresh")
    args = parser.parse_args()

    config = load_config(args.config)
    setup_logging(config["experiment"]["log_level"])
    logger = logging.getLogger("FLNonDPBaseline")

    config["privacy"]["enabled"] = False
    config["training"]["device"] = args.device
    config["fl"]["num_rounds"] = args.rounds
    if args.max_samples:
        config["_max_samples"] = args.max_samples

    # Checkpoint setup
    ckpt_dir = os.path.join("experiments", "results", "checkpoints")
    ckpt_file = os.path.join(ckpt_dir, "ckpt_fl_non_dp_baseline.json")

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
            logger.info(f"\nFL Non-DP Baseline: seed={seed} — SKIP (already completed)")
            results.append(checkpoint[ckpt_key])
            continue

        logger.info(f"\n{'='*60}")
        logger.info(f"FL Non-DP Baseline: seed={seed}, rounds={args.rounds}")
        logger.info(f"{'='*60}")

        config["experiment"]["seed"] = seed
        config["data"]["random_seed"] = seed
        set_seed(seed)

        data = run_data_pipeline(config)
        model, tokenizer = run_model_setup(config)

        import torch
        start_t = time.time()
        round_metrics = run_fl_training(config, data, model, tokenizer)
        elapsed = time.time() - start_t

        # Get best round
        best_round = max(round_metrics, key=lambda m: m["avg_accuracy"])

        result = {
            "seed": seed,
            "test_accuracy": best_round["avg_accuracy"],
            "test_f1_macro": best_round["avg_f1_macro"],
            "best_round": best_round["round"],
            "final_accuracy": round_metrics[-1]["avg_accuracy"],
            "final_f1_macro": round_metrics[-1]["avg_f1_macro"],
            "time_s": round(elapsed, 1),
            "round_history": [m["avg_accuracy"] for m in round_metrics],
        }
        results.append(result)

        # --- Checkpoint ---
        checkpoint[ckpt_key] = result
        save_ckpt()
        logger.info(f"  ✓ Checkpointed {ckpt_key}")

        logger.info(f"  Best: acc={result['test_accuracy']:.4f}, f1={result['test_f1_macro']:.4f} (round {result['best_round']})")

        del model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    # Aggregate
    accs = [r["test_accuracy"] for r in results]
    f1s = [r["test_f1_macro"] for r in results]

    summary = {
        "experiment": "fl_non_dp_baseline",
        "accuracy_mean": float(np.mean(accs)),
        "accuracy_std": float(np.std(accs)),
        "f1_macro_mean": float(np.mean(f1s)),
        "f1_macro_std": float(np.std(f1s)),
        "rounds": args.rounds,
        "seeds": args.seeds,
        "per_seed": results,
    }

    logger.info(f"\n{'='*60}")
    logger.info("FL NON-DP BASELINE SUMMARY")
    logger.info(f"  Accuracy: {summary['accuracy_mean']:.4f} +/- {summary['accuracy_std']:.4f}")
    logger.info(f"  F1 Macro: {summary['f1_macro_mean']:.4f} +/- {summary['f1_macro_std']:.4f}")
    logger.info(f"{'='*60}")

    os.makedirs("experiments/results", exist_ok=True)
    with open("experiments/results/fl_non_dp_baseline.json", "w") as f:
        json.dump(summary, f, indent=2)

    with open("experiments/results/fl_non_dp_baseline.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["seed", "test_accuracy", "test_f1_macro", "best_round", "time_s"])
        writer.writeheader()
        for r in results:
            writer.writerow({k: r[k] for k in ["seed", "test_accuracy", "test_f1_macro", "best_round", "time_s"]})

    logger.info("Saved to experiments/results/fl_non_dp_baseline.{json,csv}")


if __name__ == "__main__":
    main()
