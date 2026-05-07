"""
Layer Freezing Ablation Study
==============================
Run DP-FL experiments with different numbers of frozen layers.

Grid:
  freeze_layers x {0, 4, 6}
  epsilon x {2.0, 8.0}
  seeds x {42, 123, 456}

Usage:
    python experiments/ablation_freezing.py --device cuda
    python experiments/ablation_freezing.py --device cuda --max-samples 1000  # quick test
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
    parser = argparse.ArgumentParser(description="Layer freezing ablation")
    parser.add_argument("--config", type=str, default="config/config.yaml")
    parser.add_argument("--device", type=str, default="cuda", choices=["cuda", "cpu"])
    parser.add_argument("--freeze-layers-list", type=int, nargs="+", default=[0, 4, 6])
    parser.add_argument("--epsilons", type=float, nargs="+", default=[2.0, 8.0])
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 123, 456])
    parser.add_argument("--rounds", type=int, default=10)
    parser.add_argument("--max-samples", type=int, default=None)
    parser.add_argument("--reset", action="store_true", help="Clear checkpoint and start fresh")
    args = parser.parse_args()

    config = load_config(args.config)
    setup_logging(config["experiment"]["log_level"])
    logger = logging.getLogger("AblationFreezing")

    config["training"]["device"] = args.device
    config["fl"]["num_rounds"] = args.rounds
    config["privacy"]["enabled"] = True
    if args.max_samples:
        config["_max_samples"] = args.max_samples

    # Checkpoint setup
    ckpt_dir = os.path.join("experiments", "results", "checkpoints")
    ckpt_file = os.path.join(ckpt_dir, "ckpt_ablation_freezing.json")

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

    all_results = []
    total_runs = len(args.freeze_layers_list) * len(args.epsilons) * len(args.seeds)
    run_idx = 0

    for freeze in args.freeze_layers_list:
        for eps in args.epsilons:
            seed_results = []
            for seed in args.seeds:
                run_idx += 1
                ckpt_key = f"freeze={freeze}_eps={eps}_seed={seed}"

                # --- Resume: skip completed runs ---
                if ckpt_key in checkpoint:
                    logger.info(f"\nRun {run_idx}/{total_runs}: freeze={freeze}, eps={eps}, seed={seed} — SKIP")
                    seed_results.append(checkpoint[ckpt_key])
                    all_results.append(checkpoint[ckpt_key])
                    continue

                logger.info(f"\n{'='*60}")
                logger.info(f"Run {run_idx}/{total_runs}: freeze={freeze}, eps={eps}, seed={seed}")
                logger.info(f"{'='*60}")

                config["model"]["freeze_layers"] = freeze
                config["privacy"]["target_epsilon"] = eps
                config["experiment"]["seed"] = seed
                config["data"]["random_seed"] = seed
                set_seed(seed)

                data = run_data_pipeline(config)
                model, tokenizer = run_model_setup(config)

                import torch
                start_t = time.time()
                round_metrics = run_fl_training(config, data, model, tokenizer)
                elapsed = time.time() - start_t

                best_round = max(round_metrics, key=lambda m: m["avg_accuracy"])

                result = {
                    "freeze_layers": freeze,
                    "epsilon": eps,
                    "seed": seed,
                    "test_accuracy": best_round["avg_accuracy"],
                    "test_f1_macro": best_round["avg_f1_macro"],
                    "best_round": best_round["round"],
                    "epsilon_spent": best_round["epsilon_spent"],
                    "time_s": round(elapsed, 1),
                }
                seed_results.append(result)
                all_results.append(result)

                # --- Checkpoint ---
                checkpoint[ckpt_key] = result
                save_ckpt()
                logger.info(f"  ✓ Checkpointed {ckpt_key}")

                logger.info(f"  -> acc={result['test_accuracy']:.4f}, f1={result['test_f1_macro']:.4f}")

                del model
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()

            # Summarize this (freeze, eps) combo
            accs = [r["test_accuracy"] for r in seed_results]
            f1s = [r["test_f1_macro"] for r in seed_results]
            logger.info(
                f"\n  SUMMARY freeze={freeze}, eps={eps}: "
                f"acc={np.mean(accs):.4f}+/-{np.std(accs):.4f}, "
                f"f1={np.mean(f1s):.4f}+/-{np.std(f1s):.4f}"
            )

    # Save all results
    os.makedirs("experiments/results", exist_ok=True)

    with open("experiments/results/ablation_freezing_all.json", "w") as f:
        json.dump(all_results, f, indent=2)

    # Create summary CSV (aggregated per freeze x eps)
    summary_rows = []
    for freeze in args.freeze_layers_list:
        for eps in args.epsilons:
            runs = [r for r in all_results if r["freeze_layers"] == freeze and r["epsilon"] == eps]
            accs = [r["test_accuracy"] for r in runs]
            f1s = [r["test_f1_macro"] for r in runs]
            summary_rows.append({
                "freeze_layers": freeze,
                "epsilon": eps,
                "accuracy_mean": round(np.mean(accs), 4),
                "accuracy_std": round(np.std(accs), 4),
                "f1_macro_mean": round(np.mean(f1s), 4),
                "f1_macro_std": round(np.std(f1s), 4),
                "num_seeds": len(runs),
            })

    with open("experiments/results/ablation_freezing_summary.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=summary_rows[0].keys())
        writer.writeheader()
        writer.writerows(summary_rows)

    logger.info("\nSaved to experiments/results/ablation_freezing_summary.csv")
    logger.info("Saved to experiments/results/ablation_freezing_all.json")


if __name__ == "__main__":
    main()
