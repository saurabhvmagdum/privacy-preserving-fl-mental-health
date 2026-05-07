"""
Adaptive Noise Scheduler
==========================
Schedules noise multiplier across FL rounds for optimal
privacy-utility trade-off. Three strategies from the paper:
  1. Uniform: constant σ across all rounds
  2. Early-heavy: more noise early, less later (warm-up dampening)
  3. Late-heavy: less noise early, more later (budget preservation)
"""

import logging
import math
from typing import List

import numpy as np

logger = logging.getLogger(__name__)


class NoiseScheduler:
    """Schedules noise multiplier σ across FL rounds."""

    def __init__(self, config: dict):
        priv_cfg = config["privacy"]
        fl_cfg = config["fl"]

        self.schedule_type = priv_cfg.get("noise_schedule", "uniform")
        self.num_rounds = fl_cfg["num_rounds"]
        self.target_epsilon = priv_cfg["target_epsilon"]
        self.target_delta = priv_cfg["target_delta"]
        self.base_sigma = priv_cfg.get("noise_multiplier", None)

        # If noise_multiplier is None, compute from target epsilon
        # Using σ ≈ √(2·ln(1.25/δ)) / ε as a reasonable default
        if self.base_sigma is None:
            self.base_sigma = math.sqrt(2 * math.log(1.25 / self.target_delta)) / self.target_epsilon
            logger.info(f"Auto-computed base σ={self.base_sigma:.4f} from ε={self.target_epsilon}")

        # Pre-compute schedule
        self._schedule = self._build_schedule()
        logger.info(
            f"Noise schedule '{self.schedule_type}': "
            f"σ range [{min(self._schedule):.4f}, {max(self._schedule):.4f}]"
        )

    def get_sigma(self, round_number: int) -> float:
        """
        Get noise multiplier for a specific round.
        
        Args:
            round_number: 1-indexed FL round number
            
        Returns:
            Noise multiplier σ for this round
        """
        idx = min(round_number - 1, len(self._schedule) - 1)
        return self._schedule[idx]

    def get_all_sigmas(self) -> List[float]:
        """Get full noise schedule."""
        return list(self._schedule)

    # ==================================================================
    # Schedule builders
    # ==================================================================

    def _build_schedule(self) -> np.ndarray:
        """Build the noise schedule based on strategy."""
        if self.schedule_type == "uniform":
            return self._uniform_schedule()
        elif self.schedule_type == "early_heavy":
            return self._early_heavy_schedule()
        elif self.schedule_type == "late_heavy":
            return self._late_heavy_schedule()
        else:
            logger.warning(
                f"Unknown schedule '{self.schedule_type}', falling back to uniform"
            )
            return self._uniform_schedule()

    def _uniform_schedule(self) -> np.ndarray:
        """Constant noise across all rounds."""
        return np.full(self.num_rounds, self.base_sigma)

    def _early_heavy_schedule(self) -> np.ndarray:
        """
        More noise early, less later.
        
        Rationale: In early rounds, model updates have higher variance;
        adding more noise here has less impact on utility while preserving
        more budget for later fine-tuning rounds.
        
        σ(t) = σ_base * (1 + α * (1 - t/T))
        where α = 0.5 (50% more noise at start, 50% less at end)
        """
        alpha = 0.5
        schedule = np.array([
            self.base_sigma * (1 + alpha * (1 - t / self.num_rounds))
            for t in range(self.num_rounds)
        ])
        # Normalize to maintain total privacy budget
        schedule = schedule * (self.base_sigma * self.num_rounds / schedule.sum())
        return schedule

    def _late_heavy_schedule(self) -> np.ndarray:
        """
        Less noise early, more later.
        
        Rationale: Let the model converge quickly in early rounds
        (less noise = better gradients), then add more noise in
        later rounds when gradient magnitudes are smaller anyway.
        
        σ(t) = σ_base * (1 + α * t/T)
        """
        alpha = 0.5
        schedule = np.array([
            self.base_sigma * (1 + alpha * t / self.num_rounds)
            for t in range(self.num_rounds)
        ])
        schedule = schedule * (self.base_sigma * self.num_rounds / schedule.sum())
        return schedule


if __name__ == "__main__":
    import yaml

    logging.basicConfig(level=logging.INFO)
    with open("config/config.yaml", "r") as f:
        cfg = yaml.safe_load(f)

    for sched_type in ["uniform", "early_heavy", "late_heavy"]:
        cfg["privacy"]["noise_schedule"] = sched_type
        scheduler = NoiseScheduler(cfg)
        sigmas = scheduler.get_all_sigmas()
        print(f"\n{sched_type}: first={sigmas[0]:.4f}, mid={sigmas[24]:.4f}, last={sigmas[-1]:.4f}")
