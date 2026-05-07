"""
Non-IID Data Partitioner
=========================
Splits data across FL clients using three strategies from the paper:
  1. Dirichlet distribution (α controls heterogeneity)
  2. Covariate shift (cluster by demographic attributes)
  3. Quantity skew (log-normal sample size distribution)
"""

import os
import json
import logging
from typing import Dict, List, Tuple, Optional

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


class DataPartitioner:
    """Partition a dataset across federated learning clients (non-IID)."""

    def __init__(self, config: dict):
        self.config = config
        part_cfg = config["partitioning"]
        self.num_clients = part_cfg["num_clients"]
        self.strategy = part_cfg["strategy"]
        self.alpha = part_cfg.get("dirichlet_alpha", 0.5)
        self.covariate_col = part_cfg.get("covariate_column", "Country")
        self.sigma = part_cfg.get("quantity_skew_sigma", 1.5)
        self.min_samples = part_cfg.get("min_samples_per_client", 100)
        self.seed = config["data"]["random_seed"]
        self.partitions_dir = config["paths"]["partitions_dir"]
        os.makedirs(self.partitions_dir, exist_ok=True)
        self.rng = np.random.default_rng(self.seed)

    # ==================================================================
    # Public API
    # ==================================================================

    def partition(
        self,
        df: pd.DataFrame,
        labels: Optional[np.ndarray] = None,
        strategy: Optional[str] = None,
    ) -> Dict[int, List[int]]:
        """
        Partition data indices across clients.

        Args:
            df: Full DataFrame
            labels: Label array (required for Dirichlet)
            strategy: Override strategy from config

        Returns:
            Dict mapping client_id → list of row indices
        """
        strat = strategy or self.strategy
        n = len(df)

        logger.info(
            f"Partitioning {n} samples across {self.num_clients} clients "
            f"using '{strat}' strategy"
        )

        if strat == "dirichlet":
            assert labels is not None, "Labels required for Dirichlet partitioning"
            partitions = self._dirichlet_partition(labels)
        elif strat == "covariate_shift":
            partitions = self._covariate_shift_partition(df)
        elif strat == "quantity_skew":
            partitions = self._quantity_skew_partition(n)
        else:
            raise ValueError(f"Unknown partitioning strategy: {strat}")

        # Ensure minimum samples per client
        partitions = self._enforce_minimum(partitions, n)

        # Log statistics
        self._log_partition_stats(partitions, labels)

        return partitions

    def save_partitions(
        self, partitions: Dict[int, List[int]], name: str = "partitions"
    ) -> str:
        """Save partition indices to JSON."""
        path = os.path.join(self.partitions_dir, f"{name}.json")
        # Convert numpy ints to Python ints for JSON serialization
        serializable = {
            str(k): [int(i) for i in v] for k, v in partitions.items()
        }
        with open(path, "w") as f:
            json.dump(serializable, f)
        logger.info(f"Saved partitions to {path}")
        return path

    def load_partitions(self, name: str = "partitions") -> Dict[int, List[int]]:
        """Load partition indices from JSON."""
        path = os.path.join(self.partitions_dir, f"{name}.json")
        with open(path, "r") as f:
            data = json.load(f)
        return {int(k): v for k, v in data.items()}

    # ==================================================================
    # Partitioning strategies
    # ==================================================================

    def _dirichlet_partition(self, labels: np.ndarray) -> Dict[int, List[int]]:
        """
        Dirichlet-based label distribution partition.
        
        Each client gets a proportion of each class drawn from
        Dir(α, α, ..., α). Lower α → more heterogeneous.
        """
        n_classes = len(np.unique(labels))
        partitions = {i: [] for i in range(self.num_clients)}

        for c in range(n_classes):
            class_indices = np.where(labels == c)[0]
            self.rng.shuffle(class_indices)

            # Draw proportions from Dirichlet
            proportions = self.rng.dirichlet(
                np.repeat(self.alpha, self.num_clients)
            )

            # Convert proportions to counts
            counts = (proportions * len(class_indices)).astype(int)
            # Fix rounding errors
            counts[-1] = len(class_indices) - counts[:-1].sum()

            # Assign
            idx = 0
            for client_id in range(self.num_clients):
                end = idx + counts[client_id]
                partitions[client_id].extend(class_indices[idx:end].tolist())
                idx = end

        return partitions

    def _covariate_shift_partition(self, df: pd.DataFrame) -> Dict[int, List[int]]:
        """
        Covariate shift partition: cluster by a demographic attribute.
        
        Groups data by a categorical column (e.g., Country, Occupation)
        and distributes groups across clients.
        """
        col = self.covariate_col
        if col not in df.columns:
            logger.warning(
                f"Column '{col}' not found, falling back to Dirichlet"
            )
            return self._dirichlet_partition(df.index.values)

        groups = df.groupby(col).groups
        group_names = list(groups.keys())
        self.rng.shuffle(group_names)

        partitions = {i: [] for i in range(self.num_clients)}

        # Round-robin assign groups to clients
        for g_idx, g_name in enumerate(group_names):
            client_id = g_idx % self.num_clients
            partitions[client_id].extend(groups[g_name].tolist())

        return partitions

    def _quantity_skew_partition(self, n: int) -> Dict[int, List[int]]:
        """
        Quantity skew partition: log-normal sample size distribution.
        
        Each client gets a different number of samples drawn from
        a log-normal distribution (mimics real-world size imbalance).
        """
        # Draw sizes from log-normal
        raw_sizes = self.rng.lognormal(
            mean=0, sigma=self.sigma, size=self.num_clients
        )
        proportions = raw_sizes / raw_sizes.sum()
        counts = (proportions * n).astype(int)
        counts[-1] = n - counts[:-1].sum()

        # Shuffle all indices
        all_indices = np.arange(n)
        self.rng.shuffle(all_indices)

        partitions = {}
        idx = 0
        for client_id in range(self.num_clients):
            end = idx + counts[client_id]
            partitions[client_id] = all_indices[idx:end].tolist()
            idx = end

        return partitions

    # ==================================================================
    # Helpers
    # ==================================================================

    def _enforce_minimum(
        self, partitions: Dict[int, List[int]], n: int
    ) -> Dict[int, List[int]]:
        """Ensure every client has at least min_samples."""
        for client_id, indices in partitions.items():
            if len(indices) < self.min_samples:
                # Pad with random samples (with replacement)
                needed = self.min_samples - len(indices)
                extra = self.rng.choice(n, size=needed, replace=True).tolist()
                partitions[client_id] = indices + extra
        return partitions

    def _log_partition_stats(
        self,
        partitions: Dict[int, List[int]],
        labels: Optional[np.ndarray] = None,
    ):
        """Log partition size and label distribution statistics."""
        sizes = [len(v) for v in partitions.values()]
        logger.info(
            f"  Partition sizes: min={min(sizes)}, max={max(sizes)}, "
            f"mean={np.mean(sizes):.0f}, std={np.std(sizes):.0f}"
        )

        if labels is not None:
            for client_id, indices in sorted(partitions.items()):
                client_labels = labels[indices] if isinstance(labels, np.ndarray) else [labels.iloc[i] for i in indices]
                unique, counts = np.unique(client_labels, return_counts=True)
                dist = {int(u): int(c) for u, c in zip(unique, counts)}
                logger.debug(f"  Client {client_id}: {len(indices)} samples, labels={dist}")


if __name__ == "__main__":
    import yaml

    logging.basicConfig(level=logging.INFO)
    with open("config/config.yaml", "r") as f:
        cfg = yaml.safe_load(f)

    from preprocessing import DataPreprocessor

    preprocessor = DataPreprocessor(cfg)
    primary_df, _ = preprocessor.run()

    partitioner = DataPartitioner(cfg)
    labels = primary_df["label"].values

    # Test each strategy
    for strat in ["dirichlet", "quantity_skew"]:
        print(f"\n=== {strat.upper()} ===")
        parts = partitioner.partition(primary_df, labels=labels, strategy=strat)
        partitioner.save_partitions(parts, name=f"primary_{strat}")
        for cid, idxs in sorted(parts.items()):
            print(f"  Client {cid}: {len(idxs)} samples")
