"""
PyTorch Dataset & DataLoader Module
====================================
Provides MentalHealthDataset (PyTorch Dataset) that tokenizes
serialized text and returns input_ids, attention_mask, label.
"""

import logging
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
from transformers import DistilBertTokenizerFast

logger = logging.getLogger(__name__)


class MentalHealthDataset(Dataset):
    """
    PyTorch Dataset for tokenized mental health text data.

    Each sample returns:
        - input_ids: (max_seq_length,) token IDs
        - attention_mask: (max_seq_length,) binary mask
        - label: integer class label (0-6) or float regression target
    """

    def __init__(
        self,
        texts: List[str],
        labels: List,
        tokenizer: DistilBertTokenizerFast,
        max_length: int = 256,
        regression: bool = False,
    ):
        """
        Args:
            texts: List of serialized text strings
            labels: List of integer labels or float regression targets
            tokenizer: HuggingFace tokenizer
            max_length: Maximum sequence length for tokenization
            regression: If True, labels are treated as float targets
        """
        self.texts = texts
        self.labels = labels
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.regression = regression

        assert len(texts) == len(labels), (
            f"texts ({len(texts)}) and labels ({len(labels)}) must match"
        )

    def __len__(self) -> int:
        return len(self.texts)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        text = self.texts[idx]
        label = self.labels[idx]

        # Tokenize
        encoding = self.tokenizer(
            text,
            max_length=self.max_length,
            padding="max_length",
            truncation=True,
            return_tensors="pt",
        )

        item = {
            "input_ids": encoding["input_ids"].squeeze(0),
            "attention_mask": encoding["attention_mask"].squeeze(0),
        }

        if self.regression:
            item["label"] = torch.tensor(label, dtype=torch.float32)
        else:
            item["label"] = torch.tensor(label, dtype=torch.long)

        return item


class DualTargetDataset(Dataset):
    """
    Dataset for dual regression targets (GAD-7 Anxiety + PHQ-9 Depression).
    Used with the secondary dataset.
    """

    def __init__(
        self,
        texts: List[str],
        anxiety_scores: List[float],
        depression_scores: List[float],
        tokenizer: DistilBertTokenizerFast,
        max_length: int = 256,
    ):
        self.texts = texts
        self.anxiety_scores = anxiety_scores
        self.depression_scores = depression_scores
        self.tokenizer = tokenizer
        self.max_length = max_length

    def __len__(self) -> int:
        return len(self.texts)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        encoding = self.tokenizer(
            self.texts[idx],
            max_length=self.max_length,
            padding="max_length",
            truncation=True,
            return_tensors="pt",
        )

        return {
            "input_ids": encoding["input_ids"].squeeze(0),
            "attention_mask": encoding["attention_mask"].squeeze(0),
            "anxiety_score": torch.tensor(
                self.anxiety_scores[idx], dtype=torch.float32
            ),
            "depression_score": torch.tensor(
                self.depression_scores[idx], dtype=torch.float32
            ),
        }


def create_client_dataloaders(
    texts: List[str],
    labels: List[int],
    partition_indices: Dict[int, List[int]],
    tokenizer: DistilBertTokenizerFast,
    config: dict,
    val_ratio: float = 0.1,
) -> Dict[int, Tuple[DataLoader, DataLoader]]:
    """
    Create train/val DataLoaders for each FL client based on partition indices.

    Args:
        texts: All serialized text strings
        labels: All labels
        partition_indices: Dict mapping client_id → row indices
        tokenizer: HuggingFace tokenizer
        config: Configuration dict
        val_ratio: Fraction of each client's data for validation

    Returns:
        Dict mapping client_id → (train_loader, val_loader)
    """
    batch_size = config["data"]["batch_size"]
    max_length = config["model"]["max_seq_length"]
    num_workers = config["data"].get("num_workers", 0)
    # On Windows, num_workers > 0 can cause issues
    import sys
    if sys.platform == "win32":
        num_workers = 0

    client_loaders = {}

    for client_id, indices in partition_indices.items():
        # Split into train/val
        n = len(indices)
        n_val = max(1, int(n * val_ratio))
        n_train = n - n_val

        rng = np.random.default_rng(config["data"]["random_seed"] + client_id)
        shuffled = rng.permutation(indices).tolist()

        train_idx = shuffled[:n_train]
        val_idx = shuffled[n_train:]

        # Gather data for this client
        train_texts = [texts[i] for i in train_idx]
        train_labels = [labels[i] for i in train_idx]
        val_texts = [texts[i] for i in val_idx]
        val_labels = [labels[i] for i in val_idx]

        # Create datasets
        train_ds = MentalHealthDataset(
            train_texts, train_labels, tokenizer, max_length
        )
        val_ds = MentalHealthDataset(
            val_texts, val_labels, tokenizer, max_length
        )

        # Create loaders
        train_loader = DataLoader(
            train_ds,
            batch_size=batch_size,
            shuffle=True,
            num_workers=num_workers,
            pin_memory=torch.cuda.is_available(),
            drop_last=True,
        )
        val_loader = DataLoader(
            val_ds,
            batch_size=batch_size,
            shuffle=False,
            num_workers=num_workers,
            pin_memory=torch.cuda.is_available(),
        )

        client_loaders[client_id] = (train_loader, val_loader)
        logger.info(
            f"  Client {client_id}: {n_train} train, {n_val} val samples"
        )

    return client_loaders


def create_test_dataloader(
    texts: List[str],
    labels: List[int],
    tokenizer: DistilBertTokenizerFast,
    config: dict,
) -> DataLoader:
    """Create a global test DataLoader from held-out data."""
    batch_size = config["data"]["batch_size"]
    max_length = config["model"]["max_seq_length"]

    import sys
    num_workers = 0 if sys.platform == "win32" else config["data"].get("num_workers", 0)

    ds = MentalHealthDataset(texts, labels, tokenizer, max_length)
    return DataLoader(
        ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True,
    )


if __name__ == "__main__":
    import yaml

    logging.basicConfig(level=logging.INFO)
    with open("config/config.yaml", "r") as f:
        cfg = yaml.safe_load(f)

    # Quick test with a few samples
    tokenizer = DistilBertTokenizerFast.from_pretrained(
        cfg["paths"]["model_dir"]
    )

    sample_texts = [
        "A female from the United States working in corporate, not self-employed.",
        "A male from India, student, with family history of mental health issues.",
    ]
    sample_labels = [3, 0]

    ds = MentalHealthDataset(sample_texts, sample_labels, tokenizer, max_length=128)
    print(f"Dataset size: {len(ds)}")

    item = ds[0]
    print(f"input_ids shape: {item['input_ids'].shape}")
    print(f"attention_mask shape: {item['attention_mask'].shape}")
    print(f"label: {item['label']}")
