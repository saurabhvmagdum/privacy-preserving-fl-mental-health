"""
Model Loader
=============
Loads the existing pre-trained DistilBERT model from local directory.
Provides utilities for Opacus compatibility checks and tokenizer loading.
"""

import logging
from typing import Tuple

import torch
from transformers import (
    DistilBertForSequenceClassification,
    DistilBertTokenizerFast,
)

logger = logging.getLogger(__name__)


def load_model_and_tokenizer(
    config: dict,
    device: str = None,
) -> Tuple[DistilBertForSequenceClassification, DistilBertTokenizerFast]:
    """
    Load pre-trained DistilBERT model and tokenizer from local directory.

    Args:
        config: Configuration dictionary
        device: "cuda" or "cpu" (defaults to config value)

    Returns:
        (model, tokenizer) tuple
    """
    model_dir = config["paths"]["model_dir"]
    device = device or config["training"]["device"]
    num_labels = config["model"]["num_labels"]

    logger.info(f"Loading model from {model_dir}")
    logger.info(f"  num_labels={num_labels}, device={device}")

    # Load tokenizer
    tokenizer = DistilBertTokenizerFast.from_pretrained(model_dir)
    logger.info(f"  Tokenizer loaded: vocab_size={tokenizer.vocab_size}")

    # Load model
    model = DistilBertForSequenceClassification.from_pretrained(
        model_dir,
        num_labels=num_labels,
    )
    model = model.to(device)
    
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    logger.info(
        f"  Model loaded: {total_params:,} total params, "
        f"{trainable_params:,} trainable"
    )

    return model, tokenizer


def freeze_layers(
    model: DistilBertForSequenceClassification,
    num_layers_to_freeze: int = 4,
) -> DistilBertForSequenceClassification:
    """
    Freeze the first N transformer layers to reduce trainable parameters.
    
    With 4 layers frozen: ~21.9M trainable (vs ~66M total).
    This improves privacy-utility trade-off by reducing DP noise injection.
    """
    # Freeze embeddings
    for param in model.distilbert.embeddings.parameters():
        param.requires_grad = False

    # Freeze first N transformer layers
    for i in range(min(num_layers_to_freeze, len(model.distilbert.transformer.layer))):
        for param in model.distilbert.transformer.layer[i].parameters():
            param.requires_grad = False

    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    frozen = sum(p.numel() for p in model.parameters() if not p.requires_grad)
    logger.info(
        f"  Layer freezing: froze {num_layers_to_freeze} layers. "
        f"Trainable: {trainable:,}, Frozen: {frozen:,}"
    )

    return model


def prepare_for_opacus(
    model: DistilBertForSequenceClassification,
) -> DistilBertForSequenceClassification:
    """
    Prepare model for Opacus DP-SGD compatibility.
    
    Opacus requires:
    - No in-place operations
    - BatchNorm replaced with GroupNorm (DistilBERT uses LayerNorm, which is fine)
    - All parameters must have requires_grad set consistently
    """
    from opacus.validators import ModuleValidator

    errors = ModuleValidator.validate(model, strict=False)
    if errors:
        logger.warning(f"  Opacus validation found {len(errors)} issues, fixing...")
        model = ModuleValidator.fix(model)
        logger.info("  Fixed Opacus compatibility issues")
    else:
        logger.info("  Model is Opacus-compatible")

    return model


def get_model_params(model: torch.nn.Module):
    """Extract model parameters as a list of numpy arrays (for Flower)."""
    return [p.detach().cpu().numpy() for p in model.parameters()]


def set_model_params(model: torch.nn.Module, params):
    """Set model parameters from a list of numpy arrays (from Flower)."""
    for p, new_p in zip(model.parameters(), params):
        p.data = torch.from_numpy(new_p).to(p.device)


if __name__ == "__main__":
    import yaml

    logging.basicConfig(level=logging.INFO)
    with open("config/config.yaml", "r") as f:
        cfg = yaml.safe_load(f)

    model, tokenizer = load_model_and_tokenizer(cfg, device="cpu")
    model = freeze_layers(model, num_layers_to_freeze=4)
    
    # Quick inference test
    text = "A female from the United States, working in corporate."
    inputs = tokenizer(text, return_tensors="pt", max_length=128, truncation=True, padding="max_length")
    with torch.no_grad():
        outputs = model(**inputs)
    print(f"Logits shape: {outputs.logits.shape}")
    print(f"Predicted class: {outputs.logits.argmax(dim=-1).item()}")
