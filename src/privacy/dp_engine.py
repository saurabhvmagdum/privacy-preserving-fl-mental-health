"""
DP-SGD Engine via Opacus
=========================
Wraps PyTorch model + optimizer + dataloader with Opacus PrivacyEngine
for differentially private stochastic gradient descent.
"""

import logging
from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from opacus import PrivacyEngine
from opacus.validators import ModuleValidator

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
#  Monkey-patch Opacus DPDataLoader to support dict-returning datasets.
#  Opacus 1.5.x DPDataLoader.__init__ does:
#      sample_empty_shapes = [(0, *shape_safe(x)) for x in dataset[0]]
#      dtypes = [dtype_safe(x) for x in dataset[0]]
#  When dataset[0] is a dict, iterating yields *keys* (strings), not tensors,
#  so shape_safe/dtype_safe return bogus values.  PyTorch >= 2.10 then rejects
#  `torch.zeros(..., dtype=str)`.
#
#  Fix: override __init__ to iterate over dict *values* when the first sample
#  is a dict.
# ---------------------------------------------------------------------------
import opacus.data_loader as _opacus_dl
from opacus.data_loader import DPDataLoader as _OrigDPDataLoader

_orig_init = _OrigDPDataLoader.__init__


def _patched_dp_dataloader_init(self, dataset, *, sample_rate, collate_fn=None,
                                 drop_last=False, generator=None,
                                 distributed=False, **kwargs):
    """Patched __init__ that handles dict-returning datasets."""
    from torch.utils.data._utils.collate import default_collate
    from opacus.utils.uniform_sampler import (
        DistributedUniformWithReplacementSampler,
        UniformWithReplacementSampler,
    )

    self.sample_rate = sample_rate
    self.distributed = distributed

    if distributed:
        batch_sampler = DistributedUniformWithReplacementSampler(
            total_size=len(dataset),
            sample_rate=sample_rate,
            generator=generator,
        )
    else:
        batch_sampler = UniformWithReplacementSampler(
            num_samples=len(dataset),
            sample_rate=sample_rate,
            generator=generator,
        )

    first_sample = dataset[0]

    # --- THIS IS THE FIX ---
    # If the dataset returns a dict, iterate over values (tensors),
    # not over keys (strings).
    if isinstance(first_sample, dict):
        items = list(first_sample.values())
    else:
        items = list(first_sample)

    sample_empty_shapes = [(0, *_opacus_dl.shape_safe(x)) for x in items]
    dtypes = [_opacus_dl.dtype_safe(x) for x in items]

    if collate_fn is None:
        collate_fn = default_collate

    if drop_last:
        _opacus_dl.logger.warning(
            "Ignoring drop_last as it is not compatible with DPDataLoader."
        )

    # Call DataLoader.__init__ (skip DPDataLoader's own __init__)
    DataLoader.__init__(
        self,
        dataset=dataset,
        batch_sampler=batch_sampler,
        collate_fn=_opacus_dl.wrap_collate_with_empty(
            collate_fn=collate_fn,
            sample_empty_shapes=sample_empty_shapes,
            dtypes=dtypes,
        ),
        generator=generator,
        **kwargs,
    )


_OrigDPDataLoader.__init__ = _patched_dp_dataloader_init


class DPEngine:
    """
    Differential Privacy engine wrapping Opacus.
    
    Handles:
    - Model validation & fixing for Opacus compatibility
    - PrivacyEngine attachment (noise injection + gradient clipping)
    - Per-step and per-epoch privacy budget tracking
    """

    def __init__(self, config: dict):
        self.config = config
        priv_cfg = config["privacy"]
        self.target_epsilon = priv_cfg["target_epsilon"]
        self.target_delta = priv_cfg["target_delta"]
        self.max_grad_norm = priv_cfg["max_grad_norm"]
        self.noise_multiplier = priv_cfg.get("noise_multiplier", None)
        self.enabled = priv_cfg.get("enabled", True)
        self._engine: Optional[PrivacyEngine] = None

    def validate_and_fix_model(self, model: nn.Module) -> nn.Module:
        """
        Validate model for Opacus compatibility and fix issues.
        
        Common fixes:
        - Replace BatchNorm with GroupNorm
        - Remove in-place operations
        - DistilBERT uses LayerNorm (compatible), so usually no fixes needed
        """
        if not self.enabled:
            return model

        errors = ModuleValidator.validate(model, strict=False)
        if errors:
            logger.warning(f"Opacus found {len(errors)} compatibility issues, fixing...")
            model = ModuleValidator.fix(model)
            logger.info("Model fixed for Opacus compatibility")
        else:
            logger.info("Model is Opacus-compatible")

        return model

    def make_private(
        self,
        model: nn.Module,
        optimizer: torch.optim.Optimizer,
        data_loader: DataLoader,
        epochs: int = 1,
        target_epsilon: Optional[float] = None,
    ) -> Tuple[nn.Module, torch.optim.Optimizer, DataLoader]:
        """
        Wrap model/optimizer/dataloader with Opacus PrivacyEngine.
        
        Args:
            model: PyTorch model (must pass Opacus validation)
            optimizer: PyTorch optimizer
            data_loader: Training DataLoader
            epochs: Number of training epochs
            target_epsilon: Override target ε
            
        Returns:
            (dp_model, dp_optimizer, dp_data_loader) tuple
        """
        if not self.enabled:
            logger.info("DP is disabled, returning original model/optimizer/loader")
            return model, optimizer, data_loader

        eps = target_epsilon or self.target_epsilon

        self._engine = PrivacyEngine()

        if self.noise_multiplier is not None:
            # Use explicit noise multiplier
            model, optimizer, data_loader = self._engine.make_private(
                module=model,
                optimizer=optimizer,
                data_loader=data_loader,
                noise_multiplier=self.noise_multiplier,
                max_grad_norm=self.max_grad_norm,
            )
            logger.info(
                f"DP-SGD attached: σ={self.noise_multiplier}, "
                f"C={self.max_grad_norm}"
            )
        else:
            # Auto-compute noise multiplier from target ε
            model, optimizer, data_loader = self._engine.make_private_with_epsilon(
                module=model,
                optimizer=optimizer,
                data_loader=data_loader,
                epochs=epochs,
                target_epsilon=eps,
                target_delta=self.target_delta,
                max_grad_norm=self.max_grad_norm,
            )
            actual_sigma = optimizer.noise_multiplier if hasattr(optimizer, 'noise_multiplier') else 'auto'
            logger.info(
                f"DP-SGD attached: target ε={eps}, δ={self.target_delta}, "
                f"C={self.max_grad_norm}, σ={actual_sigma}"
            )

        return model, optimizer, data_loader

    def get_epsilon(self) -> float:
        """Get current privacy budget spent (ε)."""
        if self._engine is None:
            return float('inf')
        return self._engine.get_epsilon(delta=self.target_delta)

    def get_noise_multiplier(self) -> float:
        """Get the noise multiplier (σ) used by the privacy engine."""
        if self._engine is None:
            return 0.0
        # Try to get from the accountant or optimizer
        try:
            return float(self._engine.accountant.noise_multiplier)
        except AttributeError:
            return 0.0

    def get_privacy_report(self) -> Dict[str, float]:
        """Get detailed privacy accounting report."""
        if self._engine is None:
            return {"epsilon": float('inf'), "delta": self.target_delta, "enabled": False}
        
        eps = self.get_epsilon()
        return {
            "epsilon": eps,
            "delta": self.target_delta,
            "max_grad_norm": self.max_grad_norm,
            "target_epsilon": self.target_epsilon,
            "budget_remaining": max(0, self.target_epsilon - eps),
            "budget_exhausted": eps >= self.target_epsilon,
            "enabled": True,
        }


if __name__ == "__main__":
    import yaml

    logging.basicConfig(level=logging.INFO)
    with open("config/config.yaml", "r") as f:
        cfg = yaml.safe_load(f)

    engine = DPEngine(cfg)
    print(f"DP Engine configured:")
    print(f"  Target ε: {engine.target_epsilon}")
    print(f"  Target δ: {engine.target_delta}")
    print(f"  Max grad norm: {engine.max_grad_norm}")
    print(f"  Enabled: {engine.enabled}")
