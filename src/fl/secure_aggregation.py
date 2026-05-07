"""
Secure Aggregation Protocol
=============================
Implements Shamir's Secret Sharing + ECDH-based secure aggregation
for privacy-preserving federated model updates.

Protocol phases:
  1. Key Setup: Each client generates ECDH key pair, shares public key
  2. Share Keys: Shamir secret sharing of private key (for dropout tolerance)
  3. Masking: Pairwise masks from agreed secrets cancel out during aggregation
  4. Aggregation: Server sums masked updates → masks cancel → true aggregate
  5. Unmask: If clients drop, remaining clients reconstruct masks to subtract

Reference: Bonawitz et al., "Practical Secure Aggregation for FL" (CCS 2017)
"""

import hashlib
import logging
import os
import struct
from typing import Dict, List, Optional, Tuple

import numpy as np
from cryptography.hazmat.primitives.asymmetric import ec
from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.kdf.hkdf import HKDF

logger = logging.getLogger(__name__)


class SecureAggregator:
    """
    Secure Aggregation protocol for federated learning.
    
    Ensures the server only sees the aggregated sum of client updates,
    not individual updates (honest-but-curious threat model).
    """

    def __init__(self, config: dict):
        sa_cfg = config["secure_aggregation"]
        self.enabled = sa_cfg.get("enabled", True)
        self.threshold_ratio = sa_cfg.get("threshold_ratio", 0.8)
        self.quantization_bits = sa_cfg.get("quantization_bits", 16)
        self.topk_ratio = sa_cfg.get("sparsification_topk", 0.1)
        self.num_clients = config["partitioning"]["num_clients"]
        self.threshold = max(2, int(self.num_clients * self.threshold_ratio))

        # Per-client state
        self._private_keys: Dict[int, ec.EllipticCurvePrivateKey] = {}
        self._public_keys: Dict[int, ec.EllipticCurvePublicKey] = {}
        self._shared_secrets: Dict[Tuple[int, int], bytes] = {}

    # ==================================================================
    # Phase 1: Key Setup
    # ==================================================================

    def generate_keypair(self, client_id: int) -> bytes:
        """
        Generate ECDH key pair for a client.
        
        Returns:
            Serialized public key bytes
        """
        private_key = ec.generate_private_key(ec.SECP256R1())
        self._private_keys[client_id] = private_key
        
        public_key = private_key.public_key()
        self._public_keys[client_id] = public_key

        pub_bytes = public_key.public_bytes(
            serialization.Encoding.PEM,
            serialization.PublicFormat.SubjectPublicKeyInfo,
        )
        logger.debug(f"Client {client_id}: generated ECDH key pair")
        return pub_bytes

    def register_public_key(self, client_id: int, pub_key_bytes: bytes):
        """Register another client's public key."""
        public_key = serialization.load_pem_public_key(pub_key_bytes)
        self._public_keys[client_id] = public_key

    # ==================================================================
    # Phase 2: Shared Secret Derivation
    # ==================================================================

    def derive_shared_secret(self, client_i: int, client_j: int) -> bytes:
        """
        Derive pairwise shared secret using ECDH.
        
        The shared secret is used as a seed for pairwise mask generation.
        """
        if client_i not in self._private_keys:
            raise ValueError(f"No private key for client {client_i}")
        if client_j not in self._public_keys:
            raise ValueError(f"No public key for client {client_j}")

        private_key = self._private_keys[client_i]
        peer_public_key = self._public_keys[client_j]

        # ECDH shared secret
        raw_secret = private_key.exchange(ec.ECDH(), peer_public_key)

        # Derive key material using HKDF
        derived = HKDF(
            algorithm=hashes.SHA256(),
            length=32,
            salt=None,
            info=b"SecAgg-pairwise-mask",
        ).derive(raw_secret)

        pair = (min(client_i, client_j), max(client_i, client_j))
        self._shared_secrets[pair] = derived
        return derived

    # ==================================================================
    # Phase 3: Masking
    # ==================================================================

    def generate_mask(
        self,
        secret: bytes,
        shape: Tuple[int, ...],
        client_i: int,
        client_j: int,
        round_number: int,
    ) -> np.ndarray:
        """
        Generate a pairwise pseudorandom mask from shared secret.
        
        The mask is deterministic given the secret + round number,
        and anti-symmetric: mask(i,j) = -mask(j,i), so they cancel
        during aggregation.
        """
        # Create round-specific seed
        seed_material = secret + struct.pack("!II", round_number, 0)
        seed_hash = hashlib.sha256(seed_material).digest()
        seed = int.from_bytes(seed_hash[:8], "big")

        rng = np.random.default_rng(seed)
        mask = rng.normal(0, 1, size=shape).astype(np.float32)

        # Anti-symmetric: if i > j, negate the mask
        if client_i > client_j:
            mask = -mask

        return mask

    def mask_update(
        self,
        update: np.ndarray,
        client_id: int,
        all_client_ids: List[int],
        round_number: int,
    ) -> np.ndarray:
        """
        Mask a client's model update with pairwise masks.
        
        masked_update = update + Σ_j mask(i, j)
        
        When the server sums all masked updates:
        Σ_i masked_update_i = Σ_i update_i (masks cancel)
        """
        if not self.enabled:
            return update

        masked = update.copy()

        for other_id in all_client_ids:
            if other_id == client_id:
                continue

            pair = (min(client_id, other_id), max(client_id, other_id))
            if pair not in self._shared_secrets:
                secret = self.derive_shared_secret(client_id, other_id)
            else:
                secret = self._shared_secrets[pair]

            mask = self.generate_mask(
                secret, update.shape, client_id, other_id, round_number
            )
            masked += mask

        return masked

    # ==================================================================
    # Phase 4 & 5: Aggregation & Unmasking
    # ==================================================================

    def aggregate_masked_updates(
        self, masked_updates: Dict[int, np.ndarray]
    ) -> np.ndarray:
        """
        Sum masked updates. If all clients participated,
        pairwise masks cancel and result is the true aggregate.
        """
        updates = list(masked_updates.values())
        return sum(updates) / len(updates)

    def unmask_for_dropout(
        self,
        aggregate: np.ndarray,
        surviving_clients: List[int],
        dropped_clients: List[int],
        round_number: int,
    ) -> np.ndarray:
        """
        Handle dropped clients by reconstructing and subtracting
        their pairwise masks with surviving clients.
        """
        corrected = aggregate.copy()

        for dropped_id in dropped_clients:
            for surviving_id in surviving_clients:
                pair = (min(dropped_id, surviving_id), max(dropped_id, surviving_id))
                if pair in self._shared_secrets:
                    # Reconstruct the mask that was added by the surviving client
                    mask = self.generate_mask(
                        self._shared_secrets[pair],
                        aggregate.shape,
                        surviving_id, dropped_id, round_number,
                    )
                    corrected -= mask

        return corrected

    # ==================================================================
    # Gradient Compression (optional)
    # ==================================================================

    def quantize(self, update: np.ndarray) -> np.ndarray:
        """Quantize gradients to reduce communication (16-bit)."""
        if self.quantization_bits == 32:
            return update
        
        # Scale to integer range
        vmin, vmax = update.min(), update.max()
        if vmax == vmin:
            return np.zeros_like(update)
        
        scale = (2 ** self.quantization_bits - 1) / (vmax - vmin)
        quantized = np.round((update - vmin) * scale).astype(np.int32)
        
        # Dequantize
        return quantized.astype(np.float32) / scale + vmin

    def topk_sparsify(self, update: np.ndarray) -> np.ndarray:
        """Keep only top-k% of gradient values (by magnitude)."""
        flat = update.flatten()
        k = max(1, int(len(flat) * self.topk_ratio))
        topk_indices = np.argpartition(np.abs(flat), -k)[-k:]
        
        sparse = np.zeros_like(flat)
        sparse[topk_indices] = flat[topk_indices]
        return sparse.reshape(update.shape)


# ====================================================================
# Shamir's Secret Sharing
# ====================================================================

class ShamirSecretSharing:
    """
    Shamir's (t, n) Secret Sharing for dropout tolerance.
    
    Splits a secret into n shares such that any t shares can
    reconstruct the secret, but t-1 shares reveal nothing.
    """

    PRIME = 2**127 - 1  # Mersenne prime for finite field

    def __init__(self, threshold: int, num_shares: int):
        self.t = threshold
        self.n = num_shares
        assert 2 <= self.t <= self.n, \
            f"Need 2 <= t ({self.t}) <= n ({self.n})"

    def split(self, secret: int) -> List[Tuple[int, int]]:
        """
        Split secret into n shares.
        
        Returns:
            List of (x, y) share tuples
        """
        # Generate random polynomial coefficients
        # f(x) = secret + a1*x + a2*x^2 + ... + a_{t-1}*x^{t-1}
        coefficients = [secret] + [
            int.from_bytes(os.urandom(16), "big") % self.PRIME
            for _ in range(self.t - 1)
        ]

        shares = []
        for i in range(1, self.n + 1):
            y = self._evaluate_polynomial(coefficients, i)
            shares.append((i, y))

        return shares

    def reconstruct(self, shares: List[Tuple[int, int]]) -> int:
        """
        Reconstruct secret from t or more shares using Lagrange interpolation.
        """
        if len(shares) < self.t:
            raise ValueError(
                f"Need at least {self.t} shares, got {len(shares)}"
            )

        # Use first t shares
        shares = shares[:self.t]
        secret = 0

        for i, (xi, yi) in enumerate(shares):
            numerator = 1
            denominator = 1
            for j, (xj, _) in enumerate(shares):
                if i != j:
                    numerator = (numerator * (-xj)) % self.PRIME
                    denominator = (denominator * (xi - xj)) % self.PRIME

            lagrange_coeff = (
                numerator * pow(denominator, self.PRIME - 2, self.PRIME)
            ) % self.PRIME
            secret = (secret + yi * lagrange_coeff) % self.PRIME

        return secret

    def _evaluate_polynomial(
        self, coefficients: List[int], x: int
    ) -> int:
        """Evaluate polynomial at point x in the finite field."""
        result = 0
        for i, coeff in enumerate(coefficients):
            result = (result + coeff * pow(x, i, self.PRIME)) % self.PRIME
        return result
