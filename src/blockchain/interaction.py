"""
Blockchain Interaction Layer
==============================
Web3.py bridge for interacting with deployed smart contracts
on Sepolia testnet, plus IPFS integration for off-chain storage.
"""

import json
import hashlib
import logging
import os
from typing import Dict, Optional

logger = logging.getLogger(__name__)


class BlockchainBridge:
    """
    Interacts with ConsentRegistry, AuditLogger, and ModelProvenance
    contracts on Sepolia testnet.
    """

    def __init__(self, config: dict):
        bc_cfg = config["blockchain"]
        self.enabled = bc_cfg.get("enabled", True)
        self.rpc_url = bc_cfg["rpc_url"]
        self.chain_id = bc_cfg["chain_id"]
        self.gas_limit = bc_cfg["gas_limit"]
        self.contract_addresses = bc_cfg.get("contracts", {})

        self._w3 = None
        self._account = None
        self._contracts = {}

    def connect(self, private_key: Optional[str] = None):
        """Connect to Sepolia via Web3."""
        if not self.enabled:
            logger.info("Blockchain disabled in config")
            return

        try:
            from web3 import Web3
            
            self._w3 = Web3(Web3.HTTPProvider(self.rpc_url))
            if self._w3.is_connected():
                logger.info(f"Connected to {self.rpc_url} (chain {self.chain_id})")
            else:
                logger.warning(f"Failed to connect to {self.rpc_url}")
                return

            if private_key:
                self._account = self._w3.eth.account.from_key(private_key)
                logger.info(f"Account: {self._account.address}")
                balance = self._w3.eth.get_balance(self._account.address)
                logger.info(f"Balance: {self._w3.from_wei(balance, 'ether')} ETH")

        except ImportError:
            logger.warning("web3 package not installed. Blockchain features disabled.")
            self.enabled = False

    def load_contract(self, name: str, abi_path: str, address: str):
        """Load a deployed contract by ABI and address."""
        if not self.enabled or not self._w3:
            return

        with open(abi_path, "r") as f:
            abi = json.load(f)

        contract = self._w3.eth.contract(
            address=self._w3.to_checksum_address(address),
            abi=abi,
        )
        self._contracts[name] = contract
        logger.info(f"Loaded contract '{name}' at {address}")

    def log_round(
        self,
        round_number: int,
        num_clients: int,
        avg_accuracy: float,
        avg_loss: float = 0.0,
        epsilon_used: float = 0.0,
        ipfs_hash: str = "",
    ):
        """Log an FL round to the AuditLogger contract."""
        if not self.enabled or "audit_logger" not in self._contracts:
            logger.debug("Audit logging skipped (not configured)")
            return

        try:
            contract = self._contracts["audit_logger"]
            tx = contract.functions.logRound(
                round_number,
                num_clients,
                int(avg_accuracy * 10000),  # Scale to 4 decimals
                int(avg_loss * 1000000),     # Scale to 6 decimals
                int(epsilon_used * 10000),
                ipfs_hash,
            ).build_transaction({
                "from": self._account.address,
                "gas": self.gas_limit,
                "gasPrice": self._w3.eth.gas_price,
                "nonce": self._w3.eth.get_transaction_count(self._account.address),
                "chainId": self.chain_id,
            })

            signed = self._w3.eth.account.sign_transaction(tx, self._account.key)
            tx_hash = self._w3.eth.send_raw_transaction(signed.raw_transaction)
            receipt = self._w3.eth.wait_for_transaction_receipt(tx_hash)

            logger.info(
                f"Round {round_number} logged on-chain. "
                f"Tx: {receipt.transactionHash.hex()}, "
                f"Gas: {receipt.gasUsed}"
            )
            return receipt

        except Exception as e:
            logger.error(f"Blockchain logging failed: {e}")
            return None

    def register_model(
        self,
        model_path: str,
        ipfs_cid: str,
        num_contributors: int,
        total_rounds: int,
        cumulative_epsilon: float,
        final_accuracy: float,
        metadata: str = "",
    ):
        """Register a model version on ModelProvenance contract."""
        if not self.enabled or "model_provenance" not in self._contracts:
            return

        # Compute model hash
        with open(model_path, "rb") as f:
            model_hash = hashlib.sha256(f.read()).digest()

        try:
            contract = self._contracts["model_provenance"]
            tx = contract.functions.registerModel(
                model_hash,
                ipfs_cid,
                num_contributors,
                total_rounds,
                int(cumulative_epsilon * 10000),
                int(final_accuracy * 10000),
                metadata,
            ).build_transaction({
                "from": self._account.address,
                "gas": self.gas_limit,
                "gasPrice": self._w3.eth.gas_price,
                "nonce": self._w3.eth.get_transaction_count(self._account.address),
                "chainId": self.chain_id,
            })

            signed = self._w3.eth.account.sign_transaction(tx, self._account.key)
            tx_hash = self._w3.eth.send_raw_transaction(signed.raw_transaction)
            receipt = self._w3.eth.wait_for_transaction_receipt(tx_hash)

            logger.info(
                f"Model registered on-chain. "
                f"Tx: {receipt.transactionHash.hex()}"
            )
            return receipt

        except Exception as e:
            logger.error(f"Model registration failed: {e}")
            return None


class IPFSClient:
    """Simple IPFS client for off-chain storage of model artifacts."""

    def __init__(self, config: dict):
        bc_cfg = config["blockchain"]
        self.api_addr = bc_cfg.get("ipfs_api", "/ip4/127.0.0.1/tcp/5001")
        self._client = None

    def connect(self):
        """Connect to IPFS node."""
        try:
            import ipfshttpclient
            self._client = ipfshttpclient.connect(self.api_addr)
            logger.info(f"Connected to IPFS: {self._client.id()['ID']}")
        except Exception as e:
            logger.warning(f"IPFS connection failed: {e}")

    def upload_file(self, file_path: str) -> Optional[str]:
        """Upload a file to IPFS. Returns CID."""
        if self._client is None:
            logger.warning("IPFS not connected")
            return None

        try:
            result = self._client.add(file_path)
            cid = result["Hash"]
            logger.info(f"Uploaded to IPFS: {cid}")
            return cid
        except Exception as e:
            logger.error(f"IPFS upload failed: {e}")
            return None

    def upload_json(self, data: dict) -> Optional[str]:
        """Upload JSON data to IPFS."""
        if self._client is None:
            return None

        try:
            json_bytes = json.dumps(data).encode()
            result = self._client.add_bytes(json_bytes)
            logger.info(f"Uploaded JSON to IPFS: {result}")
            return result
        except Exception as e:
            logger.error(f"IPFS JSON upload failed: {e}")
            return None
