// SPDX-License-Identifier: MIT
pragma solidity ^0.8.19;

/**
 * @title ModelProvenance
 * @notice Tracks model lineage: which clients contributed to each version,
 * what privacy guarantees were applied, and where model artifacts are stored.
 */
contract ModelProvenance {
    struct ModelVersion {
        uint256 versionId;
        uint256 timestamp;
        bytes32 modelHash;           // SHA-256 hash of model weights
        string ipfsModelCID;         // IPFS CID of model checkpoint
        uint256 numContributors;
        uint256 totalRounds;
        uint256 cumulativeEpsilon;   // Scaled by 1e4
        uint256 finalAccuracy;       // Scaled by 1e4
        string metadata;             // JSON metadata string
        address creator;
    }

    ModelVersion[] public versions;
    address public admin;

    event ModelRegistered(
        uint256 indexed versionId,
        bytes32 modelHash,
        string ipfsCID,
        uint256 accuracy
    );

    modifier onlyAdmin() {
        require(msg.sender == admin, "Only admin");
        _;
    }

    constructor() {
        admin = msg.sender;
    }

    /**
     * @notice Register a new model version
     */
    function registerModel(
        bytes32 modelHash,
        string memory ipfsModelCID,
        uint256 numContributors,
        uint256 totalRounds,
        uint256 cumulativeEpsilon,
        uint256 finalAccuracy,
        string memory metadata
    ) external onlyAdmin {
        uint256 versionId = versions.length;

        versions.push(ModelVersion({
            versionId: versionId,
            timestamp: block.timestamp,
            modelHash: modelHash,
            ipfsModelCID: ipfsModelCID,
            numContributors: numContributors,
            totalRounds: totalRounds,
            cumulativeEpsilon: cumulativeEpsilon,
            finalAccuracy: finalAccuracy,
            metadata: metadata,
            creator: msg.sender
        }));

        emit ModelRegistered(versionId, modelHash, ipfsModelCID, finalAccuracy);
    }

    /**
     * @notice Get the latest model version
     */
    function getLatestVersion() external view returns (
        uint256 versionId,
        bytes32 modelHash,
        string memory ipfsCID,
        uint256 accuracy,
        uint256 epsilon
    ) {
        require(versions.length > 0, "No models registered");
        ModelVersion storage v = versions[versions.length - 1];
        return (v.versionId, v.modelHash, v.ipfsModelCID, v.finalAccuracy, v.cumulativeEpsilon);
    }

    /**
     * @notice Verify model integrity by comparing hash
     */
    function verifyModel(
        uint256 versionId,
        bytes32 expectedHash
    ) external view returns (bool) {
        require(versionId < versions.length, "Invalid version");
        return versions[versionId].modelHash == expectedHash;
    }

    /**
     * @notice Get total registered versions
     */
    function getVersionCount() external view returns (uint256) {
        return versions.length;
    }
}
