// SPDX-License-Identifier: MIT
pragma solidity ^0.8.19;

/**
 * @title AuditLogger
 * @notice Immutable on-chain audit log for FL training events.
 * Records round completions, client participation, and privacy metrics.
 */
contract AuditLogger {
    struct AuditEntry {
        uint256 roundNumber;
        uint256 timestamp;
        uint256 numClients;
        uint256 avgAccuracy;     // Scaled by 1e4 (e.g., 8260 = 82.60%)
        uint256 avgLoss;         // Scaled by 1e6
        uint256 epsilonUsed;     // Scaled by 1e4
        string ipfsHash;         // Link to off-chain model/metrics
        address submittedBy;
    }

    AuditEntry[] public auditLog;
    address public admin;
    
    event RoundLogged(
        uint256 indexed roundNumber,
        uint256 numClients,
        uint256 avgAccuracy,
        uint256 epsilonUsed,
        string ipfsHash
    );

    modifier onlyAdmin() {
        require(msg.sender == admin, "Only admin");
        _;
    }

    constructor() {
        admin = msg.sender;
    }

    /**
     * @notice Log a completed FL round
     */
    function logRound(
        uint256 roundNumber,
        uint256 numClients,
        uint256 avgAccuracy,
        uint256 avgLoss,
        uint256 epsilonUsed,
        string memory ipfsHash
    ) external onlyAdmin {
        auditLog.push(AuditEntry({
            roundNumber: roundNumber,
            timestamp: block.timestamp,
            numClients: numClients,
            avgAccuracy: avgAccuracy,
            avgLoss: avgLoss,
            epsilonUsed: epsilonUsed,
            ipfsHash: ipfsHash,
            submittedBy: msg.sender
        }));

        emit RoundLogged(
            roundNumber, numClients, avgAccuracy, epsilonUsed, ipfsHash
        );
    }

    /**
     * @notice Get total number of logged rounds
     */
    function getLogCount() external view returns (uint256) {
        return auditLog.length;
    }

    /**
     * @notice Get audit entry for a specific index
     */
    function getEntry(uint256 index) external view returns (
        uint256 roundNumber,
        uint256 timestamp,
        uint256 numClients,
        uint256 avgAccuracy,
        uint256 epsilonUsed,
        string memory ipfsHash
    ) {
        require(index < auditLog.length, "Index out of bounds");
        AuditEntry storage entry = auditLog[index];
        return (
            entry.roundNumber,
            entry.timestamp,
            entry.numClients,
            entry.avgAccuracy,
            entry.epsilonUsed,
            entry.ipfsHash
        );
    }

    /**
     * @notice Get cumulative privacy budget from all logged rounds
     */
    function getCumulativeEpsilon() external view returns (uint256) {
        uint256 total = 0;
        for (uint256 i = 0; i < auditLog.length; i++) {
            total += auditLog[i].epsilonUsed;
        }
        return total;
    }
}
