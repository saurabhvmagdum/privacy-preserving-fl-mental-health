// SPDX-License-Identifier: MIT
pragma solidity ^0.8.19;

/**
 * @title ConsentRegistry
 * @notice Manages patient consent for data usage in federated learning.
 * Provides granular control over data types, purpose, privacy budget, and expiry.
 */
contract ConsentRegistry {
    struct Consent {
        address patientId;
        string[] dataTypes;         // e.g., ["demographics", "clinical_scores"]
        string purpose;             // e.g., "mental_health_fl_training"
        uint256 maxPrivacyBudget;   // Maximum ε allowed (scaled by 1e18)
        uint256 usedPrivacyBudget;  // ε consumed so far
        uint256 expiryTimestamp;
        bool isActive;
        uint256 createdAt;
        uint256 lastUpdated;
    }

    mapping(address => Consent) public consents;
    address[] public registeredPatients;
    address public admin;

    event ConsentGranted(address indexed patient, string purpose, uint256 expiry);
    event ConsentRevoked(address indexed patient, uint256 timestamp);
    event ConsentUpdated(address indexed patient, string purpose);
    event PrivacyBudgetUsed(address indexed patient, uint256 amount, uint256 remaining);

    modifier onlyAdmin() {
        require(msg.sender == admin, "Only admin can perform this action");
        _;
    }

    modifier onlyPatientOrAdmin(address patient) {
        require(
            msg.sender == patient || msg.sender == admin,
            "Unauthorized"
        );
        _;
    }

    constructor() {
        admin = msg.sender;
    }

    /**
     * @notice Grant consent for data usage
     */
    function grantConsent(
        string[] memory dataTypes,
        string memory purpose,
        uint256 maxPrivacyBudget,
        uint256 durationDays
    ) external {
        require(dataTypes.length > 0, "Must specify data types");
        require(maxPrivacyBudget > 0, "Must specify privacy budget");

        Consent storage c = consents[msg.sender];
        
        if (!c.isActive && c.createdAt == 0) {
            registeredPatients.push(msg.sender);
        }

        c.patientId = msg.sender;
        c.dataTypes = dataTypes;
        c.purpose = purpose;
        c.maxPrivacyBudget = maxPrivacyBudget;
        c.usedPrivacyBudget = 0;
        c.expiryTimestamp = block.timestamp + (durationDays * 1 days);
        c.isActive = true;
        c.createdAt = block.timestamp;
        c.lastUpdated = block.timestamp;

        emit ConsentGranted(msg.sender, purpose, c.expiryTimestamp);
    }

    /**
     * @notice Revoke consent at any time
     */
    function revokeConsent() external {
        Consent storage c = consents[msg.sender];
        require(c.isActive, "No active consent");
        
        c.isActive = false;
        c.lastUpdated = block.timestamp;

        emit ConsentRevoked(msg.sender, block.timestamp);
    }

    /**
     * @notice Record privacy budget usage for a patient
     */
    function recordPrivacyUsage(
        address patient,
        uint256 epsilonUsed
    ) external onlyAdmin {
        Consent storage c = consents[patient];
        require(c.isActive, "Consent not active");
        require(block.timestamp < c.expiryTimestamp, "Consent expired");
        require(
            c.usedPrivacyBudget + epsilonUsed <= c.maxPrivacyBudget,
            "Privacy budget exceeded"
        );

        c.usedPrivacyBudget += epsilonUsed;
        c.lastUpdated = block.timestamp;

        emit PrivacyBudgetUsed(
            patient,
            epsilonUsed,
            c.maxPrivacyBudget - c.usedPrivacyBudget
        );
    }

    /**
     * @notice Check if consent is currently valid
     */
    function isConsentValid(address patient) external view returns (bool) {
        Consent storage c = consents[patient];
        return c.isActive && 
               block.timestamp < c.expiryTimestamp &&
               c.usedPrivacyBudget < c.maxPrivacyBudget;
    }

    /**
     * @notice Get remaining privacy budget
     */
    function getRemainingBudget(address patient) external view returns (uint256) {
        Consent storage c = consents[patient];
        if (!c.isActive || c.usedPrivacyBudget >= c.maxPrivacyBudget) {
            return 0;
        }
        return c.maxPrivacyBudget - c.usedPrivacyBudget;
    }

    /**
     * @notice Get total registered patients count
     */
    function getPatientCount() external view returns (uint256) {
        return registeredPatients.length;
    }
}
