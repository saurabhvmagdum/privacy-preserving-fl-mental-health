// Hardhat v3 deployment script using node runner
import hardhat from "hardhat";
import fs from "fs";

async function main() {
    // Use connection manager for Hardhat v3
    const connection = await hardhat.network.connect();
    const accounts = await connection.provider.request({
        method: "eth_accounts",
    });
    const deployer = accounts[0];
    console.log("Deploying with account:", deployer);

    async function deployContract(name) {
        const artifact = await hardhat.artifacts.readArtifact(name);
        const txHash = await connection.provider.request({
            method: "eth_sendTransaction",
            params: [{
                from: deployer,
                data: artifact.bytecode,
                gas: "0x600000",
            }],
        });
        // Mine the block (for local network)
        try {
            await connection.provider.request({ method: "evm_mine", params: [] });
        } catch (e) { /* ignore on real networks */ }

        // Poll for receipt (live networks take time)
        let receipt = null;
        while (!receipt) {
            receipt = await connection.provider.request({
                method: "eth_getTransactionReceipt",
                params: [txHash],
            });
            if (!receipt) {
                process.stdout.write(".");
                await new Promise(r => setTimeout(r, 2000));
            }
        }
        console.log(`\n${name} deployed to: ${receipt.contractAddress}`);
        return receipt.contractAddress;
    }

    const consentAddr = await deployContract("ConsentRegistry");
    const auditAddr = await deployContract("AuditLogger");
    const provenanceAddr = await deployContract("ModelProvenance");

    const deployment = {
        network: "hardhat",
        timestamp: new Date().toISOString(),
        deployer,
        contracts: {
            ConsentRegistry: consentAddr,
            AuditLogger: auditAddr,
            ModelProvenance: provenanceAddr,
        },
    };

    console.log("\n" + "=".repeat(60));
    console.log("DEPLOYMENT SUMMARY");
    console.log("=".repeat(60));
    console.log(JSON.stringify(deployment, null, 2));

    fs.mkdirSync("deployments", { recursive: true });
    fs.writeFileSync("deployments/hardhat.json", JSON.stringify(deployment, null, 2));
    console.log("\nSaved to deployments/hardhat.json");
}

main().then(() => process.exit(0)).catch((e) => { console.error(e); process.exit(1); });
