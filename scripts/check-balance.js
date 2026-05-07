// Check balance script
import hardhat from "hardhat";

async function main() {
    const connection = await hardhat.network.connect();
    const accounts = await connection.provider.request({
        method: "eth_accounts",
    });
    const deployer = accounts[0];
    console.log("Account:", deployer);

    const balance = await connection.provider.request({
        method: "eth_getBalance",
        params: [deployer, "latest"],
    });

    console.log("Balance (wei):", balance);
    // Convert hex to decimal
    const balanceWei = BigInt(balance);
    const balanceEth = Number(balanceWei) / 1e18;
    console.log("Balance (ETH):", balanceEth);
}

main().then(() => process.exit(0)).catch((e) => { console.error(e); process.exit(1); });
