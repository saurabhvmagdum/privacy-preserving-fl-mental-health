# Setup Guide

This document provides detailed instructions for setting up the Privacy-Preserving Federated Learning system for Mental Health Classification.

## 📦 Prerequisites

### Software Requirements
- **Python 3.8+** (Recommended: Python 3.10)
- **Node.js 16+** (Recommended: Node.js 18)
- **npm 8+**

### Hardware Requirements
- Minimum 8GB RAM (16GB recommended)
- 5GB available disk space
- Internet connection for downloading dependencies

## 🛠️ Installation Steps

### 1. Clone the Repository

```bash
git clone <repository-url>
cd CODE UPDATED
```

### 2. Create Virtual Environment

```bash
# Create virtual environment
python -m venv venv

# Activate virtual environment
# On Windows:
venv\Scripts\activate
# On macOS/Linux:
source venv/bin/activate
```

### 3. Install Python Dependencies

```bash
pip install -r requirements.txt
```

### 4. Install Node.js Dependencies

```bash
npm install
```

### 5. Configure Environment Variables

```bash
cp .env.example .env
```

Edit `.env` with your configuration:
- **SEPOLIA_RPC_URL**: Your Infura or Alchemy RPC endpoint
- **DEPLOYER_PRIVATE_KEY**: Your Ethereum wallet private key (for testing only)
- **ETHERSCAN_API_KEY**: For contract verification (optional)

## 🧪 Testing the Setup

### Run Basic Tests

```bash
# Test Python imports
python -c "import torch; import transformers; import flwr; import opacus"

# Test Node.js dependencies
npm list @nomicfoundation/hardhat-toolbox
```

### Verify Dataset Access

```bash
python -c "import pandas as pd; df = pd.read_csv('data/Mental Health Dataset.csv'); print(df.shape)"
```

## 🧰 Development Setup

### IDE Configuration

#### VS Code
1. Install Python extension
2. Install Pylance extension
3. Install Solidity extension (for blockchain development)
4. Configure Python interpreter to use virtual environment

#### Recommended Extensions
- Python
- Pylance
- Solidity
- GitLens
- Jupyter

### Code Formatting

This project uses:
- **Black** for Python code formatting
- **Prettier** for JavaScript/TypeScript
- **ESLint** for JavaScript linting

### Pre-commit Hooks

Install pre-commit hooks for automatic code formatting:

```bash
pip install pre-commit
pre-commit install
```

## 🔧 Troubleshooting

### Common Issues

1. **Python Module Import Errors**
   ```bash
   # Reinstall dependencies
   pip uninstall -r requirements.txt
   pip install -r requirements.txt
   ```

2. **Node.js Dependency Issues**
   ```bash
   # Clear npm cache and reinstall
   npm cache clean --force
   rm -rf node_modules package-lock.json
   npm install
   ```

3. **Virtual Environment Issues**
   ```bash
   # Recreate virtual environment
   deactivate
   rm -rf venv
   python -m venv venv
   venv\Scripts\activate  # Windows
   # or source venv/bin/activate  # macOS/Linux
   pip install -r requirements.txt
   ```

4. **Dataset Loading Issues**
   ```bash
   # Check file permissions
   ls -la data/
   # Ensure CSV files are not corrupted
   head -n 5 data/Mental Health Dataset.csv
   ```

### Environment Variables

Ensure your `.env` file contains:
```bash
SEPOLIA_RPC_URL=https://sepolia.infura.io/v3/YOUR_INFURA_KEY
DEPLOYER_PRIVATE_KEY=your_private_key_here
ETHERSCAN_API_KEY=your_etherscan_api_key
```

## 📋 System Requirements Summary

| Component | Minimum | Recommended |
|----------|---------|-------------|
| Python | 3.8 | 3.10+ |
| RAM | 8GB | 16GB+ |
| Storage | 5GB | 10GB+ |
| Disk Speed | HDD | SSD |
| OS | Windows 10+, Ubuntu 20.04+, macOS 10.15+ | |

## 🔄 Updating Dependencies

### Python Dependencies
```bash
# Update requirements.txt
pip freeze > requirements.txt
# Or update specific packages
pip install --upgrade package-name
```

### Node.js Dependencies
```bash
# Update package.json
npm update
# Or update specific packages
npm install package-name@latest
```

## 📊 Performance Monitoring

Monitor system resources during training:
```bash
# Linux/macOS
htop
# Windows
Task Manager
```

## 📚 Additional Resources

- [Hugging Face Transformers Documentation](https://huggingface.co/docs/transformers/)
- [Flower Federated Learning Documentation](https://flower.dev/docs/)
- [Opacus Differential Privacy Documentation](https://opacus.ai/docs/)
- [Hardhat Ethereum Development Guide](https://hardhat.org/guides/)