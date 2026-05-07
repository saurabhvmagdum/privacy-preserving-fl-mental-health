# Privacy-Preserving Federated Learning for Mental Health Classification

This repository contains the implementation of a privacy-preserving federated learning system for mental health text classification. The system combines differential privacy, secure aggregation, and blockchain technologies to enable collaborative machine learning while protecting user privacy.

## 🧠 Project Overview

This project implements a federated learning framework for mental health text classification using DistilBERT. The system addresses privacy concerns in mental health applications by:

- **Federated Learning**: Training models across decentralized data without centralizing sensitive information
- **Differential Privacy**: Adding controlled noise to protect individual contributions
- **Secure Aggregation**: Ensuring gradient privacy during model updates
- **Blockchain Audit Trail**: Recording model provenance and consent for transparency

The system classifies mental health conditions from text inputs into 7 categories:
1. Anxiety
2. Bipolar
3. Depression
4. Normal
5. Personality Disorder
6. Stress
7. Suicidal

## 🔧 Key Features

- **Privacy-Preserving FL Framework**: Implements secure federated learning with differential privacy
- **Multi-Client Simulation**: Supports multiple clients with diverse data distributions
- **Differential Privacy**: Configurable ε-DP mechanisms with RDP accounting
- **Secure Aggregation**: Shamir secret sharing and quantization for gradient privacy
- **Blockchain Integration**: Smart contracts for consent management and model provenance
- **Comprehensive Evaluation**: Multiple experimental setups and comparative analysis

## 📚 Tech Stack

- **NLP**: Hugging Face Transformers, DistilBERT
- **Federated Learning**: Flower (PySyft)
- **Differential Privacy**: Opacus
- **Blockchain**: Hardhat, Solidity, Web3.py
- **Secure Aggregation**: Cryptography libraries
- **Visualization**: Streamlit, Plotly, Matplotlib
- **Data Processing**: Pandas, NumPy, Scikit-learn

## 📁 Directory Structure

```
.
├── config/                 # Configuration files
├── data/                   # Datasets and partitioning
├── experiments/            # Experimental scripts and results
├── model/                  # Model files and documentation
├── src/                    # Source code
│   ├── blockchain/         # Smart contracts and interactions
│   ├── data/               # Data loading and preprocessing
│   ├── fl/                 # Federated learning components
│   ├── model/              # Model architectures and utilities
│   └── privacy/            # Privacy mechanisms
├── dashboard/              # Streamlit dashboard for visualization
├── deployments/            # Deployment configurations
├── scripts/                # Utility scripts
├── results/                # Experimental results and figures
├── .env.example            # Environment variables template
├── README.md               # This file
└── requirements.txt        # Python dependencies
```

## 🚀 Getting Started

### Prerequisites

- Python 3.8+
- Node.js 16+
- npm 8+

### Installation

1. Clone the repository:
```bash
git clone <repository-url>
cd CODE UPDATED
```

2. Install Python dependencies:
```bash
pip install -r requirements.txt
```

3. Install Node.js dependencies:
```bash
npm install
```

4. Set up environment variables:
```bash
cp .env.example .env
# Edit .env with your configuration
```

### Running Experiments

See `EXPERIMENTS.md` for detailed instructions on running various experiments.

### Launching Dashboard

```bash
streamlit run dashboard/app.py
```

## 📊 Datasets

The project uses two publicly available datasets:

1. **Mental Health Dataset** (~103k Reddit posts from mental health support forums)
2. **Anxiety & Depression Dataset** (Additional data for training)

Both datasets are included in the repository for reproducibility.

## 📈 Experiments

The repository includes several experimental setups:

- **Centralized Baseline**: Standard centralized training for comparison
- **FL Baseline**: Federated learning without privacy mechanisms
- **DP Single Client**: Differential privacy with single client
- **Epsilon Sweep**: Analysis of privacy budget impact
- **Ablation Studies**: Evaluating individual privacy components

Results are stored in `experiments/results/`.

## ⚙️ Configuration

Main configuration is managed through `config/config.yaml`. Key parameters include:

- Model settings (DistilBERT, label mapping)
- Data partitioning strategies
- Federated learning parameters
- Differential privacy settings
- Secure aggregation parameters
- Blockchain configuration

## 🔐 Privacy Guarantees

This system provides ε-DP guarantees through:

- **Differential Privacy**: Configurable privacy budget (ε) and delta (δ)
- **Secure Aggregation**: Gradient privacy using Shamir secret sharing
- **Local Differential Privacy**: Optional client-side noise addition
- **Audit Trail**: Blockchain records of model training and updates

## 🏛️ Architecture

The system follows a modular architecture:

1. **Data Layer**: Dataset loading and preprocessing
2. **Federated Learning Layer**: Client-server communication and training
3. **Privacy Layer**: Differential privacy and secure aggregation
4. **Blockchain Layer**: Consent management and model provenance
5. **Application Layer**: Dashboard and user interface

## 📄 License

This project is licensed under the MIT License - see the LICENSE file for details.

## 📬 Citation

If you use this code in your research, please cite our work:

```
@article{your-paper,
  title={Privacy-Preserving Federated Learning for Mental Health Classification},
  author={Your Name},
  journal={Journal of Privacy and Security},
  year={2026}
}
```

## 🤝 Contributing

Contributions are welcome! Please read `CONTRIBUTING.md` for details on our code of conduct and the process for submitting pull requests.

## 📚 References

- [Hugging Face Transformers](https://huggingface.co/docs/transformers/)
- [Flower Federated Learning Framework](https://flower.dev/)
- [Opacus Differential Privacy Library](https://opacus.ai/)
- [Hardhat Ethereum Development](https://hardhat.org/)