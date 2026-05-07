# Experimental Setup and Evaluation

This document explains how to run the various experiments included in this privacy-preserving federated learning system for mental health classification.

## 🧪 Experiment Types

The repository includes several experimental setups to evaluate different aspects of the privacy-preserving FL system:

1. **Centralized Baseline**: Standard centralized training for comparison
2. **FL Baseline**: Federated learning without privacy mechanisms
3. **DP Single Client**: Differential privacy with single client
4. **Epsilon Sweep**: Analysis of privacy budget impact
5. **Ablation Studies**: Evaluating individual privacy components

## 📊 Running Experiments

### Prerequisites

Before running experiments, ensure:
1. All dependencies are installed (`pip install -r requirements.txt`)
2. Environment variables are configured (`.env` file)
3. Datasets are available in `data/` directory
4. Virtual environment is activated

### 1. Centralized Baseline

```bash
python experiments/centralized_baseline.py
```

This experiment trains a model centrally on the combined dataset and serves as a performance baseline.

### 2. Federated Learning Baseline

```bash
python experiments/fl_non_dp_baseline.py
```

This experiment runs federated learning without any privacy mechanisms to establish a baseline for FL performance.

### 3. Differential Privacy Single Client

```bash
python experiments/dp_single_client.py
```

This experiment demonstrates differential privacy with a single client to understand privacy-utility trade-offs.

### 4. Epsilon Sweep

```bash
python experiments/epsilon_sweep.py
```

This experiment analyzes the impact of different privacy budgets (ε values) on model performance.

### 5. Ablation Studies

```bash
python experiments/ablation_freezing.py
```

This experiment evaluates the impact of different model freezing strategies on federated learning performance.

## 📈 Results Organization

Experiment results are stored in `experiments/results/` directory:

- **JSON files**: Detailed experiment logs and metrics
- **CSV files**: Summary statistics for easy analysis
- **Checkpoint files**: Intermediate model states (excluded from git)

## 📊 Analyzing Results

### Using the Dashboard

Launch the Streamlit dashboard to visualize results:

```bash
streamlit run dashboard/app.py
```

The dashboard provides:
- Performance comparison charts
- Privacy utility trade-off plots
- Experiment result summaries
- Interactive data exploration

### Manual Analysis

Results can be analyzed programmatically:

```python
import json
import pandas as pd

# Load experiment results
with open('experiments/results/baseline_centralized_non_dp.json') as f:
    results = json.load(f)

# Convert to DataFrame for analysis
df = pd.DataFrame(results)
print(df.describe())
```

## 📊 Experiment Parameters

### Configuration File

All experiments are configured through `config/config.yaml`:

```yaml
# Model parameters
model:
  name: "distilbert-base-uncased"
  num_labels: 7
  max_seq_length: 256

# Data parameters
data:
  test_ratio: 0.15
  val_ratio: 0.1
  batch_size: 8

# Federated Learning parameters
fl:
  num_rounds: 10
  clients_per_round: 5
  local_epochs: 3

# Differential Privacy parameters
privacy:
  enabled: true
  target_epsilon: 2.0
  max_grad_norm: 1.0
```

## 📊 Reproducing Results

To reproduce experimental results:

1. **Set consistent random seeds**:
   ```python
   import random
   import numpy as np
   import torch
   
   random.seed(42)
   np.random.seed(42)
   torch.manual_seed(42)
   ```

2. **Use identical configuration**:
   - Same `config/config.yaml`
   - Same dataset versions
   - Same hardware/environment

3. **Run experiments sequentially**:
   ```bash
   python experiments/centralized_baseline.py
   python experiments/fl_non_dp_baseline.py
   python experiments/dp_single_client.py
   python experiments/epsilon_sweep.py
   python experiments/ablation_freezing.py
   ```

## 📊 Visualization Scripts

Several scripts are included for result visualization:

### Generate Figures

```bash
python experiments/figures/generate_figures.py
```

This script creates publication-quality figures for paper preparation.

### Custom Visualization

```python
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd

# Load results
df = pd.read_csv('experiments/results/fl_non_dp_baseline.csv')

# Create performance plot
plt.figure(figsize=(10, 6))
sns.lineplot(data=df, x='round', y='accuracy')
plt.title('FL Accuracy Over Rounds')
plt.xlabel('Round')
plt.ylabel('Accuracy')
plt.savefig('results/fl_accuracy.png')
```

## 📊 Expected Output Format

Each experiment generates:
- **Detailed JSON logs** with metrics per round
- **Summary CSV files** with key statistics
- **Model checkpoints** (not committed to git)
- **TensorBoard logs** (if enabled)

Example JSON structure:
```json
{
  "experiment": "centralized_baseline",
  "metrics": {
    "train_loss": 0.5,
    "val_loss": 0.6,
    "test_accuracy": 0.89,
    "macro_f1": 0.88
  },
  "rounds": [
    {
      "round": 1,
      "train_loss": 0.7,
      "val_loss": 0.8,
      "accuracy": 0.85
    }
  ]
}
```

## 🧪 Advanced Experimentation

### Modifying Parameters

To customize experiments, modify `config/config.yaml`:

```yaml
# Change number of FL rounds
fl:
  num_rounds: 20

# Adjust privacy budget
privacy:
  target_epsilon: 1.0

# Modify data partitioning
partitioning:
  num_clients: 15
  dirichlet_alpha: 0.3
```

### Running Specific Configurations

```bash
# Run with custom config
python experiments/fl_non_dp_baseline.py --config custom_config.yaml
```

## 📊 Performance Metrics

The system tracks these key metrics:

1. **Accuracy**: Overall classification accuracy
2. **Macro F1 Score**: Balanced measure across all classes
3. **Loss**: Cross-entropy loss during training
4. **Privacy Budget**: ε-DP consumption
5. **Communication Efficiency**: Gradient sizes and transmission costs

## 📊 Experimental Validation

To validate experiment results:

1. **Reproducibility Check**:
   - Run same experiment multiple times
   - Compare metrics within ±2% tolerance

2. **Cross-Validation**:
   - Use different data splits
   - Validate consistency across subsets

3. **Baseline Comparison**:
   - Compare FL results against centralized baseline
   - Ensure privacy mechanisms don't degrade performance excessively

## 📚 Related Papers

This experimental setup is based on:
- [Privacy-Preserving Federated Learning for Mental Health Applications]
- [Differential Privacy in Federated Learning Systems]
- [Secure Aggregation in Distributed Machine Learning]

## 📋 Troubleshooting

### Common Issues

1. **Memory Errors**:
   ```bash
   # Reduce batch size in config.yaml
   data:
     batch_size: 4
   ```

2. **GPU Memory Issues**:
   ```bash
   # Use CPU fallback
   export CUDA_VISIBLE_DEVICES=""
   ```

3. **Dataset Loading Failures**:
   ```bash
   # Verify CSV integrity
   head -n 10 data/Mental Health Dataset.csv
   ```

### Debugging Tips

1. **Enable verbose logging**:
   ```bash
   export LOG_LEVEL=DEBUG
   ```

2. **Check intermediate results**:
   ```bash
   # Inspect checkpoint files
   ls experiments/results/checkpoints/
   ```

3. **Validate configuration**:
   ```bash
   python -c "import yaml; print(yaml.safe_load(open('config/config.yaml')))"
   ```