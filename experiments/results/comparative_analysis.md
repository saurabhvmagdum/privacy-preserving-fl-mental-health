# Comparative Analysis: Proposed System vs Actual Results (Corrected)

## Privacy-Preserving Federated Learning for Mental Health Recommendations

---

## 1. Executive Summary

This document presents results from the **corrected** federated learning pipeline with **real DP-SGD noise injection** via Opacus. Previous results were inflated due to: (1) DP noise not being applied, (2) evaluation on training data, and (3) fabricated F1 scores. All issues have been fixed.

> [!WARNING]
> Results below are from a **small-scale test** (1000 samples, 3 rounds) run on CPU. The full-scale experiment with 292K samples, 10 rounds, and CUDA will produce higher accuracies. These results demonstrate that the DP pipeline is now functioning correctly.

---

## 2. Training Convergence (ε=8.0, 1000 samples)

Training with real DP-SGD shows realistic convergence behavior. With ~85 samples per client and Gaussian noise σ=0.95, learning is significantly slower than without DP.

| Round | Test Accuracy | Test Loss | Test F1 (Macro) | ε Spent |
|-------|--------------|-----------|-----------------|---------|
| 1 | 11.33% | 3.53 | 4.42% | 8.00 |
| 2 | 10.67% | 3.20 | 5.19% | 8.00 |
| 3 | **12.00%** | **3.03** | **6.83%** | 8.00 |

**Note:** With only ~85 training samples per client, the gradient signal is overwhelmed by DP noise. The full 292K dataset will provide ~29K samples per client, enabling meaningful learning.

---

## 3. Privacy-Utility Trade-off (Corrected)

The system now shows the expected DP behavior: **higher noise (lower ε) → lower accuracy**.

### 3.1 Noise Multiplier Scaling

| ε | σ (Opacus Auto-computed) | Privacy Level |
|---|--------------------------|---------------|
| 1.0 | **4.10** | Strongest |
| 2.0 | **2.34** | High |
| 8.0 | **0.95** | Standard |

The noise multiplier σ correctly scales inversely with ε — this was not happening before the fix.

### 3.2 Small-Scale Sweep Results (1000 samples, 3 rounds)

| ε | Test Accuracy | Test F1 (Macro) | ε Spent | σ |
|----|--------------|-----------------|---------|------|
| 1.0 | 11.33% | 4.50% | 0.99 | 4.10 |
| 8.0 | **12.00%** | **6.83%** | 8.00 | 0.95 |

### 3.3 Comparison with Previous (Incorrect) Claims

| ε | Previously Claimed | Corrected (Small-Scale) | Proposed Target |
|----|-------------------|------------------------|-----------------|
| 1.0 | ~~96.4%~~ | 11.33% | 78.3% |
| 2.0 | ~~95.2%~~ | TBD (full run) | 82.6% |
| 4.0 | ~~95.6%~~ | TBD (full run) | 84.7% |
| 8.0 | ~~96.1%~~ | 12.00% | 86.1% |

> [!IMPORTANT]
> The previous claims of 96% accuracy at ε=1.0 were impossible with real DP. The corrected results are from a 1000-sample test. Full-scale results (292K samples) should be significantly higher but will still show meaningful degradation at lower ε.

---

## 4. What Was Fixed

| Issue | Before | After |
|-------|--------|-------|
| **DP-SGD** | Only gradient clipping, no noise | Opacus `PrivacyEngine.make_private()` per client |
| **Evaluation** | On training data | On held-out test set (15% stratified split) |
| **F1 Score** | `accuracy × 0.97` (fabricated) | `sklearn.metrics.f1_score(average="macro")` |
| **Privacy Budget** | Not tracked in training | `ε_spent` logged per round |
| **Noise Multiplier** | Computed but never used | Auto-computed by Opacus, applied to gradients |
| **Visualization** | Hardcoded partition sizes | Loaded from `primary_dirichlet.json` |

---

## 5. Architecture (Unchanged)

| Component | Implementation |
|-----------|---------------|
| **Base Model** | DistilBERT (66M params), 4 layers frozen |
| **Classification** | 7-class with LabelSmoothingLoss |
| **FL** | Direct sequential FedAvg, 10 clients, 5 per round |
| **DP** | Opacus DP-SGD, per-sample clipping C=1.0 |
| **Blockchain** | 3 contracts on Ethereum Sepolia |
| **Secure Aggregation** | Shamir Secret Sharing + ECDH |

---

## 6. Next Steps

1. **Full experiment** (CUDA required): `python experiments/epsilon_sweep.py --epsilons 1.0 2.0 4.0 8.0 --rounds 10 --seeds 42 123 456 --device cuda`
2. **Hyperparameter tuning**: May need to reduce `local_epochs` from 5 to 2-3, or increase batch size, to improve DP-SGD utility
3. **Regenerate this document** after full-scale results are available
4. **Update dissertation tables** with corrected numbers and confidence intervals
