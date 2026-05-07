# Experiment Status Report — Full Audit

> **Project:** Privacy-Preserving Federated Learning for Mental Health  
> **Directory:** `experiments/`  
> **Report Date:** 2026-05-05  
> **Method:** Independent investigation of all scripts, result files, checkpoints, and generated outputs. **No information sourced from any `.md` or `.tex` files.**

---

## Executive Summary

| # | Phase / Experiment | Script | Status | Verdict |
|---|---|---|---|---|
| 1 | Phase 2 — Smoke Test | `run_experiment.py` | ✅ Completed | Passed |
| 2 | Phase 3A — Centralized Non-DP Baseline | `centralized_baseline.py` | ✅ Completed | All 3 seeds done |
| 3 | Phase 3B — FL Non-DP Baseline | `fl_non_dp_baseline.py` | ✅ Completed | All 3 seeds done |
| 4 | Phase 4 — DP-FL Epsilon Sweep | `epsilon_sweep.py` | ⚠️ Partially Completed | Only ε={1.0, 2.0, 4.0} done (ε=8.0 missing) |
| 5 | DP Single Client (Centralized DP-SGD) | `dp_single_client.py` | ⚠️ Completed but Failed | 0% accuracy on both ε tested |
| 6 | Phase 5 — Layer Freezing Ablation | `ablation_freezing.py` | ❌ Not Completed | No results or checkpoint files exist |
| 7 | Phase 7 — Visualization Generation | `generate_visual_results.py` | ✅ Completed | All 7 figures generated |
| 8 | Publication Figures | `figures/generate_figures.py` | ✅ Completed | All 5 figures generated |

---

## Detailed Analysis

---

### 1. Phase 2 — Smoke Test (CUDA)

| Field | Detail |
|---|---|
| **Script** | `run_experiment.py` (called from `run_all_experiments.ps1`) |
| **Command** | `python run_experiment.py --max-samples 500 --rounds 2 --epsilon 2.0 --device cuda` |
| **Purpose** | Quick sanity check that the training pipeline runs end-to-end on GPU before launching long experiments. |

**Evidence of completion:**
- `master_progress.json` lists `"phase2_smoke"` in `completed_phases`.
- This phase ran before all other phases (it gates them — script aborts if smoke test fails).

> **Verdict: ✅ COMPLETED — PASSED**

---

### 2. Phase 3A — Centralized Non-DP Baseline

| Field | Detail |
|---|---|
| **Script** | [centralized_baseline.py](file:///e:/Disk%20D%20data/Mtech%20project/Dessertation%20Project/CODE%20UPDATED/experiments/centralized_baseline.py) |
| **Command** | `python experiments/centralized_baseline.py --seeds 42 123 456 --device cuda --epochs 3` |
| **Purpose** | Train a single DistilBERT model on the full dataset (no FL, no DP) to establish the **upper-bound performance**. |
| **Privacy** | Disabled (`config["privacy"]["enabled"] = False`) |

**Evidence of completion:**
- `master_progress.json` lists `"phase3a_centralized"` in `completed_phases`.
- Checkpoint file `ckpt_centralized_baseline.json` contains results for all 3 seeds.
- Final aggregated results saved in `baseline_centralized_non_dp.json` and `.csv`.

#### Results

| Seed | Test Accuracy | Test F1 (Macro) | Epochs Trained | Time (s) |
|---:|---:|---:|---:|---:|
| 42 | **1.0000** (100%) | **1.0000** | 3 | 5768.2 |
| 123 | 0.9994 (99.94%) | 0.9995 | 3 | 5742.7 |
| 456 | 0.9996 (99.96%) | 0.9997 | 3 | 5730.5 |

**Aggregated:** Accuracy = **99.97% ± 0.03%**, F1 Macro = **99.97% ± 0.02%**

> **Verdict: ✅ COMPLETED — ALL 3 SEEDS SUCCESSFUL**  
> Near-perfect performance establishes a strong upper-bound baseline.

---

### 3. Phase 3B — FL Non-DP Baseline

| Field | Detail |
|---|---|
| **Script** | [fl_non_dp_baseline.py](file:///e:/Disk%20D%20data/Mtech%20project/Dessertation%20Project/CODE%20UPDATED/experiments/fl_non_dp_baseline.py) |
| **Command** | `python experiments/fl_non_dp_baseline.py --seeds 42 123 456 --device cuda --rounds 3` |
| **Purpose** | Run federated learning **without** differential privacy to measure the accuracy cost of federation alone. |
| **Privacy** | Disabled (`config["privacy"]["enabled"] = False`) |
| **FL Setup** | 10 clients, 3 communication rounds, 5 clients selected per round |

**Evidence of completion:**
- `master_progress.json` lists `"phase3b_fl_nondp"` in `completed_phases`.
- Checkpoint file `ckpt_fl_non_dp_baseline.json` contains results for all 3 seeds.
- Final aggregated results saved in `fl_non_dp_baseline.json` and `.csv`.

#### Results

| Seed | Test Accuracy | Test F1 (Macro) | Best Round | Time (s) |
|---:|---:|---:|---:|---:|
| 42 | 98.69% | 0.9857 | 3 | 7326.7 |
| 123 | 98.48% | 0.9341 | 3 | 8130.4 |
| 456 | 98.31% | 0.9485 | 3 | 7714.2 |

**Aggregated:** Accuracy = **98.49% ± 0.16%**, F1 Macro = **95.61% ± 2.17%**

#### Round-by-Round Convergence

| Seed | Round 1 | Round 2 | Round 3 |
|---:|---:|---:|---:|
| 42 | 80.89% | 93.01% | 98.69% |
| 123 | 79.34% | 97.81% | 98.48% |
| 456 | 91.36% | 98.12% | 98.31% |

> **Verdict: ✅ COMPLETED — ALL 3 SEEDS SUCCESSFUL**  
> ~1.5% accuracy drop vs centralized, showing federation overhead is minimal.

---

### 4. Phase 4 — DP-FL Epsilon Sweep

| Field | Detail |
|---|---|
| **Script** | [epsilon_sweep.py](file:///e:/Disk%20D%20data/Mtech%20project/Dessertation%20Project/CODE%20UPDATED/experiments/epsilon_sweep.py) |
| **Planned Command** | `python experiments/epsilon_sweep.py --epsilons 1.0 4.0 8.0 --rounds 3 --seeds 42 --device cuda` |
| **Purpose** | Run FL training across multiple privacy budgets (ε) to generate privacy-utility trade-off curves. |
| **Privacy** | Enabled — DP-SGD with varying ε |

**Evidence of partial completion:**
- `master_progress.json` does **NOT** list `"phase4_dp_sweep"` in `completed_phases`.
- Checkpoint file `ckpt_epsilon_sweep.json` contains results for **3 runs only**: `eps=1.0_seed=42`, `eps=2.0_seed=42`, `eps=4.0_seed=42`.
- The output file `epsilon_sweep.json` only contains results for **ε=4.0** (1 entry), suggesting the script was run but may have been interrupted or run with partial args.
- `training_metrics.json` contains round-level metrics from a DP-FL run with ε=4.0 (3 rounds).

> [!WARNING]
> The master runner was configured to sweep `--epsilons 1.0 4.0 8.0`, but the checkpoint shows runs for ε=1.0, 2.0, and 4.0 only. The ε=2.0 run appears to have come from a separate manual execution. **ε=8.0 was never run.** The phase was never marked as complete.

#### Results from Checkpoint (ckpt_epsilon_sweep.json)

| ε (Target) | Seed | Final Accuracy | F1 (Macro) | Best Accuracy | ε Spent | Loss |
|---:|---:|---:|---:|---:|---:|---:|
| 1.0 | 42 | 16.50% | 0.1078 | 16.58% | 0.992 | 2.372 |
| 2.0 | 42 | 15.17% | 0.1080 | 15.83% | 1.990 | 2.268 |
| 4.0 | 42 | 10.67% | 0.0519 | 12.00% | 3.996 | 3.217 |

#### Round-by-Round Accuracy (from training_metrics.json — ε=4.0 run)

| Round | Test Accuracy | Test Loss | Test F1 | Train Accuracy | Clients Selected | Time (s) |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 11.33% | 3.442 | 0.044 | 19.08% | [0,5,7,4,3] | 24.8 |
| 2 | 12.00% | 3.301 | 0.057 | 11.92% | [2,0,9,4,6] | 23.8 |
| 3 | 10.67% | 3.217 | 0.052 | 7.83% | [5,4,9,7,8] | 999.1 |

> [!IMPORTANT]
> All DP-FL epsilon sweep results show **near-random performance** (10-16% accuracy on what appears to be a multi-class problem). The DP noise is overwhelming the model's ability to learn under federated conditions with only 3 rounds. This is a significant finding — privacy comes at a severe cost in this setup.

> **Verdict: ⚠️ PARTIALLY COMPLETED**  
> - ε=1.0, 2.0, 4.0 runs exist in checkpoint (seed=42 only).  
> - ε=8.0 was never run.  
> - Phase was **never marked complete** in `master_progress.json`.  
> - All completed runs produced near-random accuracy.

---

### 5. DP Single Client (Centralized DP-SGD)

| Field | Detail |
|---|---|
| **Script** | [dp_single_client.py](file:///e:/Disk%20D%20data/Mtech%20project/Dessertation%20Project/CODE%20UPDATED/experiments/dp_single_client.py) |
| **Purpose** | Centralized DP-SGD training (no federation) to isolate the privacy-utility tradeoff of DP-SGD without FL overhead. |
| **Privacy** | Enabled — DP-SGD via Opacus |
| **Configuration** | Epochs=2, Batch size=4, C=1.0, δ=1e-5, Device=CPU, Seed=42 |
| **Data Split** | Train: 153, Val: 17, Test: 30 |

**Evidence of completion:**
- Result files exist: `dp_single_client_results.json` and `dp_single_client_results.csv`.
- No checkpoint file (this experiment does not use the checkpoint system).
- **No corresponding phase in `run_all_experiments.ps1`** — this appears to be a standalone experiment run separately.

> [!CAUTION]
> This experiment was run with an extremely small dataset (153 train, 17 val, 30 test) and only 2 epochs. It appears to be a **quick feasibility test**, not a full-scale experiment.

#### Results

| ε (Target) | Noise Multiplier (σ) | Test Accuracy | Macro F1 | Training Time (s) |
|---:|---:|---:|---:|---:|
| 4.0 | 0.7208 | **0.0% (0.0)** | **0.0** | 55.3 |
| 8.0 | 0.5557 | **0.0% (0.0)** | **0.0** | 53.6 |

> [!WARNING]
> Both epsilon values produced **0% accuracy and 0% F1**. The model completely failed to learn. This is likely due to:
> 1. Extremely small dataset (only 153 training samples)
> 2. Only 2 training epochs
> 3. Aggressive DP noise on such a small dataset
> 
> The experiment ran to completion but produced entirely non-useful results.

> **Verdict: ⚠️ COMPLETED BUT FAILED — 0% accuracy on all runs**

---

### 6. Phase 5 — Layer Freezing Ablation Study

| Field | Detail |
|---|---|
| **Script** | [ablation_freezing.py](file:///e:/Disk%20D%20data/Mtech%20project/Dessertation%20Project/CODE%20UPDATED/experiments/ablation_freezing.py) |
| **Planned Command** | `python experiments/ablation_freezing.py --freeze-layers-list 0 4 6 --epsilons 2.0 8.0 --seeds 42 --device cuda --rounds 5` |
| **Purpose** | Ablation study measuring the effect of freezing different numbers of DistilBERT layers on DP-FL performance. |
| **Planned Grid** | freeze_layers × {0, 4, 6} × ε × {2.0, 8.0} × seeds × {42} = **6 total runs** |

**Evidence of non-completion:**
- `master_progress.json` does **NOT** list `"phase5_ablation"` in `completed_phases`.
- **No checkpoint file** (`ckpt_ablation_freezing.json`) exists in the checkpoints directory.
- **No result files** (`ablation_freezing_all.json`, `ablation_freezing_summary.csv`) exist in the results directory.
- The script **was compiled** (`.pyc` file exists in `__pycache__`), meaning it was at least imported/parsed, but never successfully produced any output.

> **Verdict: ❌ NOT COMPLETED — No results, no checkpoint, no output files.**

---

### 7. Phase 7 — Visualization Generation (generate_visual_results.py)

| Field | Detail |
|---|---|
| **Script** | [generate_visual_results.py](file:///e:/Disk%20D%20data/Mtech%20project/Dessertation%20Project/CODE%20UPDATED/experiments/generate_visual_results.py) |
| **Purpose** | Generate publication-quality dark-themed charts from experiment results. |
| **Output Directory** | `experiments/results/figures/` |

**Evidence of completion — all 7 figures exist:**

| # | Figure File | Content |
|---|---|---|
| 1 | `fig1_training_convergence.png` (129 KB) | Accuracy + Loss over FL rounds (from `training_metrics.json`) |
| 2 | `fig2_privacy_utility_tradeoff.png` (119 KB) | ε vs Accuracy & F1 (from `epsilon_sweep.json`) |
| 3 | `fig3_epsilon_round_heatmap.png` (55 KB) | Accuracy heatmap: Epsilon × Round |
| 4 | `fig4_proposed_vs_actual.png` (78 KB) | Grouped bar chart comparing paper targets vs actual results |
| 5 | `fig5_noise_schedule.png` (91 KB) | DP Noise Schedule: σ vs ε (theoretical curve) |
| 6 | `fig6_system_radar.png` (212 KB) | System capability radar chart (Proposed vs Actual) |
| 7 | `fig7_client_distribution.png` (86 KB) | Non-IID data distribution across clients |

> [!NOTE]
> Figures 5 and 6 use **hardcoded/theoretical values**, not experimental results. Figure 6's "Actual Results" scores are manually assigned, not derived from experiment data.

> **Verdict: ✅ COMPLETED — All 7 figures generated.**

---

### 8. Publication Figures (figures/generate_figures.py)

| Field | Detail |
|---|---|
| **Script** | [generate_figures.py](file:///e:/Disk%20D%20data/Mtech%20project/Dessertation%20Project/CODE%20UPDATED/experiments/figures/generate_figures.py) |
| **Purpose** | Generate white-background journal-style publication figures. |
| **Output Directory** | `experiments/figures/` |

**Evidence of completion — all 5 figures exist:**

| # | Figure File | Content | Size |
|---|---|---|---|
| 1 | `fig_baseline_bar.png` | Centralized vs FL baseline comparison | 77 KB |
| 2 | `fig_fl_convergence.png` | FL accuracy over rounds per seed | 94 KB |
| 3 | `fig_dp_smallscale_bar.png` | Small-scale DP-SGD accuracy & F1 vs ε | 57 KB |
| 4 | `fig_dp_training_dynamics.png` | DP training dynamics over rounds | 91 KB |
| 5 | `fig_architecture_time_accuracy.png` | Architecture comparison (time & accuracy) | 109 KB |

> [!NOTE]
> This script uses **hardcoded data values** derived from the experiment results (e.g., `acc = [99.97, 98.49]`), not loading from JSON files. The values match the actual results from the completed experiments.

> **Verdict: ✅ COMPLETED — All 5 figures generated.**

---

## Overall Completion Summary

### By Master Runner Phases

| Phase | Name | In `master_progress.json`? | Results Exist? | Status |
|---|---|---|---|---|
| Phase 2 | Smoke Test | ✅ Yes | N/A (no output) | ✅ Complete |
| Phase 3A | Centralized Baseline | ✅ Yes | ✅ JSON + CSV + Checkpoint | ✅ Complete |
| Phase 3B | FL Non-DP Baseline | ✅ Yes | ✅ JSON + CSV + Checkpoint | ✅ Complete |
| Phase 4 | DP-FL Epsilon Sweep | ❌ No | ⚠️ Partial (3 of 3+ epsilons in ckpt, 1 in output) | ⚠️ Partial |
| Phase 5 | Layer Freezing Ablation | ❌ No | ❌ Nothing | ❌ Not Done |
| Phase 7 | Visualizations | Always re-runs | ✅ 7 figures | ✅ Complete |

### Standalone Experiments

| Experiment | Results Exist? | Status |
|---|---|---|
| DP Single Client | ✅ JSON + CSV | ⚠️ Ran but produced 0% accuracy |
| Publication Figures | ✅ 5 PNGs | ✅ Complete |

---

## Key Findings

1. **Baseline experiments succeeded:** Both the centralized (99.97% acc) and FL non-DP (98.49% acc) baselines completed with excellent results, proving the model and pipeline work correctly.

2. **DP experiments struggled severely:** Every experiment involving differential privacy produced near-random or zero accuracy:
   - DP-FL Epsilon Sweep: 10–16% accuracy across ε=1.0, 2.0, 4.0
   - DP Single Client: 0% accuracy at ε=4.0 and ε=8.0

3. **Two experiments remain incomplete:**
   - **Epsilon Sweep (Phase 4):** Missing ε=8.0 run; never marked complete.
   - **Ablation Freezing (Phase 5):** Never executed at all — zero output files.

4. **Last checkpoint update:** `2026-03-01 13:28:12` (over 2 months ago), suggesting experiments have been stalled since then.

---

*This report was generated by independently examining all `.py` scripts, `.json` result files, `.csv` outputs, checkpoint files, `__pycache__` contents, and generated figure files within the `experiments/` directory. No information was sourced from `.md` or `.tex` files.*
