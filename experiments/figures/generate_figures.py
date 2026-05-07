"""Generate publication figures for FL + DP mental health experiments.

This script creates the following figures (saved as PNG with white background):

1. fig_baseline_bar.png
   - Bar chart comparing centralized vs FL baseline (accuracy and macro-F1).
2. fig_fl_convergence.png
   - Line plot of FL accuracy over rounds for each seed + mean.
3. fig_dp_smallscale_bar.png
   - Bar chart of small-scale DP-SGD validation (accuracy and F1 vs epsilon).
4. fig_dp_training_dynamics.png
   - Line plots of small-scale DP training dynamics over rounds.
5. fig_architecture_time_accuracy.png
   - Dual-axis bar/line plot for architecture comparison (time/round and accuracy).
"""

import matplotlib.pyplot as plt
import numpy as np

# Global style: white background, journal-like
plt.rcParams.update({
    "figure.dpi": 300,
    "savefig.dpi": 300,
    "figure.facecolor": "white",
    "axes.facecolor": "white",
    "savefig.facecolor": "white",
    "font.size": 11,
    "axes.spines.top": False,
    "axes.spines.right": False
})

# ----------------------------
# 1. Baseline performance plot
# ----------------------------

configs = ["Centralized", "FL Baseline"]
acc = [99.97, 98.49]
acc_std = [0.03, 0.16]
f1 = [0.9997, 0.9561]
f1_std = [0.0002, 0.0217]

x = np.arange(len(configs))
width = 0.35

fig, ax1 = plt.subplots(figsize=(4.0, 3.0))

ax1.bar(
    x - width / 2,
    acc,
    width,
    yerr=acc_std,
    label="Accuracy (%)",
    color="#4c72b0",
    capsize=4,
)
ax1.set_ylabel("Accuracy (%)")
ax1.set_xticks(x)
ax1.set_xticklabels(configs, rotation=15)
ax1.set_ylim(95, 100.5)

ax2 = ax1.twinx()
ax2.bar(
    x + width / 2,
    np.array(f1) * 100,
    width,
    yerr=np.array(f1_std) * 100,
    label="Macro F1 (%)",
    color="#55a868",
    capsize=4,
)
ax2.set_ylabel("Macro F1 (%)")
ax2.set_ylim(94, 101)

handles1, labels1 = ax1.get_legend_handles_labels()
handles2, labels2 = ax2.get_legend_handles_labels()
ax1.legend(
    handles1 + handles2,
    labels1 + labels2,
    loc="lower left",
    frameon=False,
)

plt.tight_layout()
plt.savefig("fig_baseline_bar.png")
plt.close(fig)

# ---------------------------------------
# 2. FL convergence over rounds (measured)
# ---------------------------------------

rounds = np.array([1, 2, 3])
seed_42 = np.array([80.89, 93.01, 98.69])
seed_123 = np.array([79.34, 97.81, 98.48])
seed_456 = np.array([91.36, 98.12, 98.31])
mean_acc = np.array([83.86, 96.31, 98.49])

fig, ax = plt.subplots(figsize=(4.0, 3.0))

ax.plot(rounds, seed_42, marker="o", label="Seed 42", color="#4c72b0")
ax.plot(rounds, seed_123, marker="s", label="Seed 123", color="#55a868")
ax.plot(rounds, seed_456, marker="^", label="Seed 456", color="#c44e52")
ax.plot(rounds, mean_acc, marker="D", label="Mean", color="black", linestyle="--")

ax.set_xlabel("Communication Round")
ax.set_ylabel("Test Accuracy (%)")
ax.set_xticks(rounds)
ax.set_ylim(75, 100.5)
ax.legend(loc="lower right", frameon=False)

plt.tight_layout()
plt.savefig("fig_fl_convergence.png")
plt.close(fig)

# ------------------------------------------------------
# 3. Small-scale DP-SGD validation: accuracy and F1 vs ε
# ------------------------------------------------------

epsilons = [1.0, 4.0, 8.0]
acc_dp = [11.33, 10.67, 12.00]
f1_dp = [0.045, 0.052, 0.068]

x = np.arange(len(epsilons))
width = 0.35

fig, ax1 = plt.subplots(figsize=(4.0, 3.0))

ax1.bar(
    x - width / 2,
    acc_dp,
    width,
    label="Accuracy (%)",
    color="#4c72b0",
)
ax1.set_ylabel("Accuracy (%)")
ax1.set_xticks(x)
ax1.set_xticklabels([f"ε={e}" for e in epsilons])
ax1.set_ylim(0, 25)

ax2 = ax1.twinx()
ax2.bar(
    x + width / 2,
    np.array(f1_dp) * 100,
    width,
    label="Macro F1 (%)",
    color="#55a868",
)
ax2.set_ylabel("Macro F1 (%)")
ax2.set_ylim(0, 15)

handles1, labels1 = ax1.get_legend_handles_labels()
handles2, labels2 = ax2.get_legend_handles_labels()
ax1.legend(
    handles1 + handles2,
    labels1 + labels2,
    loc="upper left",
    frameon=False,
)

plt.tight_layout()
plt.savefig("fig_dp_smallscale_bar.png")
plt.close(fig)

# ------------------------------------------------
# 4. Small-scale DP training dynamics over rounds
# ------------------------------------------------

rounds = np.array([1, 2, 3])
acc_dyn = np.array([11.33, 12.00, 10.67])
loss_dyn = np.array([3.442, 3.301, 3.217])
f1_dyn = np.array([0.044, 0.057, 0.052])
train_acc_dyn = np.array([19.08, 11.92, 7.83])

fig, ax1 = plt.subplots(figsize=(4.0, 3.0))

ax1.plot(rounds, acc_dyn, marker="o", label="Test Accuracy (%)", color="#4c72b0")
ax1.plot(rounds, train_acc_dyn, marker="s", label="Train Accuracy (%)", color="#55a868")
ax1.set_xlabel("Communication Round")
ax1.set_ylabel("Accuracy (%)")
ax1.set_xticks(rounds)
ax1.set_ylim(0, 30)

ax2 = ax1.twinx()
ax2.plot(
    rounds,
    loss_dyn,
    marker="^",
    label="Test Loss",
    color="#c44e52",
    linestyle="--",
)
ax2.plot(
    rounds,
    f1_dyn * 100,
    marker="D",
    label="Macro F1 (%)",
    color="#8172b3",
    linestyle=":",
)
ax2.set_ylabel("Loss / Macro F1 (%)")
ax2.set_ylim(0, 4)

handles1, labels1 = ax1.get_legend_handles_labels()
handles2, labels2 = ax2.get_legend_handles_labels()
ax1.legend(
    handles1 + handles2,
    labels1 + labels2,
    loc="center right",
    frameon=False,
)

plt.tight_layout()
plt.savefig("fig_dp_training_dynamics.png")
plt.close(fig)

# -------------------------------------------------------------
# 5. Architecture comparison: accuracy and time per round/epoch
# -------------------------------------------------------------

configs = ["Centralized", "FL Baseline", "FL + DP-SGD"]
acc_arch = [99.97, 98.49, (11.33 + 12.00) / 2.0]  # mid of 10.67–12.00
time_arch = [5747, 7724, 349]  # seconds: per epoch / per round

x = np.arange(len(configs))
width = 0.35

fig, ax1 = plt.subplots(figsize=(4.5, 3.0))

ax1.bar(
    x - width / 2,
    acc_arch,
    width,
    color="#4c72b0",
    label="Accuracy (%)",
)
ax1.set_ylabel("Accuracy (%)")
ax1.set_xticks(x)
ax1.set_xticklabels(configs, rotation=15)
ax1.set_ylim(0, 105)

ax2 = ax1.twinx()
ax2.plot(
    x + width / 2,
    time_arch,
    marker="o",
    color="#c44e52",
    label="Time (s)",
)
ax2.set_ylabel("Time per epoch/round (s)")

handles1, labels1 = ax1.get_legend_handles_labels()
handles2, labels2 = ax2.get_legend_handles_labels()
ax1.legend(
    handles1 + handles2,
    labels1 + labels2,
    loc="upper right",
    frameon=False,
)

plt.tight_layout()
plt.savefig("fig_architecture_time_accuracy.png")
plt.close(fig)

print("Figures generated:")
for fname in [
    "fig_baseline_bar.png",
    "fig_fl_convergence.png",
    "fig_dp_smallscale_bar.png",
    "fig_dp_training_dynamics.png",
    "fig_architecture_time_accuracy.png",
]:
    print(" -", fname)
