
from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt


# --------------------------------------------------
# 1. Load experiment results
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[2]

INPUT_FILE = PROJECT_ROOT / "outputs" / "q_learning_dqn_comparison.csv"
OUTPUT_FILE = PROJECT_ROOT / "outputs" / "algorithm_comparison_dashboard.png"

data = pd.read_csv(INPUT_FILE)

algorithms = data["algorithm"].tolist()

print("\nNEURALQUEST")
print("ALGORITHM COMPARISON VISUALIZATION")
print("=" * 50)

print("\nLoaded experiment results:")
print(data.to_string(index=False))


# --------------------------------------------------
# 2. Create dashboard
# --------------------------------------------------

fig, axes = plt.subplots(2, 2, figsize=(14, 10))

fig.suptitle(
    "NeuralQuest | Q-Learning vs Deep Q-Network",
    fontsize=17,
    fontweight="bold"
)

fig.subplots_adjust(
    hspace=0.35,
    wspace=0.25,
    top=0.90,
    bottom=0.09
)


# --------------------------------------------------
# 3. Evaluation success rate
# --------------------------------------------------

ax = axes[0, 0]

values = data["success_rate"]

bars = ax.bar(algorithms, values)

ax.set_title("Evaluation Success Rate")
ax.set_ylabel("Success Rate (%)")
ax.set_ylim(0, 110)
ax.grid(axis="y", alpha=0.3)

for bar, value in zip(bars, values):
    ax.text(
        bar.get_x() + bar.get_width() / 2,
        bar.get_height() + 2,
        f"{value:.1f}%",
        ha="center",
        fontweight="bold"
    )


# --------------------------------------------------
# 4. Average episode reward
# --------------------------------------------------

ax = axes[0, 1]

values = data["average_reward"]

bars = ax.bar(algorithms, values)

ax.set_title("Average Episode Reward")
ax.set_ylabel("Average Reward")
ax.grid(axis="y", alpha=0.3)

for bar, value in zip(bars, values):
    ax.text(
        bar.get_x() + bar.get_width() / 2,
        bar.get_height(),
        f"{value:.2f}",
        ha="center",
        va="bottom",
        fontweight="bold"
    )


# --------------------------------------------------
# 5. Average steps per episode
# --------------------------------------------------

ax = axes[1, 0]

values = data["average_steps"]

bars = ax.bar(algorithms, values)

ax.set_title("Average Steps to Complete the Task")
ax.set_ylabel("Number of Steps")
ax.grid(axis="y", alpha=0.3)

for bar, value in zip(bars, values):
    ax.text(
        bar.get_x() + bar.get_width() / 2,
        bar.get_height(),
        f"{value:.2f}",
        ha="center",
        va="bottom",
        fontweight="bold"
    )


# --------------------------------------------------
# 6. Training time comparison
# --------------------------------------------------

ax = axes[1, 1]

values = data["training_time"]

bars = ax.bar(algorithms, values)

ax.set_title("Training Time Comparison")
ax.set_ylabel("Training Time (seconds)")
ax.set_yscale("log")
ax.grid(axis="y", alpha=0.3, which="both")

for bar, value in zip(bars, values):
    ax.text(
        bar.get_x() + bar.get_width() / 2,
        bar.get_height() * 1.15,
        f"{value:.4f}s",
        ha="center",
        fontweight="bold"
    )


# --------------------------------------------------
# 7. Save and display dashboard
# --------------------------------------------------

fig.text(
    0.5,
    0.025,
    "Both algorithms evaluated on the same fixed GridWorld environment.",
    ha="center",
    fontsize=9
)

plt.savefig(
    OUTPUT_FILE,
    dpi=300,
    bbox_inches="tight"
)

print("\nDashboard saved to:")
print(OUTPUT_FILE)

plt.show()
