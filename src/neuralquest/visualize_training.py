
import os
import csv

import matplotlib.pyplot as plt
import numpy as np

from neuralquest.grid_q_learning import train_agent


# =====================================
# TRAIN THE AGENT
# =====================================

print("Training NeuralQuest for experiment logging...\n")

q_table, episode_rewards, episode_successes = train_agent(
    episodes=5000
)

rewards = np.array(episode_rewards)
successes = np.array(episode_successes)


# Create output directory
os.makedirs("outputs", exist_ok=True)


# =====================================
# SAVE TRAINING HISTORY TO CSV
# =====================================

csv_path = "outputs/training_history.csv"

with open(csv_path, "w", newline="") as file:

    writer = csv.writer(file)

    writer.writerow([
        "episode",
        "reward",
        "success"
    ])

    for episode in range(len(rewards)):

        writer.writerow([
            episode + 1,
            int(rewards[episode]),
            int(successes[episode])
        ])

print(f"\nTraining history saved to: {csv_path}")


# =====================================
# GRAPH 1: TRAINING REWARD CURVE
# =====================================

REWARD_WINDOW = 50

reward_average = np.convolve(
    rewards,
    np.ones(REWARD_WINDOW) / REWARD_WINDOW,
    mode="valid"
)

reward_episodes = np.arange(
    REWARD_WINDOW,
    len(rewards) + 1
)

plt.figure(figsize=(12, 6))

plt.plot(
    np.arange(1, len(rewards) + 1),
    rewards,
    alpha=0.25,
    label="Episode Reward"
)

plt.plot(
    reward_episodes,
    reward_average,
    linewidth=2,
    label="50-Episode Moving Average"
)

plt.axhline(
    y=54,
    linestyle="--",
    label="Reward for 8-Step Successful Episode"
)

plt.title("NeuralQuest - Q-Learning Training Curve")
plt.xlabel("Training Episode")
plt.ylabel("Total Episode Reward")

plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()

plt.savefig("outputs/training_curve.png", dpi=300)

print("Saved: outputs/training_curve.png")


# =====================================
# GRAPH 2: ROLLING SUCCESS RATE
# =====================================

SUCCESS_WINDOW = 100

rolling_success_rate = np.convolve(
    successes,
    np.ones(SUCCESS_WINDOW) / SUCCESS_WINDOW,
    mode="valid"
) * 100

success_episodes = np.arange(
    SUCCESS_WINDOW,
    len(successes) + 1
)

plt.figure(figsize=(12, 6))

plt.plot(
    success_episodes,
    rolling_success_rate,
    linewidth=2,
    label="100-Episode Rolling Success Rate"
)

plt.axhline(
    y=100,
    linestyle="--",
    label="100% Success Reference"
)

plt.ylim(0, 105)

plt.title("NeuralQuest - Rolling Success Rate")
plt.xlabel("Training Episode")
plt.ylabel("Success Rate (%)")

plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()

plt.savefig("outputs/success_rate_curve.png", dpi=300)

print("Saved: outputs/success_rate_curve.png")


# =====================================
# TRAINING SUMMARY
# =====================================

overall_success_rate = np.mean(successes) * 100

print("\n========== TRAINING SUMMARY ==========")
print(f"Training episodes: {len(rewards)}")
print(f"Overall success rate: {overall_success_rate:.2f}%")
print(f"Final rolling success rate: {rolling_success_rate[-1]:.2f}%")


plt.show()
