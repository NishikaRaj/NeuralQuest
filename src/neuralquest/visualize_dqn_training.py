
import os
import pandas as pd
import matplotlib.pyplot as plt


def visualize_dqn_training():

    # Load training history
    data_path = "outputs/dqn_training_history.csv"

    if not os.path.exists(data_path):
        raise FileNotFoundError(
            "DQN training history not found. "
            "Run train_dqn.py first."
        )

    df = pd.read_csv(data_path)

    # Rolling window for smoothing
    window = 50

    df["rolling_reward"] = (
        df["reward"].rolling(window=window).mean()
    )

    df["rolling_success"] = (
        df["success"].rolling(window=window).mean() * 100
    )

    df["rolling_loss"] = (
        df["average_loss"].rolling(window=window).mean()
    )

    # Create a 2 x 2 visualization dashboard
    fig, axes = plt.subplots(
        2, 2,
        figsize=(15, 10)
    )

    fig.suptitle(
        "NEURALQUEST - DQN TRAINING ANALYSIS",
        fontsize=16,
        fontweight="bold"
    )

    # 1. Episode Reward
    axes[0, 0].plot(
        df["episode"],
        df["reward"],
        alpha=0.25,
        label="Episode reward"
    )

    axes[0, 0].plot(
        df["episode"],
        df["rolling_reward"],
        linewidth=2,
        label="50-episode moving average"
    )

    axes[0, 0].set_title("Episode Reward")
    axes[0, 0].set_xlabel("Episode")
    axes[0, 0].set_ylabel("Reward")
    axes[0, 0].legend()
    axes[0, 0].grid(True, alpha=0.3)

    # 2. Rolling Success Rate
    axes[0, 1].plot(
        df["episode"],
        df["rolling_success"],
        linewidth=2,
        label="Rolling success rate"
    )

    axes[0, 1].set_title("Success Rate")
    axes[0, 1].set_xlabel("Episode")
    axes[0, 1].set_ylabel("Success rate (%)")
    axes[0, 1].set_ylim(0, 105)
    axes[0, 1].legend()
    axes[0, 1].grid(True, alpha=0.3)

    # 3. Epsilon Decay
    axes[1, 0].plot(
        df["episode"],
        df["epsilon"],
        linewidth=2,
        label="Epsilon"
    )

    axes[1, 0].set_title("Exploration vs Exploitation")
    axes[1, 0].set_xlabel("Episode")
    axes[1, 0].set_ylabel("Epsilon")
    axes[1, 0].legend()
    axes[1, 0].grid(True, alpha=0.3)

    # 4. Training Loss
    axes[1, 1].plot(
        df["episode"],
        df["average_loss"],
        alpha=0.25,
        label="Episode average loss"
    )

    axes[1, 1].plot(
        df["episode"],
        df["rolling_loss"],
        linewidth=2,
        label="50-episode moving average"
    )

    axes[1, 1].set_title("DQN Training Loss")
    axes[1, 1].set_xlabel("Episode")
    axes[1, 1].set_ylabel("Huber loss")
    axes[1, 1].legend()
    axes[1, 1].grid(True, alpha=0.3)

    plt.tight_layout(rect=[0, 0, 1, 0.95])

    # Save visualization
    os.makedirs("outputs", exist_ok=True)

    output_path = "outputs/dqn_training_analysis.png"

    plt.savefig(
        output_path,
        dpi=300,
        bbox_inches="tight"
    )

    print("DQN training visualization saved:", output_path)

    plt.show()


if __name__ == "__main__":
    visualize_dqn_training()
