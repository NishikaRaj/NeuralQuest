
import os

import pandas as pd
import matplotlib.pyplot as plt


SUMMARY_FILE = "outputs/multi_seed_summary.csv"
OUTPUT_FILE = "outputs/multi_seed_benchmark_analysis.png"


def visualize_benchmark():

    if not os.path.exists(SUMMARY_FILE):
        raise FileNotFoundError(
            f"Could not find {SUMMARY_FILE}. Run the benchmark first."
        )

    df = pd.read_csv(SUMMARY_FILE)

    algorithms = df["algorithm"]

    metrics = [
        {
            "title": "Evaluation Success Rate",
            "mean": "success_rate_mean",
            "std": "success_rate_std",
            "ylabel": "Success Rate (%)",
        },
        {
            "title": "Average Evaluation Reward",
            "mean": "average_reward_mean",
            "std": "average_reward_std",
            "ylabel": "Average Reward",
        },
        {
            "title": "Average Episode Steps",
            "mean": "average_steps_mean",
            "std": "average_steps_std",
            "ylabel": "Steps",
        },
        {
            "title": "Training Time",
            "mean": "training_time_mean",
            "std": "training_time_std",
            "ylabel": "Time (seconds)",
        },
    ]

    fig, axes = plt.subplots(2, 2, figsize=(13, 9))
    axes = axes.flatten()

    for ax, metric in zip(axes, metrics):

        means = df[metric["mean"]]
        stds = df[metric["std"]]

        bars = ax.bar(
            algorithms,
            means,
            yerr=stds,
            capsize=6,
            alpha=0.85,
        )

        ax.set_title(metric["title"], fontsize=13, fontweight="bold")
        ax.set_ylabel(metric["ylabel"])
        ax.grid(axis="y", alpha=0.25)

        for bar, mean in zip(bars, means):
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height(),
                f"{mean:.4f}",
                ha="center",
                va="bottom",
                fontsize=9,
            )

        if metric["mean"] == "training_time_mean":
            ax.set_yscale("log")

    fig.suptitle(
        "NeuralQuest: Multi-Seed Algorithm Benchmark",
        fontsize=16,
        fontweight="bold",
    )

    fig.tight_layout(rect=[0, 0, 1, 0.95])

    os.makedirs("outputs", exist_ok=True)
    plt.savefig(OUTPUT_FILE, dpi=300, bbox_inches="tight")

    print(f"\nBenchmark visualization saved to: {OUTPUT_FILE}")

    plt.show()


if __name__ == "__main__":
    visualize_benchmark()
