
import os
import csv

import matplotlib.pyplot as plt


def load_comparison_data():
    """Load BFS and Q-Learning results from CSV."""

    file_path = "outputs/algorithm_comparison.csv"

    with open(file_path, "r") as file:
        reader = csv.DictReader(file)
        results = list(reader)

    return results


def visualize_route_comparison(results):
    """Compare the route lengths of both algorithms."""

    algorithms = [row["algorithm"] for row in results]
    route_lengths = [
        int(row["route_length"]) for row in results
    ]

    plt.figure(figsize=(9, 6))

    bars = plt.bar(algorithms, route_lengths)

    plt.title("NeuralQuest - Route Length Comparison")
    plt.xlabel("Algorithm")
    plt.ylabel("Number of Moves")

    plt.ylim(0, max(route_lengths) + 3)

    for bar, value in zip(bars, route_lengths):
        plt.text(
            bar.get_x() + bar.get_width() / 2,
            value + 0.1,
            str(value),
            ha="center"
        )

    plt.grid(axis="y", alpha=0.3)
    plt.tight_layout()

    plt.savefig(
        "outputs/route_comparison.png",
        dpi=300
    )

    print("Saved: outputs/route_comparison.png")

    plt.show()


def visualize_computation_times(results):
    """Compare search, training and policy evaluation times."""

    bfs = next(row for row in results if row["algorithm"] == "BFS")
    q_learning = next(
        row for row in results
        if row["algorithm"] == "Q-Learning"
    )

    labels = [
        "BFS Search",
        "Q-Learning Training",
        "Q-Learning Policy Evaluation"
    ]

    times = [
        float(bfs["execution_time"]),
        float(q_learning["training_time"]),
        float(q_learning["execution_time"])
    ]

    plt.figure(figsize=(10, 6))

    bars = plt.bar(labels, times)

    plt.yscale("log")
    plt.title("NeuralQuest - Computation Time Breakdown")
    plt.ylabel("Time (seconds, logarithmic scale)")
    plt.xticks(rotation=15, ha="right")

    for bar, value in zip(bars, times):
        plt.text(
            bar.get_x() + bar.get_width() / 2,
            value * 1.15,
            f"{value:.2e}",
            ha="center",
            fontsize=9
        )

    plt.grid(axis="y", alpha=0.3)
    plt.tight_layout()

    plt.savefig(
        "outputs/computation_time_comparison.png",
        dpi=300
    )

    print("Saved: outputs/computation_time_comparison.png")

    plt.show()


def main():

    os.makedirs("outputs", exist_ok=True)

    print("\nLoading experiment results...")

    results = load_comparison_data()

    print("Generating visualizations...")

    visualize_route_comparison(results)

    visualize_computation_times(results)

    print("\nAll comparison graphs generated successfully!")


if __name__ == "__main__":
    main()
