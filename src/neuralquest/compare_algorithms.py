
import time
import csv
import os

from neuralquest.grid_environment import GridWorld
from neuralquest.grid_q_learning import train_agent, choose_action
from neuralquest.validate_environment import find_solution


def run_bfs():
    """Find the shortest route using Breadth-First Search."""

    env = GridWorld()

    start_time = time.perf_counter()
    solution = find_solution(env)
    end_time = time.perf_counter()

    if solution is None:
        return None, None

    return solution, end_time - start_time


def run_q_learning():
    """Train and evaluate the learned Q-Learning policy."""

    training_start = time.perf_counter()

    q_table, _, _ = train_agent(episodes=5000)

    training_end = time.perf_counter()

    env = GridWorld()
    state = env.reset()

    steps = 0
    total_reward = 0

    evaluation_start = time.perf_counter()

    while True:

        action = choose_action(
            state,
            q_table,
            epsilon=0.0,
            deterministic=True
        )

        next_state, reward, terminated, truncated, info = (
            env.step(action)
        )

        steps += 1
        total_reward += reward
        state = next_state

        if terminated or truncated:
            break

    evaluation_end = time.perf_counter()

    return {
        "success": terminated,
        "steps": steps,
        "reward": total_reward,
        "training_time": training_end - training_start,
        "evaluation_time": evaluation_end - evaluation_start
    }


def save_comparison_results(bfs_steps, bfs_time, q_results):
    """Save algorithm comparison metrics to a CSV file."""

    os.makedirs("outputs", exist_ok=True)

    file_path = "outputs/algorithm_comparison.csv"

    with open(file_path, "w", newline="") as file:

        writer = csv.writer(file)

        writer.writerow([
            "algorithm",
            "route_length",
            "success",
            "total_reward",
            "training_time",
            "execution_time"
        ])

        writer.writerow([
            "BFS",
            bfs_steps,
            True,
            "",
            "",
            bfs_time
        ])

        writer.writerow([
            "Q-Learning",
            q_results["steps"],
            q_results["success"],
            q_results["reward"],
            q_results["training_time"],
            q_results["evaluation_time"]
        ])

    print(f"\nComparison results saved to: {file_path}")


def main():

    print("\n========== NEURALQUEST ALGORITHM COMPARISON ==========\n")

    # BFS
    bfs_solution, bfs_time = run_bfs()

    if bfs_solution is None:
        print("BFS could not find a valid route.")
        return

    bfs_steps = len(bfs_solution) - 1

    print("BREADTH-FIRST SEARCH")
    print("--------------------")
    print("Route found:", True)
    print("Shortest route length:", bfs_steps, "moves")
    print(f"Search time: {bfs_time:.6f} seconds")

    # Q-Learning
    print("\nTraining Q-Learning agent...")

    q_results = run_q_learning()

    print("\nQ-LEARNING")
    print("----------")
    print("Evaluation success:", q_results["success"])
    print("Learned route length:", q_results["steps"], "moves")
    print("Total reward:", q_results["reward"])

    print(
        f"Training time: {q_results['training_time']:.6f} seconds"
    )

    print(
        f"Policy evaluation time: "
        f"{q_results['evaluation_time']:.6f} seconds"
    )

    # Comparison
    print("\n========== FINAL COMPARISON ==========")

    print(f"BFS route length:        {bfs_steps} moves")
    print(f"Q-Learning route length: {q_results['steps']} moves")

    if q_results["success"] and bfs_steps == q_results["steps"]:
        print("\nResult: Q-Learning matched the BFS shortest route length!")

    elif q_results["success"]:
        print("\nResult: Q-Learning found a valid route.")

    else:
        print("\nResult: Q-Learning failed to reach the exit.")

    print("\nIMPORTANT:")
    print("BFS uses knowledge of the environment to search for a route.")
    print("Q-Learning learns a policy through interaction and rewards.")
    print("Their computation times are not directly equivalent.")

    # Save results
    save_comparison_results(bfs_steps, bfs_time, q_results)


if __name__ == "__main__":
    main()
