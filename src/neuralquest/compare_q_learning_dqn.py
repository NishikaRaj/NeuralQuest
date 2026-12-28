
import os
import csv
import time

from neuralquest.grid_environment import GridWorld
from neuralquest.grid_q_learning import train_agent, choose_action
from neuralquest.train_dqn import train_dqn


def evaluate_q_learning(q_table, episodes=100):

    env = GridWorld()
    results = []

    for episode in range(1, episodes + 1):

        state = env.reset()
        total_reward = 0
        steps = 0
        terminated = False
        truncated = False
        info = {}

        while not (terminated or truncated):

            action = choose_action(
                state,
                q_table,
                epsilon=0.0,
                deterministic=True
            )

            next_state, reward, terminated, truncated, info = (
                env.step(action)
            )

            state = next_state
            total_reward += reward
            steps += 1

        success = int(
            terminated and info.get("has_objective", False)
        )

        results.append({
            "episode": episode,
            "reward": total_reward,
            "steps": steps,
            "success": success
        })

    return results


def evaluate_dqn_agent(agent, episodes=100):

    env = GridWorld()
    results = []

    # Disable exploration during evaluation
    agent.epsilon = 0.0
    agent.policy_network.eval()

    for episode in range(1, episodes + 1):

        state = env.reset()
        total_reward = 0
        steps = 0
        terminated = False
        truncated = False
        info = {}

        while not (terminated or truncated):

            action = agent.select_action(state)

            next_state, reward, terminated, truncated, info = (
                env.step(action)
            )

            state = next_state
            total_reward += reward
            steps += 1

        success = int(
            terminated and info.get("has_objective", False)
        )

        results.append({
            "episode": episode,
            "reward": total_reward,
            "steps": steps,
            "success": success
        })

    return results


def calculate_metrics(results):

    episodes = len(results)

    return {
        "success_rate": (
            sum(item["success"] for item in results)
            / episodes * 100
        ),
        "average_reward": (
            sum(item["reward"] for item in results)
            / episodes
        ),
        "average_steps": (
            sum(item["steps"] for item in results)
            / episodes
        )
    }


def run_comparison():

    training_episodes = 1000
    evaluation_episodes = 100

    print("\nNEURALQUEST")
    print("Q-LEARNING VS DEEP Q-LEARNING")
    print("=" * 55)

    # --------------------------------
    # 1. Train Q-Learning
    # --------------------------------

    print("\nTraining Q-Learning agent...")

    start_time = time.perf_counter()

    q_table, q_rewards, q_successes = train_agent(
        episodes=training_episodes
    )

    q_training_time = time.perf_counter() - start_time

    print(
        f"Q-Learning training time: "
        f"{q_training_time:.4f} seconds"
    )

    # --------------------------------
    # 2. Train DQN
    # --------------------------------

    print("\nTraining DQN agent...")

    start_time = time.perf_counter()

    dqn_agent, dqn_history = train_dqn(
        episodes=training_episodes,
        batch_size=32
    )

    dqn_training_time = time.perf_counter() - start_time

    print(
        f"DQN training time: "
        f"{dqn_training_time:.4f} seconds"
    )

    # --------------------------------
    # 3. Evaluate both agents
    # --------------------------------

    print("\nEvaluating Q-Learning...")

    q_results = evaluate_q_learning(
        q_table,
        episodes=evaluation_episodes
    )

    print("\nEvaluating DQN...")

    dqn_results = evaluate_dqn_agent(
        dqn_agent,
        episodes=evaluation_episodes
    )

    # --------------------------------
    # 4. Calculate metrics
    # --------------------------------

    q_metrics = calculate_metrics(q_results)
    dqn_metrics = calculate_metrics(dqn_results)

    # --------------------------------
    # 5. Display comparison
    # --------------------------------

    print("\nFINAL COMPARISON")
    print("=" * 75)

    print(
        f"{'Metric':<25}"
        f"{'Q-Learning':<20}"
        f"{'DQN':<20}"
    )

    print("-" * 75)

    print(
        f"{'Training episodes':<25}"
        f"{training_episodes:<20}"
        f"{training_episodes:<20}"
    )

    print(
        f"{'Evaluation success':<25}"
        f"{q_metrics['success_rate']:<20.2f}"
        f"{dqn_metrics['success_rate']:<20.2f}"
    )

    print(
        f"{'Average reward':<25}"
        f"{q_metrics['average_reward']:<20.2f}"
        f"{dqn_metrics['average_reward']:<20.2f}"
    )

    print(
        f"{'Average steps':<25}"
        f"{q_metrics['average_steps']:<20.2f}"
        f"{dqn_metrics['average_steps']:<20.2f}"
    )

    print(
        f"{'Training time (sec)':<25}"
        f"{q_training_time:<20.4f}"
        f"{dqn_training_time:<20.4f}"
    )

    print("=" * 75)

    # --------------------------------
    # 6. Save comparison results
    # --------------------------------

    os.makedirs("outputs", exist_ok=True)

    output_path = "outputs/q_learning_dqn_comparison.csv"

    comparison_rows = [
        {
            "algorithm": "Q-Learning",
            "training_episodes": training_episodes,
            "evaluation_episodes": evaluation_episodes,
            "success_rate": q_metrics["success_rate"],
            "average_reward": q_metrics["average_reward"],
            "average_steps": q_metrics["average_steps"],
            "training_time": q_training_time
        },
        {
            "algorithm": "DQN",
            "training_episodes": training_episodes,
            "evaluation_episodes": evaluation_episodes,
            "success_rate": dqn_metrics["success_rate"],
            "average_reward": dqn_metrics["average_reward"],
            "average_steps": dqn_metrics["average_steps"],
            "training_time": dqn_training_time
        }
    ]

    with open(output_path, "w", newline="") as file:

        fieldnames = list(comparison_rows[0].keys())

        writer = csv.DictWriter(
            file,
            fieldnames=fieldnames
        )

        writer.writeheader()
        writer.writerows(comparison_rows)

    print("\nComparison saved:", output_path)


if __name__ == "__main__":
    run_comparison()
