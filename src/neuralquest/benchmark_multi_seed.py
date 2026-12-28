import os
import csv
import time
import statistics

from neuralquest.grid_environment import GridWorld
from neuralquest.grid_q_learning import train_agent, choose_action
from neuralquest.train_dqn import train_dqn


# ==========================================
# EXPERIMENT CONFIGURATION
# ==========================================

SEEDS = [42, 123, 456, 789, 2026]

TRAINING_EPISODES = 1000
EVALUATION_EPISODES = 100

BATCH_SIZE = 32

OUTPUT_DIR = "outputs"
# ==========================================
# Q-LEARNING EVALUATION
# ==========================================

def evaluate_q_learning(q_table, episodes=EVALUATION_EPISODES):

    env = GridWorld()

    total_rewards = []
    total_steps = []
    successes = 0

    for episode in range(episodes):

        state = env.reset()

        episode_reward = 0
        steps = 0

        for _ in range(env.max_steps):

            action = choose_action(
                state,
                q_table,
                epsilon=0.0,
                deterministic=True
            )

            next_state, reward, terminated, truncated, info = (
                env.step(action)
            )

            episode_reward += reward
            steps += 1
            state = next_state

            if terminated:
                if info["has_objective"]:
                    successes += 1
                break

            if truncated:
                break

        total_rewards.append(episode_reward)
        total_steps.append(steps)

    return {
        "success_rate": successes / episodes * 100,
        "average_reward": sum(total_rewards) / episodes,
        "average_steps": sum(total_steps) / episodes
    }

# ==========================================
# DQN EVALUATION
# ==========================================

def evaluate_dqn_agent(agent, episodes=EVALUATION_EPISODES):

    env = GridWorld()

    total_rewards = []
    total_steps = []
    successes = 0

    # Disable exploration during evaluation
    agent.epsilon = 0.0

    # Put the neural network in evaluation mode
    agent.policy_network.eval()

    for episode in range(episodes):

        state = env.reset()

        episode_reward = 0
        steps = 0

        for _ in range(env.max_steps):

            action = agent.select_action(state)

            next_state, reward, terminated, truncated, info = (
                env.step(action)
            )

            episode_reward += reward
            steps += 1
            state = next_state

            if terminated:
                if info["has_objective"]:
                    successes += 1
                break

            if truncated:
                break

        total_rewards.append(episode_reward)
        total_steps.append(steps)

    return {
        "success_rate": successes / episodes * 100,
        "average_reward": sum(total_rewards) / episodes,
        "average_steps": sum(total_steps) / episodes
    }
# ==========================================
# MULTI-SEED EXPERIMENT
# ==========================================

def run_experiments():

    all_results = []

    print("\n======================================")
    print("NEURALQUEST MULTI-SEED BENCHMARK")
    print("======================================")

    print("Seeds:", SEEDS)
    print("Training episodes:", TRAINING_EPISODES)
    print("Evaluation episodes:", EVALUATION_EPISODES)

    for seed in SEEDS:

        print("\n======================================")
        print(f"EXPERIMENT SEED: {seed}")
        print("======================================")

        # ----------------------------------
        # Q-LEARNING TRAINING
        # ----------------------------------

        print("\nTraining Q-Learning...")

        start_time = time.perf_counter()

        q_table, training_rewards, training_successes = train_agent(
            episodes=TRAINING_EPISODES,
            seed=seed
        )

        q_learning_time = time.perf_counter() - start_time

        print(f"Q-Learning training time: {q_learning_time:.4f}s")

        # Q-Learning evaluation
        q_metrics = evaluate_q_learning(q_table)

        all_results.append({
            "algorithm": "Q-Learning",
            "seed": seed,
            **q_metrics,
            "training_time": q_learning_time
        })

        # ----------------------------------
        # DQN TRAINING
        # ----------------------------------

        print("\nTraining DQN...")

        start_time = time.perf_counter()

        dqn_agent, training_history = train_dqn(
            episodes=TRAINING_EPISODES,
            batch_size=BATCH_SIZE,
            seed=seed,
            save_outputs=False
        )

        dqn_time = time.perf_counter() - start_time

        print(f"DQN training time: {dqn_time:.4f}s")

        # DQN evaluation
        dqn_metrics = evaluate_dqn_agent(dqn_agent)

        all_results.append({
            "algorithm": "DQN",
            "seed": seed,
            **dqn_metrics,
            "training_time": dqn_time
        })

        # ----------------------------------
        # DISPLAY SEED RESULTS
        # ----------------------------------

        print(f"\nResults for seed {seed}")

        print("Q-Learning:", q_metrics)
        print("DQN:", dqn_metrics)

    return all_results
# ==========================================
# STATISTICAL ANALYSIS
# ==========================================

def calculate_summary(all_results):

    metrics = [
        "success_rate",
        "average_reward",
        "average_steps",
        "training_time"
    ]

    algorithms = ["Q-Learning", "DQN"]

    summary = []

    for algorithm in algorithms:

        algorithm_results = [
            result for result in all_results
            if result["algorithm"] == algorithm
        ]

        row = {
            "algorithm": algorithm
        }

        for metric in metrics:

            values = [
                result[metric]
                for result in algorithm_results
            ]

            row[f"{metric}_mean"] = statistics.mean(values)

            row[f"{metric}_std"] = statistics.stdev(values)

        summary.append(row)

    return summary
# ==========================================
# SAVE RAW RESULTS
# ==========================================

def save_raw_results(all_results):

    os.makedirs(OUTPUT_DIR, exist_ok=True)

    filepath = os.path.join(
        OUTPUT_DIR,
        "multi_seed_run_results.csv"
    )

    fieldnames = [
        "algorithm",
        "seed",
        "success_rate",
        "average_reward",
        "average_steps",
        "training_time"
    ]

    with open(filepath, "w", newline="") as file:

        writer = csv.DictWriter(
            file,
            fieldnames=fieldnames
        )

        writer.writeheader()
        writer.writerows(all_results)

    print(f"\nRaw results saved to: {filepath}")
# ==========================================
# SAVE SUMMARY
# ==========================================

def save_summary(summary):

    os.makedirs(OUTPUT_DIR, exist_ok=True)

    filepath = os.path.join(
        OUTPUT_DIR,
        "multi_seed_summary.csv"
    )

    fieldnames = ["algorithm"]

    metrics = [
        "success_rate",
        "average_reward",
        "average_steps",
        "training_time"
    ]

    for metric in metrics:
        fieldnames.append(f"{metric}_mean")
        fieldnames.append(f"{metric}_std")

    with open(filepath, "w", newline="") as file:

        writer = csv.DictWriter(
            file,
            fieldnames=fieldnames
        )

        writer.writeheader()
        writer.writerows(summary)

    print(f"Summary saved to: {filepath}")
# ==========================================
# MAIN EXECUTION
# ==========================================

if __name__ == "__main__":

    # Run all experiments
    all_results = run_experiments()

    # Save individual run results
    save_raw_results(all_results)

    # Calculate mean and standard deviation
    summary = calculate_summary(all_results)

    # Save statistical summary
    save_summary(summary)

    # Display final summary
    print("\n======================================")
    print("FINAL MULTI-SEED COMPARISON")
    print("======================================")

    for row in summary:

        print(f"\nAlgorithm: {row['algorithm']}")

        print(
            f"Success Rate: "
            f"{row['success_rate_mean']:.2f}% "
            f"+/- {row['success_rate_std']:.2f}"
        )

        print(
            f"Average Reward: "
            f"{row['average_reward_mean']:.2f} "
            f"+/- {row['average_reward_std']:.2f}"
        )

        print(
            f"Average Steps: "
            f"{row['average_steps_mean']:.2f} "
            f"+/- {row['average_steps_std']:.2f}"
        )

        print(
            f"Training Time: "
            f"{row['training_time_mean']:.4f}s "
            f"+/- {row['training_time_std']:.4f}s"
        )

    print("\nBenchmark completed successfully!")