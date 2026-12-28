
import os
import csv
import torch
import numpy as np

from neuralquest.grid_environment import GridWorld
from neuralquest.dqn_agent import DQNAgent


def evaluate_dqn(episodes=100):

    # Initialize environment and agent
    env = GridWorld()
    agent = DQNAgent()

    # Load trained policy weights
    model_path = "outputs/dqn_policy.pth"

    if not os.path.exists(model_path):
        raise FileNotFoundError(
            f"Trained model not found: {model_path}. "
            "Run train_dqn.py first."
        )

    state_dict = torch.load(
        model_path,
        map_location=agent.device,
        weights_only=True
    )

    agent.policy_network.load_state_dict(state_dict)

    # Disable exploration
    agent.epsilon = 0.0

    # Evaluation mode
    agent.policy_network.eval()

    print("NEURALQUEST - DQN EVALUATION")
    print("=" * 45)
    print("Device:", agent.device)
    print("Evaluation episodes:", episodes)
    print("Exploration (epsilon):", agent.epsilon)
    print("=" * 45)

    results = []

    total_reward = 0
    total_steps = 0
    total_successes = 0

    # Run evaluation episodes
    for episode in range(1, episodes + 1):

        state = env.reset()

        terminated = False
        truncated = False

        episode_reward = 0
        episode_steps = 0
        info = {}

        while not (terminated or truncated):

            # Select greedy action
            action = agent.select_action(state)

            # Execute action
            next_state, reward, terminated, truncated, info = (
                env.step(action)
            )

            state = next_state
            episode_reward += reward
            episode_steps += 1

        # Determine success
        success = int(
            terminated and info["has_objective"]
        )

        total_reward += episode_reward
        total_steps += episode_steps
        total_successes += success

        results.append({
            "episode": episode,
            "reward": episode_reward,
            "steps": episode_steps,
            "success": success
        })

    # Calculate evaluation metrics
    success_rate = (total_successes / episodes) * 100
    average_reward = total_reward / episodes
    average_steps = total_steps / episodes

    # Save evaluation results
    os.makedirs("outputs", exist_ok=True)

    output_path = "outputs/dqn_evaluation_results.csv"

    with open(output_path, "w", newline="") as file:

        fieldnames = [
            "episode",
            "reward",
            "steps",
            "success"
        ]

        writer = csv.DictWriter(
            file,
            fieldnames=fieldnames
        )

        writer.writeheader()
        writer.writerows(results)

    # Display summary
    print("\nEVALUATION RESULTS")
    print("=" * 45)
    print("Total episodes:", episodes)
    print("Successful episodes:", total_successes)
    print(f"Success rate: {success_rate:.2f}%")
    print(f"Average reward: {average_reward:.2f}")
    print(f"Average steps: {average_steps:.2f}")
    print("Results saved:", output_path)

    return results


if __name__ == "__main__":

    evaluate_dqn(episodes=100)
