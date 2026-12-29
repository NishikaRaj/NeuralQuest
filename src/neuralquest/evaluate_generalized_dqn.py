
import csv
import os

import torch

from neuralquest.layout_generator import generate_random_obstacles
from neuralquest.generalized_grid_environment import GeneralizedGridWorld
from neuralquest.generalized_dqn_agent import GeneralizedDQNAgent


def evaluate_generalized_dqn(
    num_test_layouts=10,
    seed=1000
):

    print("NEURALQUEST")
    print("UNSEEN LAYOUT EVALUATION")
    print("=" * 45)

    agent = GeneralizedDQNAgent()

    # Load trained policy weights
    model_path = "outputs/generalized_dqn_model.pth"

    agent.policy_network.load_state_dict(
        torch.load(model_path, map_location=agent.device)
    )

    agent.policy_network.eval()

    # Disable exploration
    agent.epsilon = 0.0

    results = []

    for i in range(num_test_layouts):

        # Generate a previously unseen layout
        obstacles = generate_random_obstacles(
            seed=seed + i,
            obstacle_count=6
        )

        env = GeneralizedGridWorld(obstacles=obstacles)

        state = env.reset()

        total_reward = 0
        steps = 0
        terminated = False
        truncated = False

        while not (terminated or truncated):

            action = agent.select_action(state)

            next_state, reward, terminated, truncated, info = (
                env.step(action)
            )

            state = next_state
            total_reward += reward
            steps += 1

        success = int(
            terminated and info["has_objective"]
        )

        results.append({
            "layout": i + 1,
            "seed": seed + i,
            "success": success,
            "reward": total_reward,
            "steps": steps
        })

        print(
            f"Layout {i + 1} | "
            f"Success: {success} | "
            f"Reward: {total_reward} | "
            f"Steps: {steps}"
        )

    success_rate = (
        sum(result["success"] for result in results)
        / num_test_layouts
    ) * 100

    average_reward = sum(
        result["reward"] for result in results
    ) / num_test_layouts

    average_steps = sum(
        result["steps"] for result in results
    ) / num_test_layouts

    # Save results
    os.makedirs("outputs", exist_ok=True)

    with open(
        "outputs/generalized_dqn_evaluation.csv",
        "w",
        newline=""
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=[
                "layout",
                "seed",
                "success",
                "reward",
                "steps"
            ]
        )

        writer.writeheader()
        writer.writerows(results)

    print("\nEVALUATION SUMMARY")
    print("=" * 45)
    print(f"Unseen layouts: {num_test_layouts}")
    print(f"Success rate: {success_rate:.2f}%")
    print(f"Average reward: {average_reward:.2f}")
    print(f"Average steps: {average_steps:.2f}")

    print("\nResults saved to outputs/generalized_dqn_evaluation.csv")

    return results


if __name__ == "__main__":

    evaluate_generalized_dqn(
        num_test_layouts=10,
        seed=1000
    )
