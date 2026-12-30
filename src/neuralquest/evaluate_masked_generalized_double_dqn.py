
import csv
import os

import torch

from neuralquest.layout_generator import generate_random_obstacles
from neuralquest.generalized_grid_environment import GeneralizedGridWorld
from neuralquest.generalized_double_dqn_agent import GeneralizedDoubleDQNAgent


def evaluate_masked_generalized_double_dqn(
    num_test_layouts=20,
    seed=1000,
    layout_type="unseen"
):
    print("NEURALQUEST")
    print("MASKED GENERALIZED DOUBLE DQN EVALUATION")
    print("=" * 50)

    agent = GeneralizedDoubleDQNAgent()

    model_path = "outputs/masked_generalized_double_dqn_model.pth"

    agent.policy_network.load_state_dict(
        torch.load(model_path, map_location=agent.device)
    )

    agent.policy_network.eval()
    agent.epsilon = 0.0

    results = []

    for i in range(num_test_layouts):

        layout_seed = seed + i

        obstacles = generate_random_obstacles(
            seed=layout_seed,
            obstacle_count=6
        )

        env = GeneralizedGridWorld(obstacles=obstacles)

        state = env.reset()

        total_reward = 0
        steps = 0
        terminated = False
        truncated = False
        info = {}

        while not (terminated or truncated):

            valid_actions = env.get_valid_actions()

            action = agent.select_action(
                state,
                valid_actions
            )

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
            "layout_type": layout_type,
            "layout": i + 1,
            "seed": layout_seed,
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
        sum(r["success"] for r in results)
        / num_test_layouts
    ) * 100

    average_reward = sum(
        r["reward"] for r in results
    ) / num_test_layouts

    average_steps = sum(
        r["steps"] for r in results
    ) / num_test_layouts

    os.makedirs("outputs", exist_ok=True)

    output_path = (
        f"outputs/masked_generalized_double_dqn_{layout_type}_evaluation.csv"
    )

    with open(output_path, "w", newline="") as file:

        writer = csv.DictWriter(
            file,
            fieldnames=[
                "layout_type",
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
    print("=" * 50)
    print(f"Layout type: {layout_type}")
    print(f"Layouts evaluated: {num_test_layouts}")
    print(f"Success rate: {success_rate:.2f}%")
    print(f"Average reward: {average_reward:.2f}")
    print(f"Average steps: {average_steps:.2f}")
    print(f"\nResults saved to {output_path}")

    return results


if __name__ == "__main__":

    evaluate_masked_generalized_double_dqn(
        num_test_layouts=20,
        seed=1000,
        layout_type="unseen"
    )
