
import random
import numpy as np
import torch
import csv
import os
import time

from neuralquest.layout_generator import generate_random_obstacles
from neuralquest.generalized_grid_environment import GeneralizedGridWorld
from neuralquest.generalized_double_dqn_agent import (
    GeneralizedDoubleDQNAgent
)


def train_generalized_double_dqn(
    episodes=1000,
    num_layouts=20,
    seed=42,
    batch_size=32
):

    # Reproducibility
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    print("NEURALQUEST")
    print("MASKED GENERALIZED DOUBLE DQN TRAINING")
    print("=" * 45)

    print("Training episodes:", episodes)
    print("Training layouts:", num_layouts)

    # Generate unique training layouts
    layouts = [
        generate_random_obstacles(
            seed=seed + i,
            obstacle_count=6
        )
        for i in range(num_layouts)
    ]

    assert len({
        tuple(sorted(layout))
        for layout in layouts
    }) == num_layouts

    # Initialize Double DQN agent
    agent = GeneralizedDoubleDQNAgent()

    print("Device:", agent.device)

    episode_rewards = []
    episode_successes = []
    episode_steps = []
    episode_losses = []

    start_time = time.time()

    for episode in range(episodes):

        # Select a random training layout
        layout_index = random.randrange(num_layouts)

        env = GeneralizedGridWorld(
            obstacles=layouts[layout_index]
        )

        state = env.reset()

        total_reward = 0
        steps = 0
        losses = []

        terminated = False
        truncated = False

        while not (terminated or truncated):

            # Get valid actions from current state
            valid_actions = env.get_valid_actions()

            # Select only a valid action
            action = agent.select_action(
                state,
                valid_actions
            )

            # Interact with environment
            next_state, reward, terminated, truncated, info = (
                env.step(action)
            )

            # Get valid actions in next state
            next_valid_actions = env.get_valid_actions()

            # Treat both successful termination and
            # time-limit truncation as episode-ending.
            episode_done = terminated or truncated

            # Store transition including action mask
            agent.replay_buffer.add(
                state,
                action,
                reward,
                next_state,
                episode_done,
                next_valid_actions
            )

            # Optimize Double DQN
            loss = agent.optimize_model(batch_size)

            if loss is not None:
                losses.append(loss)

            state = next_state

            total_reward += reward
            steps += 1

        # Reduce exploration
        agent.decay_epsilon()

        success = int(
            terminated and info["has_objective"]
        )

        episode_rewards.append(total_reward)
        episode_successes.append(success)
        episode_steps.append(steps)

        episode_losses.append(
            float(np.mean(losses)) if losses else 0.0
        )

        # Progress reporting
        if (episode + 1) % 100 == 0:

            recent_success = (
                np.mean(episode_successes[-100:]) * 100
            )

            recent_reward = np.mean(
                episode_rewards[-100:]
            )

            print(
                f"Episode {episode + 1}/{episodes} | "
                f"Success: {recent_success:.2f}% | "
                f"Reward: {recent_reward:.2f} | "
                f"Epsilon: {agent.epsilon:.3f}"
            )

    training_time = time.time() - start_time

    # Save separate masked experiment outputs
    os.makedirs("outputs", exist_ok=True)

    with open(
        "outputs/masked_generalized_double_dqn_training.csv",
        "w",
        newline=""
    ) as file:

        writer = csv.writer(file)

        writer.writerow([
            "episode",
            "reward",
            "success",
            "steps",
            "loss"
        ])

        for i in range(episodes):

            writer.writerow([
                i + 1,
                episode_rewards[i],
                episode_successes[i],
                episode_steps[i],
                episode_losses[i]
            ])

    # Save masked Double DQN model separately
    torch.save(
        agent.policy_network.state_dict(),
        "outputs/masked_generalized_double_dqn_model.pth"
    )

    print("\nMASKED DOUBLE DQN TRAINING COMPLETED")
    print("=" * 45)

    print(
        "Training time:",
        round(training_time, 2),
        "seconds"
    )

    print(
        "Overall training success:",
        round(np.mean(episode_successes) * 100, 2),
        "%"
    )

    print("Final epsilon:", round(agent.epsilon, 4))
    print("Optimization steps:", agent.optimization_steps)

    print(
        "Training history saved:",
        "outputs/masked_generalized_double_dqn_training.csv"
    )

    print(
        "Model saved:",
        "outputs/masked_generalized_double_dqn_model.pth"
    )

    return (
        agent,
        layouts,
        episode_rewards,
        episode_successes
    )


if __name__ == "__main__":

    train_generalized_double_dqn(
        episodes=1000,
        num_layouts=20,
        seed=42
    )
