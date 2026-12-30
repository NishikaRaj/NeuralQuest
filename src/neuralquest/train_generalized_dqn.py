
import os
import csv
import random
import time

import numpy as np
import torch

from neuralquest.generalized_grid_environment import GeneralizedGridWorld
from neuralquest.layout_generator import generate_random_obstacles
from neuralquest.generalized_dqn_agent import GeneralizedDQNAgent


def train_generalized_dqn(
    episodes=1000,
    num_layouts=20,
    batch_size=32,
    seed=42
):

    # Reproducibility
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    print("\nNEURALQUEST")
    print("MASKED GENERALIZED DQN TRAINING")
    print("=" * 45)

    print("Training episodes:", episodes)
    print("Training layouts:", num_layouts)
    print("Random seed:", seed)

    # Generate training layouts
    layouts = []

    for layout_seed in range(seed, seed + num_layouts):

        obstacles = generate_random_obstacles(
            seed=layout_seed,
            obstacle_count=6
        )

        layouts.append(obstacles)

    # Check layout uniqueness
    unique_layouts = {
        tuple(sorted(layout))
        for layout in layouts
    }

    assert len(unique_layouts) == num_layouts, (
        "Duplicate training layouts detected!"
    )

    # Initialize agent
    agent = GeneralizedDQNAgent()

    episode_rewards = []
    episode_successes = []
    episode_steps = []
    episode_losses = []

    start_time = time.time()

    # Training loop
    for episode in range(episodes):

        # Randomly select a training layout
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

            # Obtain valid actions in current state
            valid_actions = env.get_valid_actions()

            # Agent selects only a valid action
            action = agent.select_action(
                state,
                valid_actions
            )

            # Interact with environment
            next_state, reward, terminated, truncated, info = (
                env.step(action)
            )

            # Obtain valid actions in next state
            next_valid_actions = env.get_valid_actions()

            # IMPORTANT:
            # Both successful termination and time-limit
            # truncation end the task episode.
            episode_done = terminated or truncated

            # Store transition with next-state action mask
            agent.replay_buffer.add(
                state,
                action,
                reward,
                next_state,
                episode_done,
                next_valid_actions
            )

            # Learn from replayed experiences
            loss = agent.optimize_model(batch_size)

            if loss is not None:
                losses.append(loss)

            state = next_state

            total_reward += reward
            steps += 1

        # Reduce exploration gradually
        agent.decay_epsilon()

        # Successful completion requires reaching the exit
        # after collecting the objective.
        success = int(
            terminated and info["has_objective"]
        )

        episode_rewards.append(total_reward)
        episode_successes.append(success)
        episode_steps.append(steps)

        episode_losses.append(
            float(np.mean(losses)) if losses else 0.0
        )

        if (episode + 1) % 100 == 0:

            recent_success = np.mean(
                episode_successes[-100:]
            ) * 100

            recent_reward = np.mean(
                episode_rewards[-100:]
            )

            recent_steps = np.mean(
                episode_steps[-100:]
            )

            print(
                f"Episode {episode + 1:4d}/{episodes} | "
                f"Success: {recent_success:6.2f}% | "
                f"Reward: {recent_reward:7.2f} | "
                f"Steps: {recent_steps:5.2f} | "
                f"Epsilon: {agent.epsilon:.3f}"
            )

    training_time = time.time() - start_time

    # Create output directory
    os.makedirs("outputs", exist_ok=True)

    # Save training history
    history_path = (
        "outputs/masked_generalized_dqn_training.csv"
    )

    with open(
        history_path,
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

        for index in range(episodes):

            writer.writerow([
                index + 1,
                episode_rewards[index],
                episode_successes[index],
                episode_steps[index],
                episode_losses[index]
            ])

    # Save model checkpoint
    model_path = (
        "outputs/masked_generalized_dqn_model.pth"
    )

    torch.save(
        agent.policy_network.state_dict(),
        model_path
    )

    print("\nTRAINING COMPLETED")
    print("=" * 45)

    print(
        "Overall training success:",
        f"{np.mean(episode_successes) * 100:.2f}%"
    )

    print(
        "Average reward:",
        f"{np.mean(episode_rewards):.2f}"
    )

    print(
        "Average steps:",
        f"{np.mean(episode_steps):.2f}"
    )

    print(
        "Optimization steps:",
        agent.optimization_steps
    )

    print(
        "Final epsilon:",
        f"{agent.epsilon:.3f}"
    )

    print(
        "Training time:",
        f"{training_time:.2f} seconds"
    )

    print("Training history:", history_path)
    print("Model checkpoint:", model_path)

    return agent, {
        "rewards": episode_rewards,
        "successes": episode_successes,
        "steps": episode_steps,
        "losses": episode_losses
    }


if __name__ == "__main__":

    train_generalized_dqn(
        episodes=1000,
        num_layouts=20,
        batch_size=32,
        seed=42
    )
