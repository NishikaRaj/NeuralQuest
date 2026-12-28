
import os
import csv
import random
import numpy as np
import torch

from neuralquest.grid_environment import GridWorld
from neuralquest.dqn_agent import DQNAgent


def train_dqn(episodes=1000, batch_size=32, seed=42,
              save_outputs=True):

    # -----------------------------------------
    # 1. Reproducibility
    # -----------------------------------------

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    print(f"\nRandom seed: {seed}")

    # Initialize environment and agent
    env = GridWorld()
    agent = DQNAgent()

    # Store training metrics
    training_history = []

    print("NEURALQUEST - DEEP Q-LEARNING TRAINING")
    print("=" * 50)
    print("Device:", agent.device)
    print("Training episodes:", episodes)
    print("Batch size:", batch_size)
    print("Random seed:", seed)
    print("=" * 50)

    # -----------------------------------------
    # 2. Main training loop
    # -----------------------------------------

    for episode in range(1, episodes + 1):

        state = env.reset()

        terminated = False
        truncated = False

        episode_reward = 0
        episode_steps = 0
        episode_losses = []

        while not (terminated or truncated):

            # Select action
            action = agent.select_action(state)

            # Interact with environment
            next_state, reward, terminated, truncated, info = (
                env.step(action)
            )

            # Store experience
            agent.replay_buffer.add(
                state,
                action,
                reward,
                next_state,
                terminated
            )

            # Optimize policy network
            loss = agent.optimize_model(batch_size)

            if loss is not None:
                episode_losses.append(loss)

            # Update episode information
            state = next_state
            episode_reward += reward
            episode_steps += 1

        # Decay exploration
        agent.decay_epsilon()

        # Calculate metrics
        success = int(
            terminated and info["has_objective"]
        )

        average_loss = (
            float(np.mean(episode_losses))
            if episode_losses else 0.0
        )

        training_history.append({
            "episode": episode,
            "reward": episode_reward,
            "steps": episode_steps,
            "success": success,
            "epsilon": agent.epsilon,
            "average_loss": average_loss
        })

        # Print progress every 50 episodes
        if episode % 50 == 0:

            recent_history = training_history[-50:]

            success_rate = (
                sum(item["success"] for item in recent_history)
                / len(recent_history)
            ) * 100

            print(
                f"Episode: {episode:4d} | "
                f"Reward: {episode_reward:6.1f} | "
                f"Success rate: {success_rate:6.2f}% | "
                f"Epsilon: {agent.epsilon:.4f} | "
                f"Loss: {average_loss:.4f}"
            )

    # -----------------------------------------
    # 3. Save outputs when requested
    # -----------------------------------------

    if save_outputs:

        os.makedirs("outputs", exist_ok=True)

        history_path = "outputs/dqn_training_history.csv"

        with open(history_path, "w", newline="") as file:

            fieldnames = [
                "episode",
                "reward",
                "steps",
                "success",
                "epsilon",
                "average_loss"
            ]

            writer = csv.DictWriter(
                file,
                fieldnames=fieldnames
            )

            writer.writeheader()
            writer.writerows(training_history)

        model_path = "outputs/dqn_policy.pth"

        torch.save(
            agent.policy_network.state_dict(),
            model_path
        )

        print("\nTraining history saved:", history_path)
        print("Trained model saved:", model_path)

    # -----------------------------------------
    # 4. Training summary
    # -----------------------------------------

    total_successes = sum(
        item["success"] for item in training_history
    )

    overall_success_rate = (
        total_successes / episodes
    ) * 100

    print("\nTRAINING COMPLETED")
    print("=" * 50)
    print("Total episodes:", episodes)
    print("Successful episodes:", total_successes)
    print(f"Overall success rate: {overall_success_rate:.2f}%")
    print("Final epsilon:", round(agent.epsilon, 4))
    print("Optimization steps:", agent.optimization_steps)

    return agent, training_history


if __name__ == "__main__":

    trained_agent, history = train_dqn(
        episodes=1000,
        batch_size=32,
        seed=42
    )
