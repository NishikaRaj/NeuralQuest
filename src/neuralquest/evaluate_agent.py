
from neuralquest.grid_environment import GridWorld
from neuralquest.grid_q_learning import train_agent, choose_action


def evaluate_agent(q_table, episodes=100):

    env = GridWorld()

    successes = 0
    failures = 0

    total_rewards = []
    total_steps = []
    successful_steps = []

    print("\n========== EVALUATION ==========")

    for episode in range(episodes):

        state = env.reset()

        episode_reward = 0
        steps = 0

        for _ in range(env.max_steps):

            # No exploration during evaluation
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
                successes += 1
                successful_steps.append(steps)
                break

            if truncated:
                failures += 1
                break

        total_rewards.append(episode_reward)
        total_steps.append(steps)

    # Calculate metrics
    success_rate = successes / episodes * 100

    average_reward = sum(total_rewards) / episodes
    average_steps = sum(total_steps) / episodes

    average_successful_steps = (
        sum(successful_steps) / len(successful_steps)
        if successful_steps else 0
    )

    print("\n========== RESULTS ==========")

    print("Evaluation episodes:", episodes)
    print("Successful episodes:", successes)
    print("Failed episodes:", failures)

    print(f"Success rate: {success_rate:.2f}%")
    print(f"Average reward: {average_reward:.2f}")
    print(f"Average episode length: {average_steps:.2f}")

    if successes:
        print(
            "Average steps on successful episodes:",
            f"{average_successful_steps:.2f}"
        )


if __name__ == "__main__":

    print("Training NeuralQuest agent...\n")

    q_table, training_rewards = train_agent(episodes=5000)

    print("\nTraining finished. Starting evaluation...")

    evaluate_agent(q_table, episodes=100)
