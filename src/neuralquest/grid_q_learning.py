
import random

from neuralquest.grid_environment import GridWorld


def initialize_q_table(env):
    """Create a Q-table for every possible state."""

    q_table = {}

    for row in range(env.rows):
        for col in range(env.cols):
            for has_objective in [False, True]:
                state = (row, col, has_objective)
                q_table[state] = [0.0, 0.0, 0.0, 0.0]

    return q_table


def choose_action(state, q_table, epsilon, deterministic=False):
    """Select an action using epsilon-greedy."""

    actions = [0, 1, 2, 3]

    if random.random() < epsilon:
        return random.choice(actions)

    values = q_table[state]
    best_value = max(values)

    best_actions = [
        action for action in actions
        if values[action] == best_value
    ]

    if deterministic:
        return best_actions[0]

    return random.choice(best_actions)


def train_agent(episodes=5000, seed=42):
    """
    Train the Q-learning agent.

    Args:
        episodes: Number of training episodes.
        seed: Random seed controlling training randomness.
    """

    # Initialize randomness for this experiment.
    random.seed(seed)

    print(f"\nRandom seed: {seed}")

    env = GridWorld()

    ALPHA = 0.1
    GAMMA = 0.95

    epsilon = 1.0
    EPSILON_DECAY = 0.995
    MIN_EPSILON = 0.05

    q_table = initialize_q_table(env)

    successes = 0

    episode_rewards = []
    episode_successes = []

    for episode in range(episodes):

        state = env.reset()
        total_reward = 0
        episode_success = 0

        for step in range(env.max_steps):

            action = choose_action(
                state, q_table, epsilon
            )

            next_state, reward, terminated, truncated, info = (
                env.step(action)
            )

            if terminated:
                target = reward
            else:
                target = (
                    reward
                    + GAMMA * max(q_table[next_state])
                )

            td_error = target - q_table[state][action]

            q_table[state][action] += ALPHA * td_error

            total_reward += reward
            state = next_state

            if terminated:
                successes += 1
                episode_success = 1
                break

            if truncated:
                break

        episode_rewards.append(total_reward)
        episode_successes.append(episode_success)

        epsilon = max(
            MIN_EPSILON,
            epsilon * EPSILON_DECAY
        )

        if (episode + 1) % 500 == 0:

            success_rate = successes / (episode + 1) * 100

            print(
                f"Episode {episode + 1:4} | "
                f"Success rate: {success_rate:6.2f}% | "
                f"Epsilon: {epsilon:.3f}"
            )

    print("\nTraining completed!")

    return q_table, episode_rewards, episode_successes


if __name__ == "__main__":

    q_table, rewards, successes = train_agent()

    print("\nTotal training episodes:", len(rewards))
    print("Learned Q-table states:", len(q_table))
    print("Success history recorded:", len(successes))
