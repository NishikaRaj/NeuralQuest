
import random

from neuralquest.grid_environment import GridWorld


# Reproducibility
random.seed(42)


# Environment
env = GridWorld()

# Hyperparameters
ALPHA = 0.1
GAMMA = 0.95

EPSILON = 1.0
EPSILON_DECAY = 0.995
MIN_EPSILON = 0.05

EPISODES = 5000

ACTIONS = [0, 1, 2, 3]

ACTION_NAMES = {
    0: "UP",
    1: "DOWN",
    2: "LEFT",
    3: "RIGHT"
}


# Initialize Q-table
# Each state maps to four action values.
q_table = {}

for row in range(env.rows):
    for col in range(env.cols):
        for has_objective in [False, True]:

            state = (row, col, has_objective)
            q_table[state] = [0.0] * len(ACTIONS)


def choose_action(state, epsilon):
    """Choose an action using epsilon-greedy exploration."""

    if random.random() < epsilon:
        return random.choice(ACTIONS)

    values = q_table[state]
    best_value = max(values)

    best_actions = [
        action
        for action in ACTIONS
        if values[action] == best_value
    ]

    return random.choice(best_actions)


# Training
successes = 0
episode_rewards = []

for episode in range(EPISODES):

    state = env.reset()

    total_reward = 0

    for step in range(env.max_steps):

        # Select action
        action = choose_action(state, EPSILON)

        # Interact with environment
        next_state, reward, terminated, truncated, info = (
            env.step(action)
        )

        # Calculate Bellman target
        if terminated:
            target = reward
        else:
            target = (
                reward
                + GAMMA * max(q_table[next_state])
            )

        # Temporal Difference error
        td_error = target - q_table[state][action]

        # Update Q-value
        q_table[state][action] += ALPHA * td_error

        total_reward += reward

        state = next_state

        if terminated:
            successes += 1
            break

        if truncated:
            break

    episode_rewards.append(total_reward)

    # Decay exploration
    EPSILON = max(
        MIN_EPSILON,
        EPSILON * EPSILON_DECAY
    )

    # Training progress
    if (episode + 1) % 500 == 0:
        recent_success_rate = (
            successes / (episode + 1)
        ) * 100

        print(
            f"Episode {episode + 1:4} | "
            f"Success rate: {recent_success_rate:6.2f}% | "
            f"Epsilon: {EPSILON:.3f}"
        )


# Evaluation without exploration
print("\n========== EVALUATION ==========")

state = env.reset()

path = [state]
actions_taken = []

for _ in range(env.max_steps):

    action = choose_action(state, epsilon=0.0)

    next_state, reward, terminated, truncated, info = (
        env.step(action)
    )

    actions_taken.append(ACTION_NAMES[action])
    path.append(next_state)

    state = next_state

    if terminated or truncated:
        break


print("\nLearned state sequence:")

for item in path:
    print(item)

print("\nActions:", actions_taken)
print("Total moves:", len(actions_taken))
print("Objective collected:", state[2])
print("Goal reached:", state[:2] == env.exit and state[2])


# Final statistics
print("\n========== TRAINING SUMMARY ==========")
print("Episodes:", EPISODES)
print("Successful episodes:", successes)
print("Final exploration rate:", round(EPSILON, 3))
