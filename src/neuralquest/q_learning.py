
import random
random.seed(42)

# Environment configuration
NUM_STATES = 5
ACTIONS = [0, 1]  # 0 = Left, 1 = Right
GOAL = 4

# Q-Learning hyperparameters
ALPHA = 1.0
GAMMA = 0.9
EPSILON = 1.0
EPSILON_DECAY = 0.995
MIN_EPSILON = 0.05

EPISODES = 1000
MAX_STEPS = 30

# Initialize Q-table with zeros
q_table = [
    [0.0 for _ in ACTIONS]
    for _ in range(NUM_STATES)
]


def take_action(state, action):
    """Move through the corridor and return next state, reward, done."""

    if action == 0:  # Left
        next_state = max(0, state - 1)
    else:  # Right
        next_state = min(GOAL, state + 1)

    if next_state == GOAL:
        return next_state, 10, True

    return next_state, -1, False


def choose_action(state, epsilon):
    """Epsilon-greedy action selection."""

    if random.random() < epsilon:
        return random.choice(ACTIONS)

    best_value = max(q_table[state])
    best_actions = [
        action for action in ACTIONS
        if q_table[state][action] == best_value
    ]

    return random.choice(best_actions)


# Training loop
for episode in range(EPISODES):
    state = 0

    for step in range(MAX_STEPS):
        action = choose_action(state, EPSILON)

        next_state, reward, done = take_action(state, action)

        # Future value is zero when the episode terminates
        if done:
            target = reward
        else:
            target = reward + GAMMA * max(q_table[next_state])

        # Temporal Difference update
        td_error = target - q_table[state][action]

        q_table[state][action] += ALPHA * td_error

        state = next_state

        if done:
            break

    # Gradually reduce exploration
    EPSILON = max(MIN_EPSILON, EPSILON * EPSILON_DECAY)


# Display learned Q-table
print("\nLEARNED Q-TABLE")
print("State | Left | Right")

for state in range(NUM_STATES):
    print(
        f"{state:5} | "
        f"{q_table[state][0]:5.2f} | "
        f"{q_table[state][1]:5.2f}"
    )


# Test the learned policy without exploration
print("\nTESTING LEARNED AGENT")

state = 0
path = [state]

for _ in range(MAX_STEPS):
    action = choose_action(state, epsilon=0.0)

    state, reward, done = take_action(state, action)
    path.append(state)

    if done:
        break

print("Learned path:", path)
print("Goal reached:", state == GOAL)
