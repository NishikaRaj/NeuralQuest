import torch

from neuralquest.layout_generator import generate_random_obstacles
from neuralquest.generalized_grid_environment import GeneralizedGridWorld
from neuralquest.generalized_dqn_agent import GeneralizedDQNAgent
from neuralquest.generalized_double_dqn_agent import GeneralizedDoubleDQNAgent


ACTION_NAMES = {
    0: "UP",
    1: "DOWN",
    2: "LEFT",
    3: "RIGHT"
}


def inspect_q_values(agent_class, model_path, name, state, valid_actions):

    agent = agent_class()

    checkpoint = torch.load(
        model_path,
        map_location=agent.device
    )

    agent.policy_network.load_state_dict(checkpoint)
    agent.policy_network.eval()
    agent.epsilon = 0.0

    state_tensor = torch.tensor(
        state,
        dtype=torch.float32,
        device=agent.device
    ).unsqueeze(0)

    with torch.no_grad():
        q_values = agent.policy_network(state_tensor).squeeze(0).cpu()

    print(f"\n{name}")
    print("-" * 45)

    for action in valid_actions:
        print(
            f"{ACTION_NAMES[action]:5s}: "
            f"{q_values[action].item():.4f}"
        )

    selected_action = max(
        valid_actions,
        key=lambda action: q_values[action].item()
    )

    print(f"Greedy choice: {ACTION_NAMES[selected_action]}")


def diagnose_q_values():

    obstacles = generate_random_obstacles(
        seed=1000,
        obstacle_count=6
    )

    env = GeneralizedGridWorld(obstacles=obstacles)
    state = env.reset()

    # Recreate the shared trajectory up to position (3, 2).
    common_actions = [1, 1, 3, 1, 3]

    for action in common_actions:
        state, reward, terminated, truncated, info = env.step(action)

    valid_actions = env.get_valid_actions()

    print("NEURALQUEST")
    print("Q-VALUE DIAGNOSTIC")
    print("=" * 50)
    print("Layout seed: 1000")
    print("Decision position: (3, 2)")
    print("Objective collected:", bool(state[2]))
    print(
        "Valid actions:",
        [ACTION_NAMES[action] for action in valid_actions]
    )

    inspect_q_values(
        GeneralizedDQNAgent,
        "outputs/masked_generalized_dqn_model.pth",
        "MASKED STANDARD DQN",
        state,
        valid_actions
    )

    inspect_q_values(
        GeneralizedDoubleDQNAgent,
        "outputs/masked_generalized_double_dqn_model.pth",
        "MASKED DOUBLE DQN",
        state,
        valid_actions
    )


if __name__ == "__main__":
    diagnose_q_values()
