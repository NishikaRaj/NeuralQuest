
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


def diagnose_agent(agent_class, model_path, obstacles, name):

    print(f"\n{name}")
    print("=" * 55)

    agent = agent_class()

    checkpoint = torch.load(
        model_path,
        map_location=agent.device
    )

    agent.policy_network.load_state_dict(checkpoint)
    agent.policy_network.eval()
    agent.epsilon = 0.0

    env = GeneralizedGridWorld(obstacles=obstacles)
    state = env.reset()

    visited_states = {}
    terminated = False
    truncated = False

    objective_collected = False
    exit_reached = False

    for step in range(50):

        position = (
            round(state[0] * 4),
            round(state[1] * 4)
        )

        has_objective = int(state[2])
        key = (position, has_objective)

        visited_states[key] = visited_states.get(key, 0) + 1

        # Only allow actions that are valid in the current state.
        valid_actions = env.get_valid_actions()

        action = agent.select_action(state, valid_actions)

        next_state, reward, terminated, truncated, info = env.step(action)

        next_position = (
            round(next_state[0] * 4),
            round(next_state[1] * 4)
        )

        print(
            f"Step {step + 1:02d} | "
            f"{position} -> {next_position} | "
            f"{ACTION_NAMES[action]:5s} | "
            f"Reward: {reward:3d} | "
            f"Objective: {int(next_state[2])}"
        )

        state = next_state

        if terminated or truncated:
            break

    objective_collected = bool(state[2])

    # In this environment, successful termination means the exit was reached.
    exit_reached = bool(terminated and objective_collected)

    repeated = {
        key: count
        for key, count in visited_states.items()
        if count > 1
    }

    print("\nDIAGNOSIS")
    print("-" * 55)
    print(f"Total steps: {step + 1}")
    print(f"Objective collected: {objective_collected}")
    print(f"Exit reached: {exit_reached}")
    print(f"Episode terminated: {terminated}")
    print(f"Episode truncated: {truncated}")
    print(f"Unique states visited: {len(visited_states)}")
    print(f"Repeated states: {len(repeated)}")

    if repeated:
        print("\nRepeated states:")
        for key, count in repeated.items():
            print(f"  {key}: {count} visits")

    if not objective_collected:
        print("\nFailure type: Agent did not collect the objective.")
    elif not exit_reached:
        print("\nFailure type: Agent collected the objective but did not reach the exit.")
    else:
        print("\nResult: Successful navigation!")


if __name__ == "__main__":

    obstacles = generate_random_obstacles(
        seed=1000,
        obstacle_count=6
    )

    print("TEST LAYOUT: SEED 1000")
    print("Obstacles:", sorted(obstacles))

    diagnose_agent(
        GeneralizedDQNAgent,
        "outputs/masked_generalized_dqn_model.pth",
        obstacles,
        "MASKED STANDARD DQN"
    )

    diagnose_agent(
        GeneralizedDoubleDQNAgent,
        "outputs/masked_generalized_double_dqn_model.pth",
        obstacles,
        "MASKED DOUBLE DQN"
    )
