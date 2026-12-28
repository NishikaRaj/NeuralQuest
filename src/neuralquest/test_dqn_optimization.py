
import torch

from neuralquest.grid_environment import GridWorld
from neuralquest.dqn_agent import DQNAgent
from neuralquest.collect_experience import collect_experience


def main():

    env = GridWorld()
    agent = DQNAgent()

    # Stage 1: Collect experiences
    print("STAGE 1: EXPERIENCE COLLECTION")
    print("=" * 40)

    collect_experience(
        agent=agent,
        env=env,
        episodes=5
    )

    print("\nTotal experiences:", len(agent.replay_buffer))

    # Stage 2: Record initial network weights
    print("\nSTAGE 2: NETWORK OPTIMIZATION")
    print("=" * 40)

    initial_weights = (
        next(agent.policy_network.parameters())
        .detach()
        .clone()
    )

    # Stage 3: Perform one optimization step
    loss = agent.optimize_model(batch_size=32)

    # Stage 4: Check whether weights changed
    updated_weights = (
        next(agent.policy_network.parameters())
        .detach()
    )

    weights_changed = not torch.equal(
        initial_weights,
        updated_weights
    )

    print("Training loss:", loss)
    print("Policy network weights changed:", weights_changed)

    print("\nOptimization experiment completed!")


if __name__ == "__main__":
    main()
