
import torch

from neuralquest.generalized_dqn_agent import GeneralizedDQNAgent


agent = GeneralizedDQNAgent(
    target_update_frequency=100
)

print("TARGET NETWORK SYNCHRONIZATION TEST")
print("=" * 45)

# Add enough varied experiences for training
for i in range(64):

    state = [
        (i % 5) / 4,
        ((i + 1) % 5) / 4,
        i % 2
    ] + [int((i + j) % 3 == 0) for j in range(25)]

    next_state = [
        ((i + 1) % 5) / 4,
        ((i + 2) % 5) / 4,
        (i + 1) % 2
    ] + [int((i + j + 1) % 3 == 0) for j in range(25)]

    agent.replay_buffer.add(
        state,
        i % 4,
        float(i % 5 - 2),
        next_state,
        False
    )


def networks_are_equal():

    return all(
        torch.equal(policy, target)
        for policy, target in zip(
            agent.policy_network.parameters(),
            agent.target_network.parameters()
        )
    )


print("Initial networks identical:", networks_are_equal())

# Perform 99 optimization steps
for _ in range(99):
    agent.optimize_model(batch_size=32)

print("\nAfter 99 optimization steps:")
print("Optimization steps:", agent.optimization_steps)
print("Networks identical:", networks_are_equal())

# Perform the 100th optimization step
agent.optimize_model(batch_size=32)

print("\nAfter 100 optimization steps:")
print("Optimization steps:", agent.optimization_steps)
print("Networks identical:", networks_are_equal())
