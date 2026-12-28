
import torch

from neuralquest.dqn_agent import DQNAgent


def networks_are_identical(policy, target):

    for policy_param, target_param in zip(
        policy.parameters(),
        target.parameters()
    ):
        if not torch.equal(policy_param, target_param):
            return False

    return True


def main():

    # Use a small synchronization frequency for testing
    agent = DQNAgent(target_update_frequency=2)

    print("TARGET NETWORK SYNCHRONIZATION TEST")
    print("=" * 45)

    # Test 1: Initial weights
    print("\nTEST 1: Initial network weights")

    print(
        "Networks identical:",
        networks_are_identical(
            agent.policy_network,
            agent.target_network
        )
    )

    # Test 2: Change policy network weights manually
    print("\nTEST 2: Change policy network weights")

    with torch.no_grad():
        for parameter in agent.policy_network.parameters():
            parameter.add_(0.1)

    print(
        "Networks identical after policy change:",
        networks_are_identical(
            agent.policy_network,
            agent.target_network
        )
    )

    # Test 3: Synchronize target network
    print("\nTEST 3: Synchronize target network")

    agent.update_target_network()

    print(
        "Networks identical after synchronization:",
        networks_are_identical(
            agent.policy_network,
            agent.target_network
        )
    )

    print("\nSynchronization test completed!")


if __name__ == "__main__":
    main()
