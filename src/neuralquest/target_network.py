
import torch

from neuralquest.dqn_network import QNetwork


def create_networks(device):
    """
    Create policy and target networks
    with identical initial weights.
    """

    # Network that learns continuously
    policy_network = QNetwork().to(device)

    # Network that provides stable target values
    target_network = QNetwork().to(device)

    # Copy policy network weights
    target_network.load_state_dict(
        policy_network.state_dict()
    )

    # Freeze target network
    target_network.eval()

    for parameter in target_network.parameters():
        parameter.requires_grad = False

    return policy_network, target_network


if __name__ == "__main__":

    device = torch.device(
        "mps" if torch.backends.mps.is_available()
        else "cpu"
    )

    policy, target = create_networks(device)

    print("Device:", device)

    print("\nPolicy Network:")
    print(policy)

    print("\nTarget Network:")
    print(target)

    # Verify both networks start with identical weights
    identical = all(
        torch.equal(p1, p2)
        for p1, p2 in zip(
            policy.parameters(),
            target.parameters()
        )
    )

    print("\nAre initial weights identical?", identical)

    # Verify target network is frozen
    frozen = all(
        not parameter.requires_grad
        for parameter in target.parameters()
    )

    print("Is target network frozen?", frozen)
