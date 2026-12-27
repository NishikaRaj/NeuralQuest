
import torch


def calculate_bellman_target(
    rewards,
    next_q_values,
    dones,
    gamma=0.95
):
    """
    Calculate Bellman targets for DQN.
    """

    # Find the highest future Q-value
    max_next_q_values = next_q_values.max(
        dim=1
    )[0]

    # Calculate the Bellman target
    targets = rewards + (
        gamma
        * max_next_q_values
        * (1 - dones)
    )

    return targets


if __name__ == "__main__":

    # Example: two experiences

    rewards = torch.tensor([10.0, 10.0])

    next_q_values = torch.tensor([
        [12.0, 20.0, 15.0, 8.0],
        [5.0, 9.0, 7.0, 6.0]
    ])

    # First experience: episode continues
    # Second experience: episode has ended
    dones = torch.tensor([0.0, 1.0])

    targets = calculate_bellman_target(
        rewards,
        next_q_values,
        dones
    )

    print("Rewards:", rewards)
    print("\nNext Q-values:")
    print(next_q_values)

    print("\nBellman Targets:", targets)
