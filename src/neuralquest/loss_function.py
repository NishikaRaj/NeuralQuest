
import torch
import torch.nn as nn


def calculate_loss(predicted_q_values, target_q_values):
    """
    Calculate Huber Loss between predicted
    Q-values and Bellman targets.
    """

    loss_function = nn.SmoothL1Loss()

    loss = loss_function(
        predicted_q_values,
        target_q_values
    )

    return loss


if __name__ == "__main__":

    # Q-values predicted by the policy network
    predicted_q_values = torch.tensor(
        [25.0, 15.0],
        requires_grad=True
    )

    # Targets calculated using Bellman equation
    target_q_values = torch.tensor(
        [29.0, 17.0]
    )

    loss = calculate_loss(
        predicted_q_values,
        target_q_values
    )

    print("Predicted Q-values:", predicted_q_values)
    print("Target Q-values:", target_q_values)
    print("Huber Loss:", loss.item())

    # Calculate gradients using backpropagation
    loss.backward()

    print("\nGradients:", predicted_q_values.grad)
