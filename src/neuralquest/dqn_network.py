
import torch
import torch.nn as nn


class QNetwork(nn.Module):
    """
    Neural network that approximates Q-values
    for the NeuralQuest environment.
    """

    def __init__(self, state_size=3, action_size=4):

        super().__init__()

        self.network = nn.Sequential(

            # Input layer -> Hidden layer 1
            nn.Linear(state_size, 64),
            nn.ReLU(),

            # Hidden layer 1 -> Hidden layer 2
            nn.Linear(64, 64),
            nn.ReLU(),

            # Hidden layer 2 -> Output layer
            nn.Linear(64, action_size)
        )

    def forward(self, state):
        """Pass a state through the neural network."""

        return self.network(state)


if __name__ == "__main__":

    device = torch.device(
        "mps" if torch.backends.mps.is_available() else "cpu"
    )

    model = QNetwork().to(device)

    # Example state: row=2, column=3, objective collected
    sample_state = torch.tensor(
        [2.0, 3.0, 1.0],
        dtype=torch.float32,
        device=device
    )

    # Add batch dimension
    sample_state = sample_state.unsqueeze(0)

    q_values = model(sample_state)

    print("Device:", device)
    print("Input state:", sample_state)
    print("Predicted Q-values:", q_values)
    print("Output shape:", q_values.shape)

    print("\nNetwork architecture:")
    print(model)
