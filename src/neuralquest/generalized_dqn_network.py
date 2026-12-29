
import torch
import torch.nn as nn


class GeneralizedQNetwork(nn.Module):
    """
    Neural network that predicts Q-values using
    both agent information and obstacle layout.
    """

    def __init__(self, state_size=28, action_size=4):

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

        return self.network(state)


if __name__ == "__main__":

    device = torch.device(
        "mps" if torch.backends.mps.is_available()
        else "cpu"
    )

    model = GeneralizedQNetwork().to(device)

    sample_state = torch.tensor(
        [
            0.0, 0.0, 0,
            0, 0, 1, 0, 0,
            0, 1, 0, 1, 0,
            0, 0, 0, 0, 1,
            0, 1, 0, 0, 0,
            0, 0, 0, 1, 0
        ],
        dtype=torch.float32,
        device=device
    )

    sample_state = sample_state.unsqueeze(0)

    q_values = model(sample_state)

    total_parameters = sum(
        parameter.numel()
        for parameter in model.parameters()
    )

    print("GENERALIZED DQN NETWORK")
    print("-----------------------")

    print("Device:", device)
    print("Input shape:", sample_state.shape)
    print("Predicted Q-values:", q_values)
    print("Output shape:", q_values.shape)

    print("Trainable parameters:", total_parameters)

    print("\nNetwork architecture:")
    print(model)
