
import random
import torch
import torch.optim as optim

from neuralquest.dqn_network import QNetwork
from neuralquest.replay_buffer import ReplayBuffer
from neuralquest.target_network import create_networks


def encode_state(state, grid_height=5, grid_width=5):
    """
    Normalize a GridWorld state for the neural network.

    State format: (row, column, has_objective)
    """

    row, col, has_objective = state

    normalized_state = [
        row / (grid_height - 1),
        col / (grid_width - 1),
        float(has_objective)
    ]

    return normalized_state


class DQNAgent:

    def __init__(
        self,
        state_size=3,
        action_size=4,
        learning_rate=0.001,
        gamma=0.95,
        epsilon=1.0,
        buffer_capacity=10000
    ):

        # Select available device
        self.device = torch.device(
            "mps" if torch.backends.mps.is_available()
            else "cpu"
        )

        # Learning parameters
        self.gamma = gamma
        self.epsilon = epsilon
        self.action_size = action_size

        # Create policy and target networks
        self.policy_network, self.target_network = (
            create_networks(self.device)
        )

        # Optimizer updates policy network weights
        self.optimizer = optim.Adam(
            self.policy_network.parameters(),
            lr=learning_rate
        )

        # Store past experiences
        self.replay_buffer = ReplayBuffer(
            capacity=buffer_capacity
        )

    def select_action(self, state):
        """
        Choose an action using epsilon-greedy strategy.
        """

        # Exploration: choose a random action
        if random.random() < self.epsilon:
            return random.randrange(self.action_size)

        # Exploitation: choose the action with highest Q-value
        encoded_state = encode_state(state)

        state_tensor = torch.tensor(
            encoded_state,
            dtype=torch.float32,
            device=self.device
        ).unsqueeze(0)

        with torch.no_grad():
            q_values = self.policy_network(state_tensor)

        action = q_values.argmax(dim=1).item()

        return action


if __name__ == "__main__":

    agent = DQNAgent()

    sample_state = (0, 0, False)

    print("DQN Action Selection Test")
    print("-------------------------")

    # Test exploration
    agent.epsilon = 1.0

    action = agent.select_action(sample_state)

    print("Exploration action:", action)

    # Test exploitation
    agent.epsilon = 0.0

    action = agent.select_action(sample_state)

    print("Exploitation action:", action)

    print("\nAction mapping:")
    print("0 = Up")
    print("1 = Down")
    print("2 = Left")
    print("3 = Right")
