
import random
import torch
import torch.nn as nn
import torch.optim as optim

from neuralquest.dqn_network import QNetwork
from neuralquest.replay_buffer import ReplayBuffer
from neuralquest.target_network import create_networks


def encode_state(state, grid_height=5, grid_width=5):
    """Normalize a GridWorld state."""

    row, col, has_objective = state

    return [
        row / (grid_height - 1),
        col / (grid_width - 1),
        float(has_objective)
    ]


class DQNAgent:

    def __init__(
        self,
        state_size=3,
        action_size=4,
        learning_rate=0.001,
        gamma=0.95,
        epsilon=1.0,
        buffer_capacity=10000,
        target_update_frequency=100
    ):

        self.device = torch.device(
            "mps" if torch.backends.mps.is_available()
            else "cpu"
        )

        # Learning parameters
        self.gamma = gamma
        self.epsilon = epsilon
        self.epsilon_decay = 0.995
        self.epsilon_min = 0.05
        self.action_size = action_size

        # Target network synchronization
        self.target_update_frequency = target_update_frequency
        self.optimization_steps = 0

        # Create policy and target networks
        self.policy_network, self.target_network = (
            create_networks(self.device)
        )

        # Optimizer
        self.optimizer = optim.Adam(
            self.policy_network.parameters(),
            lr=learning_rate
        )

        # Huber loss
        self.loss_function = nn.SmoothL1Loss()

        # Replay buffer
        self.replay_buffer = ReplayBuffer(
            capacity=buffer_capacity
        )

    def select_action(self, state):
        """Choose an action using epsilon-greedy strategy."""

        if random.random() < self.epsilon:
            return random.randrange(self.action_size)

        encoded_state = encode_state(state)

        state_tensor = torch.tensor(
            encoded_state,
            dtype=torch.float32,
            device=self.device
        ).unsqueeze(0)

        with torch.no_grad():
            q_values = self.policy_network(state_tensor)

        return q_values.argmax(dim=1).item()

    def decay_epsilon(self):
        """Gradually reduce exploration."""

        self.epsilon = max(
            self.epsilon_min,
            self.epsilon * self.epsilon_decay
        )

    def update_target_network(self):
        """Copy policy network weights to target network."""

        self.target_network.load_state_dict(
            self.policy_network.state_dict()
        )

        self.target_network.eval()

    def optimize_model(self, batch_size=32):
        """Train the policy network using replay experiences."""

        if len(self.replay_buffer) < batch_size:
            return None

        batch = self.replay_buffer.sample(batch_size)

        states, actions, rewards, next_states, terminated = zip(
            *batch
        )

        states = torch.tensor(
            [encode_state(state) for state in states],
            dtype=torch.float32,
            device=self.device
        )

        actions = torch.tensor(
            actions,
            dtype=torch.long,
            device=self.device
        )

        rewards = torch.tensor(
            rewards,
            dtype=torch.float32,
            device=self.device
        )

        next_states = torch.tensor(
            [encode_state(state) for state in next_states],
            dtype=torch.float32,
            device=self.device
        )

        terminated = torch.tensor(
            terminated,
            dtype=torch.float32,
            device=self.device
        )

        # Policy network predicts Q-values
        predicted_q_values = self.policy_network(states)

        predicted_q_values = predicted_q_values.gather(
            1,
            actions.unsqueeze(1)
        ).squeeze(1)

        # Target network calculates Bellman targets
        with torch.no_grad():

            next_q_values = self.target_network(next_states)

            max_next_q_values = next_q_values.max(
                dim=1
            ).values

            target_q_values = (
                rewards
                + self.gamma
                * max_next_q_values
                * (1 - terminated)
            )

        # Calculate loss
        loss = self.loss_function(
            predicted_q_values,
            target_q_values
        )

        # Backpropagation
        self.optimizer.zero_grad()

        loss.backward()

        # Gradient clipping
        torch.nn.utils.clip_grad_norm_(
            self.policy_network.parameters(),
            max_norm=10.0
        )

        # Update policy network weights
        self.optimizer.step()

        # Count successful optimization steps
        self.optimization_steps += 1

        # Synchronize target network periodically
        if (
            self.optimization_steps
            % self.target_update_frequency == 0
        ):
            self.update_target_network()

        return loss.item()


if __name__ == "__main__":

    agent = DQNAgent()

    print("DQN Agent Initialization")
    print("------------------------")
    print("Device:", agent.device)
    print("Initial epsilon:", agent.epsilon)
    print("Target update frequency:", agent.target_update_frequency)
    print("Optimization steps:", agent.optimization_steps)

    print("\nTesting epsilon decay:")

    for episode in range(10):
        agent.decay_epsilon()
        print(
            f"Episode {episode + 1}: "
            f"epsilon = {agent.epsilon:.4f}"
        )

    print("\nOptimization without experiences:")
    print("Result:", agent.optimize_model())
