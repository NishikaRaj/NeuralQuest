
import random
import torch
import torch.nn as nn
import torch.optim as optim

from neuralquest.dqn_network import QNetwork
from neuralquest.replay_buffer import ReplayBuffer
from neuralquest.target_network import create_networks


def encode_state(state, grid_height=5, grid_width=5):
    """
    Normalize a GridWorld state.

    State format: (row, column, has_objective)
    """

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
        buffer_capacity=10000
    ):

        self.device = torch.device(
            "mps" if torch.backends.mps.is_available()
            else "cpu"
        )

        self.gamma = gamma
        self.epsilon = epsilon
        self.action_size = action_size

        self.policy_network, self.target_network = (
            create_networks(self.device)
        )

        self.optimizer = optim.Adam(
            self.policy_network.parameters(),
            lr=learning_rate
        )

        self.loss_function = nn.SmoothL1Loss()

        self.replay_buffer = ReplayBuffer(
            capacity=buffer_capacity
        )

    def select_action(self, state):
        """Choose an action using epsilon-greedy."""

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

    def optimize_model(self, batch_size=32):
        """
        Train the policy network using a random batch
        from the Replay Buffer.
        """

        # Step 1: Check whether enough experiences exist
        if len(self.replay_buffer) < batch_size:
            return None

        # Step 2: Randomly sample a batch
        batch = self.replay_buffer.sample(batch_size)

        states, actions, rewards, next_states, terminated = zip(
            *batch
        )

        # Step 3: Convert experiences into tensors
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

        # Step 4: Predict Q-values for chosen actions
        predicted_q_values = self.policy_network(states)

        predicted_q_values = predicted_q_values.gather(
            1,
            actions.unsqueeze(1)
        ).squeeze(1)

        # Step 5: Calculate target Q-values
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

        # Step 6: Calculate Huber Loss
        loss = self.loss_function(
            predicted_q_values,
            target_q_values
        )

        # Step 7: Update policy network
        self.optimizer.zero_grad()

        loss.backward()

        torch.nn.utils.clip_grad_norm_(
            self.policy_network.parameters(),
            max_norm=10.0
        )

        self.optimizer.step()

        return loss.item()


if __name__ == "__main__":

    agent = DQNAgent()

    print("DQN Agent Initialization")
    print("------------------------")
    print("Device:", agent.device)
    print("Policy network:", agent.policy_network)
    print("Target network:", agent.target_network)
    print("Replay Buffer size:", len(agent.replay_buffer))

    print("\nOptimization test:")
    print("Result without experiences:", agent.optimize_model())
