
import random

import torch
import torch.nn as nn
import torch.optim as optim

from neuralquest.generalized_dqn_network import GeneralizedQNetwork
from neuralquest.generalized_replay_buffer import GeneralizedReplayBuffer


def encode_state(state):
    """
    The generalized environment already returns
    a normalized 28-feature observation.
    """
    return state


class GeneralizedDQNAgent:

    def __init__(
        self,
        state_size=28,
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

        # Target synchronization
        self.target_update_frequency = target_update_frequency
        self.optimization_steps = 0

        # Policy network
        self.policy_network = GeneralizedQNetwork(
            state_size=state_size,
            action_size=action_size
        ).to(self.device)

        # Target network
        self.target_network = GeneralizedQNetwork(
            state_size=state_size,
            action_size=action_size
        ).to(self.device)

        self.target_network.load_state_dict(
            self.policy_network.state_dict()
        )

        self.target_network.eval()

        for parameter in self.target_network.parameters():
            parameter.requires_grad = False

        # Adam optimizer
        self.optimizer = optim.Adam(
            self.policy_network.parameters(),
            lr=learning_rate
        )

        # Huber loss
        self.loss_function = nn.SmoothL1Loss()

        # Generalized replay buffer
        self.replay_buffer = GeneralizedReplayBuffer(
            capacity=buffer_capacity
        )

    def select_action(self, state, valid_actions):
        """
        Select an action only from the currently
        available valid actions.
        """

        if not valid_actions:
            raise ValueError(
                "No valid actions available in this state."
            )

        if any(
            action < 0 or action >= self.action_size
            for action in valid_actions
        ):
            raise ValueError("Invalid action index provided.")

        # Exploration: randomly choose a valid action
        if random.random() < self.epsilon:

            return random.choice(valid_actions)

        # Exploitation: choose the highest-Q valid action
        encoded_state = encode_state(state)

        state_tensor = torch.tensor(
            encoded_state,
            dtype=torch.float32,
            device=self.device
        ).unsqueeze(0)

        with torch.no_grad():

            q_values = self.policy_network(state_tensor)

            masked_q_values = q_values.clone()

            invalid_actions = [
                action
                for action in range(self.action_size)
                if action not in valid_actions
            ]

            if invalid_actions:

                masked_q_values[0, invalid_actions] = float("-inf")

        return masked_q_values.argmax(dim=1).item()

    def decay_epsilon(self):

        self.epsilon = max(
            self.epsilon_min,
            self.epsilon * self.epsilon_decay
        )

    def update_target_network(self):

        self.target_network.load_state_dict(
            self.policy_network.state_dict()
        )

        self.target_network.eval()

    def optimize_model(self, batch_size=32):

        if len(self.replay_buffer) < batch_size:
            return None

        batch = self.replay_buffer.sample(batch_size)

        (
            states,
            actions,
            rewards,
            next_states,
            terminated,
            next_valid_actions
        ) = zip(*batch)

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
            dtype=torch.bool,
            device=self.device
        )

        # Build a mask for valid next-state actions.
        # True means the action is allowed.
        next_action_mask = torch.zeros(
            (batch_size, self.action_size),
            dtype=torch.bool,
            device=self.device
        )

        for index, valid_actions in enumerate(next_valid_actions):

            for action in valid_actions:

                next_action_mask[index, action] = True

        # Select Q-values for actions actually taken
        predicted_q_values = self.policy_network(
            states
        ).gather(
            1,
            actions.unsqueeze(1)
        ).squeeze(1)

        # Calculate masked Bellman targets
        with torch.no_grad():

            next_q_values = self.target_network(next_states)

            # Ignore invalid next-state actions
            masked_next_q_values = next_q_values.masked_fill(
                ~next_action_mask,
                float("-inf")
            )

            max_next_q_values = masked_next_q_values.max(
                dim=1
            ).values

            # Terminal transitions do not bootstrap.
            # This also safely handles terminal rows
            # where no next actions are available.
            max_next_q_values = torch.where(
                terminated,
                torch.zeros_like(max_next_q_values),
                max_next_q_values
            )

            target_q_values = (
                rewards
                + self.gamma * max_next_q_values
            )

        # Huber loss
        loss = self.loss_function(
            predicted_q_values,
            target_q_values
        )

        # Backpropagation
        self.optimizer.zero_grad()

        loss.backward()

        torch.nn.utils.clip_grad_norm_(
            self.policy_network.parameters(),
            max_norm=10.0
        )

        self.optimizer.step()

        self.optimization_steps += 1

        # Periodic target synchronization
        if (
            self.optimization_steps
            % self.target_update_frequency == 0
        ):

            self.update_target_network()

        return loss.item()


if __name__ == "__main__":

    agent = GeneralizedDQNAgent()

    print("GENERALIZED DQN AGENT")
    print("---------------------")

    print("Device:", agent.device)
    print("State size: 28")
    print("Action size:", agent.action_size)
    print("Initial epsilon:", agent.epsilon)

    print(
        "Policy parameters:",
        sum(p.numel() for p in agent.policy_network.parameters())
    )

    print(
        "Target parameters:",
        sum(p.numel() for p in agent.target_network.parameters())
    )

    print("\nTesting masked action selection:")

    sample_state = [0.0, 0.0, 0] + [0] * 25

    valid_actions = [1, 3]

    action = agent.select_action(
        sample_state,
        valid_actions
    )

    print("Valid actions:", valid_actions)
    print("Selected action:", action)
    print("Selected action is valid:", action in valid_actions)

    print("\nTesting epsilon decay:")

    agent.decay_epsilon()

    print("Updated epsilon:", agent.epsilon)

    print("\nTesting optimization without experiences:")

    print("Result:", agent.optimize_model())
