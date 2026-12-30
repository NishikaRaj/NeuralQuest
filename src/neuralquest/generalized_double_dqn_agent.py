
import random

import torch
import torch.nn as nn
import torch.optim as optim

from neuralquest.generalized_dqn_network import GeneralizedQNetwork
from neuralquest.generalized_replay_buffer import GeneralizedReplayBuffer


def encode_state(state):
    """
    The generalized environment returns
    a normalized 28-feature observation.
    """
    return state


class GeneralizedDoubleDQNAgent:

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

        self.update_target_network()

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
        Select only from currently valid actions.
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

        # Exploration
        if random.random() < self.epsilon:

            return random.choice(valid_actions)

        # Exploitation
        state_tensor = torch.tensor(
            encode_state(state),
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

        # Construct valid-action mask for every next state
        next_action_mask = torch.zeros(
            (batch_size, self.action_size),
            dtype=torch.bool,
            device=self.device
        )

        for index, valid_actions in enumerate(next_valid_actions):

            for action in valid_actions:

                next_action_mask[index, action] = True

        # Q-values for actions actually taken
        predicted_q_values = self.policy_network(
            states
        ).gather(
            1,
            actions.unsqueeze(1)
        ).squeeze(1)

        # Double DQN target calculation
        with torch.no_grad():

            # STEP 1:
            # Policy network selects the best VALID action
            next_policy_q_values = self.policy_network(
                next_states
            )

            masked_policy_q_values = next_policy_q_values.masked_fill(
                ~next_action_mask,
                float("-inf")
            )

            next_actions = masked_policy_q_values.argmax(
                dim=1,
                keepdim=True
            )

            # STEP 2:
            # Target network evaluates the selected action
            next_target_q_values = self.target_network(
                next_states
            )

            next_q_values = next_target_q_values.gather(
                1,
                next_actions
            ).squeeze(1)

            # Terminal transitions do not bootstrap
            next_q_values = torch.where(
                terminated,
                torch.zeros_like(next_q_values),
                next_q_values
            )

            target_q_values = (
                rewards
                + self.gamma * next_q_values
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

    agent = GeneralizedDoubleDQNAgent()

    print("MASKED GENERALIZED DOUBLE DQN AGENT")
    print("-----------------------------------")

    print("Device:", agent.device)
    print("State size: 28")
    print("Action size:", agent.action_size)

    print(
        "Policy parameters:",
        sum(p.numel() for p in agent.policy_network.parameters())
    )

    print(
        "Target parameters:",
        sum(p.numel() for p in agent.target_network.parameters())
    )

    print("Initial epsilon:", agent.epsilon)

    sample_state = [0.0, 0.0, 0] + [0] * 25
    valid_actions = [1, 3]

    selected_action = agent.select_action(
        sample_state,
        valid_actions
    )

    print("\nTesting masked action selection:")
    print("Valid actions:", valid_actions)
    print("Selected action:", selected_action)
    print("Selected action is valid:", selected_action in valid_actions)

    agent.decay_epsilon()

    print("\nEpsilon after decay:", agent.epsilon)

    print(
        "\nOptimization without experiences:",
        agent.optimize_model()
    )
