
import random
from collections import deque


class GeneralizedReplayBuffer:
    """
    Replay buffer for generalized reinforcement learning.

    Each experience stores:
    state, action, reward, next_state,
    terminated, next_valid_actions
    """

    def __init__(self, capacity=10000):

        self.buffer = deque(maxlen=capacity)

    def add(
        self,
        state,
        action,
        reward,
        next_state,
        terminated,
        next_valid_actions
    ):

        experience = (
            state,
            action,
            reward,
            next_state,
            terminated,
            next_valid_actions
        )

        self.buffer.append(experience)

    def sample(self, batch_size):

        return random.sample(self.buffer, batch_size)

    def __len__(self):

        return len(self.buffer)


if __name__ == "__main__":

    buffer = GeneralizedReplayBuffer(capacity=100)

    buffer.add(
        state=[0.0] * 28,
        action=3,
        reward=-1,
        next_state=[0.1] * 28,
        terminated=False,
        next_valid_actions=[1, 2]
    )

    print("GENERALIZED REPLAY BUFFER")
    print("-------------------------")

    print("Stored experiences:", len(buffer))

    experience = buffer.buffer[0]

    print("State size:", len(experience[0]))
    print("Action:", experience[1])
    print("Reward:", experience[2])
    print("Terminated:", experience[4])
    print("Next valid actions:", experience[5])
