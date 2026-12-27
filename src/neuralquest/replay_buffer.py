
import random
from collections import deque


class ReplayBuffer:
    """
    Stores the agent's past experiences
    and samples random batches for training.
    """

    def __init__(self, capacity=10000):

        self.buffer = deque(maxlen=capacity)

    def add(self, state, action, reward, next_state, done):
        """Store one experience transition."""

        experience = (
            state,
            action,
            reward,
            next_state,
            done
        )

        self.buffer.append(experience)

    def sample(self, batch_size):
        """Randomly sample a batch of experiences."""

        return random.sample(self.buffer, batch_size)

    def __len__(self):
        return len(self.buffer)


if __name__ == "__main__":

    memory = ReplayBuffer(capacity=1000)

    memory.add(
        state=(0, 0, False),
        action=1,
        reward=-1,
        next_state=(1, 0, False),
        done=False
    )

    memory.add(
        state=(1, 0, False),
        action=1,
        reward=-1,
        next_state=(2, 0, False),
        done=False
    )

    memory.add(
        state=(3, 3, False),
        action=3,
        reward=10,
        next_state=(3, 3, True),
        done=False
    )

    print("Replay Buffer Test")
    print("------------------")

    print("Stored experiences:", len(memory))

    batch = memory.sample(2)

    print("\nRandomly sampled experiences:")

    for experience in batch:
        print(experience)
