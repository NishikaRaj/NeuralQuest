
class GridWorld:
    """
    A grid-based environment for reinforcement learning.

    The agent must collect an objective and reach the exit
    while avoiding obstacles.
    """

    def __init__(self):

        # Grid dimensions
        self.rows = 5
        self.cols = 5

        # Important positions
        self.start = (0, 0)
        self.objective = (3, 3)
        self.exit = (4, 4)

        # Obstacle positions
        self.obstacles = {
            (0, 2),
            (1, 1),
            (1, 3),
            (2, 0),
            (2, 4),
            (3, 1),
            (4, 3)
        }

        # Available actions
        self.actions = {
            0: (-1, 0),  # Up
            1: (1, 0),   # Down
            2: (0, -1),  # Left
            3: (0, 1)    # Right
        }

        # Agent state
        self.agent_position = self.start
        self.has_objective = False

        # Episode management
        self.max_steps = 50
        self.current_step = 0
        self.episode_over = False

    def reset(self):
        """Reset the environment."""

        self.agent_position = self.start
        self.has_objective = False
        self.current_step = 0
        self.episode_over = False

        return self.get_state()

    def get_state(self):
        """Return the current state."""

        row, col = self.agent_position

        return (row, col, self.has_objective)

    def step(self, action):
        """
        Execute an action.

        Returns:
        next_state, reward, terminated, truncated, info
        """

        if self.episode_over:
            raise RuntimeError(
                "Episode has ended. Call reset() before taking another action."
            )

        if action not in self.actions:
            raise ValueError("Invalid action!")

        row, col = self.agent_position

        self.current_step += 1

        row_change, col_change = self.actions[action]

        new_row = row + row_change
        new_col = col + col_change

        reward = -1

        # Boundary detection
        if (
            new_row < 0 or new_row >= self.rows
            or new_col < 0 or new_col >= self.cols
        ):
            new_row, new_col = row, col

        # Obstacle detection
        elif (new_row, new_col) in self.obstacles:
            new_row, new_col = row, col

        # Update position
        self.agent_position = (new_row, new_col)

        # Collect objective
        if (
            self.agent_position == self.objective
            and not self.has_objective
        ):
            self.has_objective = True
            reward = 10

        # Check successful completion
        terminated = (
            self.agent_position == self.exit
            and self.has_objective
        )

        if terminated:
            reward = 50

        # Check time limit
        truncated = (
            self.current_step >= self.max_steps
            and not terminated
        )

        self.episode_over = terminated or truncated

        info = {
            "position": self.agent_position,
            "has_objective": self.has_objective,
            "steps": self.current_step
        }

        return (
            self.get_state(),
            reward,
            terminated,
            truncated,
            info
        )


if __name__ == "__main__":

    env = GridWorld()

    print("Initial state:", env.reset())

    result = env.step(3)

    print("\nAfter moving RIGHT:")
    print("State:", result[0])
    print("Reward:", result[1])
    print("Terminated:", result[2])
    print("Truncated:", result[3])
    print("Info:", result[4])
