
class GridWorld:
    """
    A grid-based reinforcement learning environment.

    The agent must collect an objective and reach the exit
    while avoiding obstacles.
    """

    def __init__(self, obstacles=None):

        # Grid dimensions
        self.rows = 5
        self.cols = 5

        # Important positions
        self.start = (0, 0)
        self.objective = (3, 3)
        self.exit = (4, 4)

        # Default obstacle layout
        default_obstacles = {
            (0, 2),
            (1, 1),
            (1, 3),
            (2, 4),
            (3, 1),
            (4, 3)
        }

        # Use custom obstacles if provided
        self.obstacles = (
            set(obstacles)
            if obstacles is not None
            else default_obstacles
        )

        # Validate obstacle positions
        important_positions = {
            self.start,
            self.objective,
            self.exit
        }

        for position in self.obstacles:

            row, col = position

            if not (0 <= row < self.rows and
                    0 <= col < self.cols):
                raise ValueError(
                    f"Obstacle outside grid: {position}"
                )

            if position in important_positions:
                raise ValueError(
                    f"Obstacle overlaps important position: {position}"
                )

        # Available actions
        self.actions = {
            0: (-1, 0),
            1: (1, 0),
            2: (0, -1),
            3: (0, 1)
        }

        # Agent state
        self.agent_position = self.start
        self.has_objective = False

        # Episode management
        self.max_steps = 50
        self.current_step = 0
        self.episode_over = False

    def reset(self):
        self.agent_position = self.start
        self.has_objective = False
        self.current_step = 0
        self.episode_over = False

        return self.get_state()

    def get_state(self):
        row, col = self.agent_position
        return (row, col, self.has_objective)

    def step(self, action):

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

        self.agent_position = (new_row, new_col)

        # Collect objective
        if (
            self.agent_position == self.objective
            and not self.has_objective
        ):
            self.has_objective = True
            reward = 10

        # Successful completion
        terminated = (
            self.agent_position == self.exit
            and self.has_objective
        )

        if terminated:
            reward = 50

        # Time limit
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

    print("Default layout:", env.obstacles)
    print("Initial state:", env.reset())

    custom_obstacles = {
        (0, 1),
        (1, 3),
        (2, 2),
        (3, 0),
        (4, 2)
    }

    custom_env = GridWorld(obstacles=custom_obstacles)

    print("\nCustom layout:", custom_env.obstacles)
    print("Custom initial state:", custom_env.reset())
