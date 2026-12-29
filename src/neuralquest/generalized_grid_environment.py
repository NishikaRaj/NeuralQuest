
class GeneralizedGridWorld:
    """
    A configurable GridWorld that provides layout-aware
    observations for reinforcement learning agents.
    """

    def __init__(self, obstacles=None):

        self.rows = 5
        self.cols = 5

        self.start = (0, 0)
        self.objective = (3, 3)
        self.exit = (4, 4)

        default_obstacles = {
            (0, 2),
            (1, 1),
            (1, 3),
            (2, 4),
            (3, 1),
            (4, 3)
        }

        self.obstacles = (
            set(obstacles)
            if obstacles is not None
            else default_obstacles
        )

        important_positions = {
            self.start,
            self.objective,
            self.exit
        }

        for position in self.obstacles:

            row, col = position

            if not (
                0 <= row < self.rows
                and 0 <= col < self.cols
            ):
                raise ValueError(
                    f"Obstacle outside grid: {position}"
                )

            if position in important_positions:
                raise ValueError(
                    f"Obstacle overlaps important position: {position}"
                )

        self.actions = {
            0: (-1, 0),
            1: (1, 0),
            2: (0, -1),
            3: (0, 1)
        }

        self.max_steps = 50

        self.reset()

    def reset(self):

        self.agent_position = self.start
        self.has_objective = False
        self.current_step = 0
        self.episode_over = False

        return self.get_state()

    def get_state(self):

        row, col = self.agent_position

        # Normalize agent position
        normalized_row = row / (self.rows - 1)
        normalized_col = col / (self.cols - 1)

        # Encode objective status
        objective_status = int(self.has_objective)

        # Encode the complete obstacle layout
        obstacle_map = []

        for r in range(self.rows):

            for c in range(self.cols):

                obstacle_map.append(
                    int((r, c) in self.obstacles)
                )

        # Combine all observations
        observation = [
            normalized_row,
            normalized_col,
            objective_status
        ] + obstacle_map

        return observation

    def step(self, action):

        if self.episode_over:
            raise RuntimeError(
                "Episode has ended. Call reset() first."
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

        # Objective collection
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

    env = GeneralizedGridWorld()

    state = env.reset()

    print("GENERALIZED GRID WORLD")
    print("----------------------")

    print("Initial observation:", state)
    print("Observation length:", len(state))

    print("\nObstacle map:")

    for row in range(env.rows):

        start = row * env.cols
        end = start + env.cols

        print(state[3 + start:3 + end])

    print("\nTesting one RIGHT action:")

    next_state, reward, terminated, truncated, info = env.step(3)

    print("Next observation:", next_state)
    print("Reward:", reward)
    print("Terminated:", terminated)
    print("Truncated:", truncated)
    print("Info:", info)
