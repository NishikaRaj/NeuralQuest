
class GeneralizedGridWorld:
    """
    Configurable layout-aware GridWorld environment.

    Provides valid-action information for reinforcement
    learning agents.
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

    def get_valid_actions(self):

        row, col = self.agent_position

        valid_actions = []

        for action, (row_change, col_change) in self.actions.items():

            new_row = row + row_change
            new_col = col + col_change

            inside_grid = (
                0 <= new_row < self.rows
                and 0 <= new_col < self.cols
            )

            not_obstacle = (
                (new_row, new_col) not in self.obstacles
            )

            if inside_grid and not_obstacle:
                valid_actions.append(action)

        return valid_actions

    def get_state(self):

        row, col = self.agent_position

        normalized_row = row / (self.rows - 1)
        normalized_col = col / (self.cols - 1)

        objective_status = int(self.has_objective)

        obstacle_map = []

        for r in range(self.rows):

            for c in range(self.cols):

                obstacle_map.append(
                    int((r, c) in self.obstacles)
                )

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

        if action not in self.get_valid_actions():
            raise ValueError(
                f"Action {action} is not valid from "
                f"position {self.agent_position}"
            )

        row, col = self.agent_position

        self.current_step += 1

        row_change, col_change = self.actions[action]

        new_row = row + row_change
        new_col = col + col_change

        self.agent_position = (new_row, new_col)

        reward = -1

        if (
            self.agent_position == self.objective
            and not self.has_objective
        ):
            self.has_objective = True
            reward = 10

        terminated = (
            self.agent_position == self.exit
            and self.has_objective
        )

        if terminated:
            reward = 50

        truncated = (
            self.current_step >= self.max_steps
            and not terminated
        )

        self.episode_over = terminated or truncated

        info = {
            "position": self.agent_position,
            "has_objective": self.has_objective,
            "steps": self.current_step,
            "valid_actions": self.get_valid_actions()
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

    print("Initial valid actions:", env.get_valid_actions())

    print("\nTesting one RIGHT action:")

    next_state, reward, terminated, truncated, info = env.step(3)

    print("Next position:", info["position"])
    print("Reward:", reward)
    print("Valid actions now:", info["valid_actions"])
