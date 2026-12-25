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

        # Agent's initial position
        self.agent_position = self.start

        # Has the agent collected the objective?
        self.has_objective = False