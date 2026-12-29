
import random
from collections import deque


# Environment configuration
ROWS = 5
COLS = 5

START = (0, 0)
OBJECTIVE = (3, 3)
EXIT = (4, 4)

ACTIONS = [
    (-1, 0),  # Up
    (1, 0),   # Down
    (0, -1),  # Left
    (0, 1)    # Right
]


def is_solvable(obstacles):
    """
    Check whether the agent can collect the objective
    and reach the exit using BFS.
    """

    initial_state = (START[0], START[1], False)

    queue = deque([initial_state])
    visited = {initial_state}

    while queue:

        row, col, has_objective = queue.popleft()

        for dr, dc in ACTIONS:

            new_row = row + dr
            new_col = col + dc

            # Check grid boundaries
            if not (0 <= new_row < ROWS):
                continue

            if not (0 <= new_col < COLS):
                continue

            new_position = (new_row, new_col)

            # Cannot move through obstacles
            if new_position in obstacles:
                continue

            # Check whether the objective is collected
            new_has_objective = (
                has_objective or new_position == OBJECTIVE
            )

            # Success: reach exit after collecting objective
            if new_position == EXIT and new_has_objective:
                return True

            next_state = (
                new_row,
                new_col,
                new_has_objective
            )

            if next_state not in visited:

                visited.add(next_state)
                queue.append(next_state)

    return False


def generate_random_obstacles(
    seed=None,
    obstacle_count=6,
    max_attempts=1000
):
    """
    Generate a random obstacle layout.

    Reject layouts that prevent the agent from
    collecting the objective and reaching the exit.
    """

    rng = random.Random(seed)

    protected_positions = {
        START,
        OBJECTIVE,
        EXIT
    }

    available_positions = [
        (row, col)
        for row in range(ROWS)
        for col in range(COLS)
        if (row, col) not in protected_positions
    ]

    if not 0 <= obstacle_count <= len(available_positions):
        raise ValueError("Invalid obstacle count.")

    for attempt in range(max_attempts):

        obstacles = set(
            rng.sample(available_positions, obstacle_count)
        )

        if is_solvable(obstacles):
            return obstacles

    raise RuntimeError(
        "Could not generate a solvable layout."
    )


def display_layout(obstacles):

    print("\nGenerated layout:")

    for row in range(ROWS):

        cells = []

        for col in range(COLS):

            position = (row, col)

            if position == START:
                symbol = "S"

            elif position == OBJECTIVE:
                symbol = "O"

            elif position == EXIT:
                symbol = "E"

            elif position in obstacles:
                symbol = "#"

            else:
                symbol = "."

            cells.append(symbol)

        print(" ".join(cells))


if __name__ == "__main__":

    print("NEURALQUEST")
    print("PROCEDURAL LAYOUT GENERATOR")
    print("=" * 35)

    for seed in range(5):

        obstacles = generate_random_obstacles(
            seed=seed,
            obstacle_count=6
        )

        print(f"\nLayout {seed + 1}")
        print("Obstacles:", sorted(obstacles))
        print("Solvable:", is_solvable(obstacles))

        display_layout(obstacles)
