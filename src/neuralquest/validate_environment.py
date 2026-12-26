
from collections import deque

from neuralquest.grid_environment import GridWorld


def find_solution(env):
    """Find a valid route using Breadth-First Search (BFS)."""

    start_state = (*env.start, False)

    queue = deque([start_state])
    visited = {start_state}
    parent = {start_state: None}

    action_names = {
        0: "UP",
        1: "DOWN",
        2: "LEFT",
        3: "RIGHT"
    }

    while queue:
        state = queue.popleft()

        row, col, has_objective = state

        # Have we reached the exit with the objective?
        if (row, col) == env.exit and has_objective:

            path = []
            current = state

            while current is not None:
                path.append(current)
                current = parent[current]

            path.reverse()

            return path

        # Explore all possible actions
        for action, (dr, dc) in env.actions.items():

            new_row = row + dr
            new_col = col + dc

            # Check boundaries
            if not (
                0 <= new_row < env.rows
                and 0 <= new_col < env.cols
            ):
                continue

            # Check obstacles
            if (new_row, new_col) in env.obstacles:
                continue

            new_has_objective = (
                has_objective
                or (new_row, new_col) == env.objective
            )

            next_state = (
                new_row,
                new_col,
                new_has_objective
            )

            if next_state not in visited:
                visited.add(next_state)
                parent[next_state] = state
                queue.append(next_state)

    return None


if __name__ == "__main__":

    env = GridWorld()

    path = find_solution(env)

    if path is None:
        print("No valid solution found!")
    else:
        print("VALID ROUTE FOUND!")
        print("\nState sequence:")

        for state in path:
            print(state)

        print("\nTotal moves:", len(path) - 1)
        print("Objective collected:", path[-1][2])
        print("Exit reached:", path[-1][:2] == env.exit)
