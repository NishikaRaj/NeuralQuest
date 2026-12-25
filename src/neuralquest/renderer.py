
from neuralquest.grid_environment import GridWorld


def render_grid(env):
    """
    Visually display the current GridWorld environment.
    """

    print("\n" + "=" * 30)
    print("          NEURALQUEST")
    print("=" * 30)

    for row in range(env.rows):

        line = ""

        for col in range(env.cols):

            position = (row, col)

            if position == env.agent_position:
                cell = " A "

            elif position in env.obstacles:
                cell = " # "

            elif position == env.objective and not env.has_objective:
                cell = " G "

            elif position == env.exit:
                cell = " E "

            else:
                cell = " . "

            line += cell

        print(line)

    print("=" * 30)
    print("Agent position:", env.agent_position)
    print("Objective collected:", env.has_objective)
    print("Steps taken:", env.current_step)
    print("=" * 30)


if __name__ == "__main__":

    env = GridWorld()

    env.reset()

    render_grid(env)
