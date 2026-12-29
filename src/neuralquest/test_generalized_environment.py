
from neuralquest.layout_generator import (
    generate_random_obstacles,
    is_solvable
)

from neuralquest.generalized_grid_environment import (
    GeneralizedGridWorld
)


print("GENERALIZED ENVIRONMENT INTEGRATION TEST")
print("=" * 50)

for seed in range(5):

    print(f"\nTesting layout {seed + 1}")

    # Generate a valid obstacle layout
    obstacles = generate_random_obstacles(
        seed=seed,
        obstacle_count=6
    )

    # Confirm BFS solvability
    assert is_solvable(obstacles)

    # Load layout into generalized environment
    env = GeneralizedGridWorld(obstacles=obstacles)

    # Reset environment
    observation = env.reset()

    # Verify observation dimensions
    assert len(observation) == 28

    # Verify obstacle map
    expected_map = [
        int((row, col) in obstacles)
        for row in range(5)
        for col in range(5)
    ]

    assert observation[3:] == expected_map

    print("Solvable:", True)
    print("Obstacle count:", len(obstacles))
    print("Observation size:", len(observation))
    print("Obstacle map matches:", True)

    # Test one RIGHT action
    next_state, reward, terminated, truncated, info = (
        env.step(3)
    )

    assert len(next_state) == 28

    print("Action test: Passed")
    print("Next position:", info["position"])


print("\n" + "=" * 50)
print("ALL INTEGRATION TESTS PASSED!")
