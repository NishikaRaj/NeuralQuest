
from neuralquest.grid_environment import GridWorld
from neuralquest.dqn_agent import DQNAgent


def collect_experience(agent, env, episodes=1):

    total_experiences = 0

    for episode in range(episodes):

        # Reset environment
        state = env.reset()

        terminated = False
        truncated = False

        episode_reward = 0
        episode_steps = 0

        while not (terminated or truncated):

            # Agent chooses an action
            action = agent.select_action(state)

            # Environment executes the action
            next_state, reward, terminated, truncated, info = (
                env.step(action)
            )

            # Store experience in replay buffer
            agent.replay_buffer.add(
                state,
                action,
                reward,
                next_state,
                terminated
            )

            # Update tracking variables
            state = next_state
            episode_reward += reward
            episode_steps += 1
            total_experiences += 1

        print(f"Episode: {episode + 1}")
        print(f"Total reward: {episode_reward}")
        print(f"Steps: {episode_steps}")
        print(f"Objective collected: {info['has_objective']}")
        print(f"Experiences stored: {total_experiences}")
        print("-" * 35)


if __name__ == "__main__":

    env = GridWorld()
    agent = DQNAgent()

    collect_experience(
        agent=agent,
        env=env,
        episodes=5
    )

    print("\nReplay Buffer Summary")
    print("---------------------")
    print("Total stored experiences:", len(agent.replay_buffer))
