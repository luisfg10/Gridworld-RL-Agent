"""Ejecutable principal del proyecto."""

from config import AppConfig
from src import BasicAgent, Gridworld

if __name__ == "__main__":
    env = Gridworld()
    agent = BasicAgent(
        epsilon=AppConfig.AGENT_EPSILON,
        gamma=AppConfig.AGENT_GAMMA,
        alpha=AppConfig.AGENT_ALPHA,
        use_epsilon_decay=AppConfig.AGENT_USE_EPSILON_DECAY,
        epsilon_decay_n=AppConfig.AGENT_EPSILON_DECAY_N,
        epsilon_decay_factor=AppConfig.AGENT_EPSILON_DECAY_FACTOR,
        state_action_unseen_value=AppConfig.AGENT_STATE_ACTION_UNSEEN_VALUE
    )
    agent.run(
        env=env,
        episodes=AppConfig.N_EPISODES,
        save_run=True,
        load_saved_run=AppConfig.LOAD_SAVED_RUN
    )
