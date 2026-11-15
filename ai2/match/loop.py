"""The frame loop shared by headless and interactive matches."""

from collections.abc import Callable

from stable_baselines3.common.utils import set_random_seed

from ai2.agents import Agent
from ai2.game import WarehouseBrawl


def play_episode(
    env: WarehouseBrawl,
    agent_1: Agent | Callable[[], Agent],
    agent_2: Agent | Callable[[], Agent],
    max_timesteps: int,
    on_step: Callable[[], bool],
    *,
    seed: int | None = None,
) -> None:
    """Reset `env` and step it until the game ends, `max_timesteps` pass or `on_step` returns False.

    A `seed` makes the whole match repeatable.
    """
    if seed is not None:
        # Seeds `random` (which the engine draws from), numpy and torch (which SB3 agents sample from).
        set_random_seed(seed)
    observations, _ = env.reset()
    player_1, player_2 = _ready(agent_1, env), _ready(agent_2, env)
    obs_1, obs_2 = observations[0], observations[1]

    for _ in range(max_timesteps):
        action = {0: player_1.predict(obs_1), 1: player_2.predict(obs_2)}
        observations, _, terminated, truncated, _ = env.step(action)
        obs_1, obs_2 = observations[0], observations[1]
        if not on_step() or terminated or truncated:
            break


def _ready(agent: Agent | Callable[[], Agent], env: WarehouseBrawl) -> Agent:
    built = agent if isinstance(agent, Agent) else agent()
    if not built.initialized:
        built.get_env_info(env)
    built.reset()
    return built
