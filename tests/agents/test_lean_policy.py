from collections.abc import Callable
from pathlib import Path

import gymnasium
import numpy as np
import pytest
import torch
from stable_baselines3 import PPO

from ai2.agents import CustomAgent, MLPExtractor, SB3Agent
from ai2.agents.lean_policy import LeanActor
from ai2.training import SelfPlayWarehouseBrawl

TINY_PPO = {"n_steps": 64, "batch_size": 32, "n_epochs": 1}
ACTIONS = 40


def sb3_agent(file_path: Path | None = None) -> SB3Agent:
    return SB3Agent(file_path=file_path, model_kwargs=TINY_PPO)


def custom_agent(file_path: Path | None = None) -> CustomAgent:
    return CustomAgent(file_path=file_path, extractor=MLPExtractor, model_kwargs=TINY_PPO)


def observations(env: SelfPlayWarehouseBrawl) -> list[np.ndarray]:
    rng = np.random.default_rng(0)
    return [rng.uniform(env.observation_space.low, env.observation_space.high) for _ in range(ACTIONS)]


@pytest.mark.parametrize("make_agent", [sb3_agent, custom_agent])
def test_the_lean_action_is_the_one_model_predict_gives_from_the_same_random_state(
    make_agent: Callable[..., SB3Agent], gym_env: SelfPlayWarehouseBrawl, tmp_path: Path
) -> None:
    agent = make_agent()
    agent.get_env_info(gym_env)
    agent.save(tmp_path / "m")
    twin = make_agent(tmp_path / "m.zip")
    twin.get_env_info(gym_env)

    assert LeanActor.for_policy(agent.model.policy) is not None
    torch.manual_seed(7)
    lean = [agent.predict(obs) for obs in observations(gym_env)]
    torch.manual_seed(7)
    reference = [twin.model.predict(obs)[0] for obs in observations(gym_env)]

    for ours, theirs in zip(lean, reference, strict=True):
        assert ours.dtype == theirs.dtype and ours.shape == theirs.shape
        np.testing.assert_array_equal(ours, theirs)


def test_a_policy_with_discrete_actions_is_left_to_sb3() -> None:
    model = PPO("MlpPolicy", gymnasium.make("CartPole-v1"), n_steps=8, batch_size=8, device="cpu")

    assert LeanActor.for_policy(model.policy) is None
