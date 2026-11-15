import gymnasium
import numpy as np
import pytest
from stable_baselines3.common.monitor import Monitor

from ai2.agents import Agent, ConstantAgent
from ai2.game import WarehouseBrawl


class RecordingAgent(Agent):
    initialized_with_env = False

    def _initialize(self) -> None:
        self.initialized_with_env = self.env is not None

    def predict(self, obs: np.ndarray) -> np.ndarray:
        return obs


def test_get_env_info_binds_spaces_then_initializes(env: WarehouseBrawl) -> None:
    agent = RecordingAgent()

    assert not agent.initialized
    agent.get_env_info(env)

    assert agent.initialized and agent.initialized_with_env
    assert agent.act_helper is env.act_helper and agent.obs_helper is env.obs_helper
    assert agent.action_space is env.action_space and agent.env is env


def test_using_an_agent_before_it_is_bound_is_an_error() -> None:
    with pytest.raises(RuntimeError, match="get_env_info"):
        ConstantAgent().predict(np.zeros(1))


def test_monitor_wrapped_env_exposes_inner_helpers(env: WarehouseBrawl) -> None:
    class Inner(gymnasium.Env):  # type: ignore[type-arg]
        observation_space = env.observation_space
        action_space = env.action_space
        obs_helper = env.obs_helper
        act_helper = env.act_helper

    agent = ConstantAgent()
    agent.get_env_info(Monitor(Inner()))
    assert agent.act_helper is env.act_helper
