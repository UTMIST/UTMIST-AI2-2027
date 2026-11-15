import numpy as np
import pytest

from ai2.agents import Agent, ConstantAgent
from ai2.game import AgentLabel, SignalName
from ai2.training import (
    AgentOpponent,
    OpponentsCfg,
    RewardManager,
    RewardTerm,
    SelfPlayWarehouseBrawl,
    SignalSubscription,
    WeightedOpponent,
)


def idle_opponents(factory: type[Agent] | None = None) -> OpponentsCfg:
    return OpponentsCfg({"idle": WeightedOpponent(1, AgentOpponent(factory or ConstantAgent))})


def test_step_before_reset_is_an_error() -> None:
    env = SelfPlayWarehouseBrawl(opponent_cfg=idle_opponents())
    with pytest.raises(RuntimeError, match="reset"):
        env.step(env.action_space.sample())


def test_reset_and_step_follow_the_gym_contract() -> None:
    env = SelfPlayWarehouseBrawl(opponent_cfg=idle_opponents())

    obs, info = env.reset()
    assert obs.shape == env.observation_space.shape and info == {}
    obs, reward, terminated, truncated, _ = env.step(env.action_space.sample())

    assert obs.shape == env.observation_space.shape and obs.dtype == env.observation_space.dtype
    assert reward == 0 and not terminated and not truncated


def test_reward_manager_drives_rewards_and_is_reset_each_episode() -> None:
    manager = RewardManager({"one": RewardTerm(lambda _env: 1.0, weight=2.0)})
    env = SelfPlayWarehouseBrawl(manager, idle_opponents())
    env.reset()
    for _ in range(3):
        _, reward, *_ = env.step(env.action_space.sample())
        assert reward == 2.0
    assert manager.total_reward == 6.0

    env.reset()
    assert manager.total_reward == 0.0


def test_signal_rewards_arrive_with_the_next_step() -> None:
    manager = RewardManager(
        None, {"win": SignalSubscription(SignalName.WIN, RewardTerm(lambda _env, agent: 7.0, 1.0))}
    )
    env = SelfPlayWarehouseBrawl(manager, idle_opponents())
    env.reset()

    env.game.signal(SignalName.WIN).emit(agent=AgentLabel.PLAYER)
    _, reward, *_ = env.step(env.action_space.sample())
    _, next_reward, *_ = env.step(env.action_space.sample())

    assert (reward, next_reward) == (7.0, 0.0)


def test_a_new_opponent_is_built_and_reset_on_every_episode() -> None:
    built: list[Agent] = []

    class CountingAgent(ConstantAgent):
        resets = 0

        def reset(self) -> None:
            self.resets += 1

    def factory() -> Agent:
        built.append(CountingAgent())
        return built[-1]

    env = SelfPlayWarehouseBrawl(
        opponent_cfg=OpponentsCfg({"x": WeightedOpponent(1, AgentOpponent(factory))})
    )
    env.reset()
    env.reset()

    assert len(built) == 2 and built[0] is not built[1]
    assert [agent.resets for agent in built] == [1, 1]  # type: ignore[attr-defined]


def test_render_returns_an_image() -> None:
    env = SelfPlayWarehouseBrawl(opponent_cfg=idle_opponents())
    env.reset()
    env.step(env.action_space.sample())
    assert isinstance(env.render(), np.ndarray)
