import pytest

from ai2.game import AgentLabel, SignalName, WarehouseBrawl
from ai2.training import RewardManager, RewardTerm, SignalSubscription


def constant(value: float):
    return lambda _env, **_kwargs: value


def test_process_sums_weighted_terms_and_skips_zero_weights(env: WarehouseBrawl) -> None:
    def explode(_env: object) -> float:
        raise AssertionError("zero-weight terms must not be evaluated")

    manager = RewardManager(
        {
            "a": RewardTerm(constant(2.0), weight=0.5),
            "b": RewardTerm(lambda _env, scale: scale, weight=3.0, params={"scale": 2.0}),
            "off": RewardTerm(explode, weight=0.0),
        }
    )

    assert manager.process(env) == pytest.approx(1.0 + 6.0)
    assert manager.process(env) == pytest.approx(1.0 + 6.0)
    assert manager.total_reward == pytest.approx(14.0)
    assert env.logger[0] == {"reward": "7.000", "total_reward": "14.000"}


def test_signal_rewards_are_added_once_to_the_next_step(env: WarehouseBrawl) -> None:
    manager = RewardManager(
        {"base": RewardTerm(constant(1.0), weight=1.0)},
        {
            "win": SignalSubscription(
                SignalName.WIN,
                RewardTerm(lambda _env, agent: 10.0 if agent == AgentLabel.PLAYER else -10.0, 2.0),
            )
        },
    )
    manager.subscribe_signals(env)

    win = env.signal(SignalName.WIN)
    win.emit(agent=AgentLabel.PLAYER)
    win.emit(agent=AgentLabel.OPPONENT)
    win.emit(agent="player")  # participants' own code may still pass the plain string

    assert manager.process(env) == pytest.approx(1.0 + 20.0 - 20.0 + 20.0)
    assert manager.process(env) == pytest.approx(1.0)
    assert env.logger[0]["reward"] == "1.000", "signal rewards are not part of the per-step log value"


def test_reset_clears_total_and_pending_signal_rewards(env: WarehouseBrawl) -> None:
    manager = RewardManager(None, {"win": SignalSubscription(SignalName.WIN, RewardTerm(constant(5.0), 1.0))})
    manager.subscribe_signals(env)
    manager.process(env)
    env.signal(SignalName.WIN).emit(agent=AgentLabel.PLAYER)

    manager.reset()

    assert manager.total_reward == 0.0
    assert manager.process(env) == 0.0
