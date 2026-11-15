import random
from functools import partial
from pathlib import Path

import numpy as np
import pytest

from ai2.agents import Agent, BasedAgent, ClockworkAgent, ConstantAgent, SB3Agent
from ai2.game import PlayerStats, Result, WarehouseBrawl
from ai2.match import match_result, run_match
from ai2.match import runner as runner_module
from ai2.training import RewardManager, RewardTerm, SelfPlayWarehouseBrawl

FIXTURE = Path(__file__).parents[1] / "golden" / "fixtures" / "match_stats_seed7.npy"


def test_recorded_match_is_reproduced_exactly() -> None:
    random.seed(7)
    stats = run_match(BasedAgent(), ClockworkAgent(), max_timesteps=900)

    actual = [
        stats.match_time,
        stats.player1.damage_taken,
        stats.player1.damage_done,
        stats.player1.lives_left,
        stats.player2.damage_taken,
        stats.player2.damage_done,
        stats.player2.lives_left,
        stats.player1_result.value,
    ]
    np.testing.assert_array_equal(actual, np.load(FIXTURE))


def test_the_same_seed_replays_the_same_match_whatever_ran_before() -> None:
    def play(seed: int) -> object:
        return run_match(BasedAgent(), ClockworkAgent(), max_timesteps=900, seed=seed)

    first = play(7)
    for earlier_seed in range(3):
        random.seed(earlier_seed)
        assert play(7) == first


@pytest.mark.parametrize(
    ("lives_1", "lives_2", "expected"),
    [(3, 1, Result.WIN), (1, 3, Result.LOSS), (2, 2, Result.DRAW)],
)
def test_result_is_decided_by_lives_left(lives_1: int, lives_2: int, expected: Result) -> None:
    assert match_result(PlayerStats(0, 0, lives_1), PlayerStats(0, 0, lives_2)) is expected


def test_idle_match_that_times_out_is_a_draw_and_reports_game_time() -> None:
    stats = run_match(ConstantAgent, partial(ConstantAgent), max_timesteps=45)

    assert stats.player1_result is Result.DRAW
    assert stats.player1.lives_left == stats.player2.lives_left
    assert stats.match_time == pytest.approx(45 / 30)


def test_reward_manager_is_reset_and_processed_once_per_step() -> None:
    manager = RewardManager({"tick": RewardTerm(lambda _env: 1.0, weight=1.0)})
    manager.process(WarehouseBrawl())  # leave a non-zero total for the match to reset
    assert manager.total_reward == 1.0

    run_match(ConstantAgent(), ConstantAgent(), max_timesteps=20, reward_manager=manager)

    assert manager.total_reward == 20.0


def test_agents_are_reset_before_the_match_starts() -> None:
    class CountingAgent(ConstantAgent):
        resets = 0

        def reset(self) -> None:
            self.resets += 1

    agents = [CountingAgent(), CountingAgent()]
    run_match(agents[0], agents[1], max_timesteps=3)
    assert [agent.resets for agent in agents] == [1, 1]


def test_the_environment_is_closed_when_an_agent_raises(monkeypatch: pytest.MonkeyPatch) -> None:
    closed: list[bool] = []

    class RecordingEnv(WarehouseBrawl):
        def close(self) -> None:
            closed.append(True)
            super().close()

    class Crashing(Agent):
        def predict(self, obs: np.ndarray) -> np.ndarray:
            raise RuntimeError("agent crashed")

    monkeypatch.setattr(runner_module, "WarehouseBrawl", RecordingEnv)

    with pytest.raises(RuntimeError, match="agent crashed"):
        run_match(Crashing(), ConstantAgent(), max_timesteps=5)

    assert closed == [True]


def test_seeded_matches_with_a_stochastic_sb3_agent_replay_exactly() -> None:
    agent = SB3Agent(model_kwargs={"n_steps": 64, "batch_size": 32, "n_epochs": 1}, fresh=True)
    agent.get_env_info(SelfPlayWarehouseBrawl())

    def play() -> object:
        return run_match(agent, BasedAgent(), max_timesteps=600, seed=3)

    assert play() == play()
