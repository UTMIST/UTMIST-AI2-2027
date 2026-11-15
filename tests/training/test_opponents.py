import random
from collections import Counter
from pathlib import Path

import pytest
from stable_baselines3 import PPO

from ai2.agents import Agent, ConstantAgent, RandomAgent, SB3Agent
from ai2.game import WarehouseBrawl
from ai2.training import (
    AgentOpponent,
    CheckpointDirectory,
    CheckpointMode,
    OpponentsCfg,
    SelfPlayLatest,
    SelfPlayRandom,
    SelfPlayWarehouseBrawl,
    WeightedOpponent,
)


@pytest.fixture(scope="module")
def game() -> WarehouseBrawl:
    return WarehouseBrawl()


def cfg(**weights: float) -> OpponentsCfg:
    return OpponentsCfg(
        {name: WeightedOpponent(w, AgentOpponent(ConstantAgent)) for name, w in weights.items()}
    )


@pytest.mark.parametrize("weights", [{}, {"a": 0.0}, {"a": -1.0, "b": 2.0}])
def test_invalid_weights_are_rejected(weights: dict[str, float]) -> None:
    with pytest.raises(ValueError, match=r"at least one|non-negative"):
        cfg(**weights)


def test_sampling_follows_the_weights_and_resamples_every_call(game: WarehouseBrawl) -> None:
    built: list[str] = []

    def tracked(name: str, weight: float) -> WeightedOpponent:
        def factory() -> Agent:
            built.append(name)
            return ConstantAgent()

        return WeightedOpponent(weight, AgentOpponent(factory))

    opponents = OpponentsCfg(
        {"heavy": tracked("heavy", 9), "light": tracked("light", 1), "never": tracked("never", 0)}
    )

    random.seed(0)
    for _ in range(500):
        assert opponents.sample(game).initialized

    counts = Counter(built)
    assert counts["never"] == 0
    assert 0.85 < counts["heavy"] / 500 < 0.95


def test_default_cfg_mixes_random_and_idle_opponents(game: WarehouseBrawl) -> None:
    random.seed(1)
    kinds = {type(OpponentsCfg().sample(game)) for _ in range(60)}
    assert kinds == {RandomAgent, ConstantAgent}


class FromCheckpoint(ConstantAgent):
    """Stands in for an agent loaded from a checkpoint; remembers which one."""

    def __init__(self, *, file_path: Path) -> None:
        super().__init__()
        self.file_path = file_path


def resume_directory(tmp_path: Path, steps: list[int]) -> CheckpointDirectory:
    run = tmp_path / "run"
    run.mkdir()
    for step in steps:
        (run / f"rl_model_{step}_steps.zip").write_text("x")
    return CheckpointDirectory(tmp_path, "run", mode=CheckpointMode.RESUME)


def test_self_play_without_checkpoints_falls_back_to_constant_agent(
    game: WarehouseBrawl, tmp_path: Path
) -> None:
    opponent = SelfPlayLatest(FromCheckpoint, CheckpointDirectory(tmp_path, "run")).create(game)
    assert isinstance(opponent, ConstantAgent) and not isinstance(opponent, FromCheckpoint)
    assert opponent.initialized


class RotatedAwayDirectory(CheckpointDirectory):
    """Lists a checkpoint that the trainer deletes before the opponent can open it."""

    def latest(self) -> Path:
        return self.path / "rl_model_5_steps.zip"


def test_self_play_falls_back_to_constant_agent_when_the_checkpoint_rotated_away_meanwhile(
    tmp_path: Path,
) -> None:
    checkpoints = RotatedAwayDirectory(tmp_path, "run")

    opponent = SelfPlayLatest(SB3Agent, checkpoints).create(SelfPlayWarehouseBrawl())

    assert type(opponent) is ConstantAgent


def test_self_play_falls_back_to_constant_agent_when_the_checkpoint_is_not_a_readable_model(
    tmp_path: Path,
) -> None:
    checkpoints = resume_directory(tmp_path, [5])

    opponent = SelfPlayLatest(SB3Agent, checkpoints).create(SelfPlayWarehouseBrawl())

    assert type(opponent) is ConstantAgent


def test_self_play_picks_up_a_checkpoint_saved_after_the_opponent_was_built(tmp_path: Path) -> None:
    env = SelfPlayWarehouseBrawl()
    checkpoints = CheckpointDirectory(tmp_path, "run")
    self_play = SelfPlayLatest(SB3Agent, checkpoints)
    assert type(self_play.create(env)) is ConstantAgent

    saved = checkpoints.save(PPO("MlpPolicy", env, n_steps=64, batch_size=32))

    opponent = self_play.create(env)
    assert isinstance(opponent, SB3Agent) and opponent.file_path == saved


def test_self_play_loads_the_real_checkpoint_it_chose(tmp_path: Path) -> None:
    env = SelfPlayWarehouseBrawl()
    (tmp_path / "run").mkdir()
    checkpoint = tmp_path / "run" / "rl_model_64_steps.zip"
    PPO("MlpPolicy", env, n_steps=64, batch_size=32).save(checkpoint)
    checkpoints = CheckpointDirectory(tmp_path, "run", mode=CheckpointMode.RESUME)

    opponent = SelfPlayLatest(SB3Agent, checkpoints).create(env)

    assert isinstance(opponent, SB3Agent) and opponent.file_path == checkpoint


def test_self_play_latest_and_random_pick_from_the_saved_checkpoints(
    game: WarehouseBrawl, tmp_path: Path
) -> None:
    checkpoints = resume_directory(tmp_path, [10, 300, 2000])
    run = tmp_path / "run"

    latest = SelfPlayLatest(FromCheckpoint, checkpoints).create(game)
    assert isinstance(latest, FromCheckpoint) and latest.file_path == run / "rl_model_2000_steps.zip"

    random.seed(3)
    picked = {
        SelfPlayRandom(FromCheckpoint, checkpoints).create(game).file_path.name  # type: ignore[attr-defined]
        for _ in range(40)
    }
    assert picked == {f"rl_model_{step}_steps.zip" for step in (10, 300, 2000)}
