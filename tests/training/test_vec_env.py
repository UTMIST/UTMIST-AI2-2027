import random
import signal
from collections.abc import Iterator
from pathlib import Path

import gymnasium
import numpy as np
import pytest
import torch
from stable_baselines3.common.vec_env import VecEnv

from ai2.agents import ConstantAgent
from ai2.game import CameraResolution
from ai2.training import (
    CheckpointDirectory,
    OpponentsCfg,
    RewardManager,
    SelfPlayLatest,
    WeightedOpponent,
    plot_results,
)
from ai2.training.vec_env import EnvFactory, WorkerEnvFactory, Workers, build_vec_env


def make_cartpole() -> gymnasium.Env[np.ndarray, int]:
    return gymnasium.make("CartPole-v1")


class FromCheckpoint(ConstantAgent):
    """Stands in for a loaded checkpoint; a worker's agent cannot be inspected, so it leaves a note."""

    def __init__(self, *, file_path: Path) -> None:
        super().__init__()
        with (file_path.parent / "loaded.txt").open("a") as notes:
            notes.write(f"{file_path.name}\n")


def no_rewards() -> RewardManager:
    return RewardManager({})


@pytest.fixture(scope="module")
def game_workers(tmp_path_factory: pytest.TempPathFactory) -> Iterator[tuple[VecEnv, CheckpointDirectory]]:
    checkpoints = CheckpointDirectory(tmp_path_factory.mktemp("self_play"), "run")
    opponents = OpponentsCfg({"self_play": WeightedOpponent(1, SelfPlayLatest(FromCheckpoint, checkpoints))})
    vec_env = build_vec_env(EnvFactory(no_rewards, opponents, CameraResolution.LOW), 2, None)
    yield vec_env, checkpoints
    vec_env.close()


# The first reset differs only by a coin flip for the spawn side; weapon spawn positions are continuous.
FRAMES_UNTIL_FIRST_WEAPON_SPAWN = 750


def test_envs_run_in_worker_processes_that_start_from_different_random_states(
    game_workers: tuple[VecEnv, CheckpointDirectory],
) -> None:
    vec_env, _ = game_workers
    assert isinstance(vec_env.venv, Workers)  # type: ignore[attr-defined]

    vec_env.reset()
    idle = np.zeros((2, *vec_env.action_space.shape), dtype=np.float32)
    trajectories = np.array([vec_env.step(idle)[0] for _ in range(FRAMES_UNTIL_FIRST_WEAPON_SPAWN)])

    assert not np.array_equal(trajectories[:, 0], trajectories[:, 1])


def test_workers_see_checkpoints_saved_after_they_started(
    game_workers: tuple[VecEnv, CheckpointDirectory],
) -> None:
    vec_env, checkpoints = game_workers
    notes = checkpoints.path / "loaded.txt"
    vec_env.reset()
    assert not notes.exists()

    (checkpoints.path / "rl_model_10_steps.zip").write_text("x")
    vec_env.reset()

    assert notes.read_text().split() == ["rl_model_10_steps.zip"] * 2


def test_a_forked_worker_does_not_replay_its_parents_random_stream(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(signal, "signal", lambda *_: None)
    monkeypatch.setattr(torch, "set_num_threads", lambda _: None)
    worker = WorkerEnvFactory(make_cartpole)

    streams = []
    for _ in range(2):
        random.seed(0)  # the state every forked child inherits
        worker()
        streams.append(random.random())

    assert streams[0] != streams[1]


def test_episodes_of_several_envs_are_logged_and_plotted(tmp_path: Path) -> None:
    monitor_file = tmp_path / "run.monitor.csv"
    vec_env = build_vec_env(make_cartpole, 2, monitor_file)
    try:
        vec_env.reset()
        for _ in range(100):
            vec_env.step(np.array([0, 1]))
    finally:
        vec_env.close()

    assert monitor_file.read_text().count("\n") > 3
    assert plot_results(tmp_path) == tmp_path / "Learning Curve.png"
