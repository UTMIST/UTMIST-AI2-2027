import logging
import multiprocessing
import re
from pathlib import Path

import numpy as np
import pytest
from stable_baselines3 import PPO

from ai2.agents import ConstantAgent, RecurrentPPOAgent, SB3Agent
from ai2.training import (
    AgentOpponent,
    CheckpointDirectory,
    CheckpointMode,
    CollectionMode,
    OpponentsCfg,
    RewardManager,
    RewardTerm,
    SelfPlayLatest,
    SelfPlayRandom,
    SelfPlayWarehouseBrawl,
    TrainLogging,
    WeightedOpponent,
    WorkerError,
    damage_interaction_reward,
    plot_results,
    train,
)

TINY_PPO = {"n_steps": 64, "batch_size": 32, "n_epochs": 1}
IDLE = OpponentsCfg({"idle": WeightedOpponent(1, AgentOpponent(ConstantAgent))})


def make_rewards() -> RewardManager:
    return RewardManager({"damage": RewardTerm(damage_interaction_reward, 1.0)})


def explode(_env: object) -> float:
    raise RuntimeError("reward blew up")


def make_exploding_rewards() -> RewardManager:
    return RewardManager({"explode": RewardTerm(explode, 1.0)})


def steps_in(path: Path) -> int:
    match = re.search(r"_(\d+)_steps\.zip$", path.name)
    assert match
    return int(match.group(1))


def test_training_runs_end_to_end_and_checkpoints_can_be_reloaded_for_self_play(tmp_path: Path) -> None:
    agent = SB3Agent(model_kwargs=TINY_PPO, fresh=True)
    checkpoints = CheckpointDirectory(tmp_path, "smoke", max_saved=2)

    train(agent, make_rewards, checkpoints, IDLE, save_freq=100, train_timesteps=200,
          train_logging=TrainLogging.TO_FILE)  # fmt: skip

    saved = sorted((tmp_path / "smoke").glob("*.zip"))
    assert len(saved) == 2
    assert len(list((tmp_path / "smoke").glob("*monitor.csv"))) == 1
    assert checkpoints.latest() == max(saved, key=steps_in)

    env = SelfPlayWarehouseBrawl(opponent_cfg=IDLE)
    opponent = SelfPlayLatest(SB3Agent, checkpoints).create(env)
    obs, _ = env.reset()
    assert isinstance(opponent, SB3Agent) and opponent.file_path == checkpoints.latest()
    assert env.action_space.contains(opponent.predict(obs).astype(np.float32))


def test_parallel_training_in_worker_processes_against_self_play_checkpoints(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    checkpoints = CheckpointDirectory(tmp_path, "parallel")
    opponents = OpponentsCfg({"self_play": WeightedOpponent(1, SelfPlayRandom(SB3Agent, checkpoints))})
    agent = SB3Agent(model_kwargs=TINY_PPO, fresh=True)
    already_running = multiprocessing.active_children()

    with caplog.at_level(logging.INFO):
        train(agent, make_rewards, checkpoints, opponents, num_envs=2, save_freq=51, train_timesteps=128,
              train_logging=TrainLogging.TO_FILE)  # fmt: skip

    assert "IN_WORKERS" in caplog.text
    assert len(list(checkpoints.path.glob("*monitor.csv"))) == 1
    assert agent.model.n_envs == 2 and agent.model.num_timesteps == 128
    # 64 steps per update shared by 2 envs; the count moves 2 at a time so 51 is stepped over, not hit
    assert agent.model.n_steps == 32
    assert [steps_in(path) for path in checkpoints.checkpoints()] == [52, 102, 128]
    assert set(multiprocessing.active_children()) <= set(already_running)


def test_worker_processes_are_closed_when_training_fails(tmp_path: Path) -> None:
    already_running = multiprocessing.active_children()

    with pytest.raises(WorkerError, match="worker 0"):
        train(SB3Agent(model_kwargs=TINY_PPO, fresh=True), make_exploding_rewards, None, IDLE,
              num_envs=2, train_timesteps=64, train_logging=TrainLogging.NONE)  # fmt: skip

    assert set(multiprocessing.active_children()) <= set(already_running)


def test_worker_processes_are_closed_when_per_frame_training_fails() -> None:
    already_running = multiprocessing.active_children()

    with pytest.raises(EOFError):  # the worker died; the trainer sees its pipe close
        train(SB3Agent(model_kwargs=TINY_PPO, fresh=True), make_exploding_rewards, None, IDLE,
              num_envs=2, train_timesteps=64, train_logging=TrainLogging.NONE,
              collection=CollectionMode.PER_FRAME)  # fmt: skip

    assert set(multiprocessing.active_children()) <= set(already_running)


def test_a_run_trained_with_one_env_resumes_with_two(tmp_path: Path) -> None:
    first = SB3Agent(model_kwargs=TINY_PPO, fresh=True)
    train(first, make_rewards, CheckpointDirectory(tmp_path, "resume"), IDLE, save_freq=64,
          train_timesteps=128, train_logging=TrainLogging.NONE)  # fmt: skip

    checkpoints = CheckpointDirectory(tmp_path, "resume", mode=CheckpointMode.RESUME)
    resumed = SB3Agent(file_path=checkpoints.latest(), model_kwargs=TINY_PPO)
    train(resumed, make_rewards, checkpoints, IDLE, num_envs=2, save_freq=64, train_timesteps=128,
          train_logging=TrainLogging.NONE)  # fmt: skip

    assert [steps_in(path) for path in checkpoints.checkpoints()] == [64, 128, 192, 256]
    reloaded = PPO.load(checkpoints.latest())
    assert reloaded.num_timesteps == 256 and reloaded.n_envs == 2 and reloaded.n_steps == 32


def test_a_run_collected_per_frame_resumes_with_collection_in_workers(tmp_path: Path) -> None:
    first = SB3Agent(model_kwargs=TINY_PPO, fresh=True)
    train(first, make_rewards, CheckpointDirectory(tmp_path, "modes"), IDLE, num_envs=2, save_freq=64,
          train_timesteps=64, train_logging=TrainLogging.NONE,
          collection=CollectionMode.PER_FRAME)  # fmt: skip

    checkpoints = CheckpointDirectory(tmp_path, "modes", mode=CheckpointMode.RESUME)
    resumed = SB3Agent(file_path=checkpoints.latest(), model_kwargs=TINY_PPO)
    train(resumed, make_rewards, checkpoints, IDLE, num_envs=2, save_freq=64, train_timesteps=64,
          train_logging=TrainLogging.NONE, collection=CollectionMode.IN_WORKERS)  # fmt: skip

    assert [steps_in(path) for path in checkpoints.checkpoints()] == [64, 128]


def test_recurrent_policies_train_in_several_envs_by_predicting_every_frame(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    agent = RecurrentPPOAgent(model_kwargs={"n_steps": 32, "batch_size": 16, "n_epochs": 1}, fresh=True)
    checkpoints = CheckpointDirectory(tmp_path, "lstm")

    with caplog.at_level(logging.INFO):
        train(agent, make_rewards, checkpoints, IDLE, num_envs=2, save_freq=1000, train_timesteps=32,
              train_logging=TrainLogging.NONE)  # fmt: skip

    assert "PER_FRAME" in caplog.text
    assert [steps_in(path) for path in checkpoints.checkpoints()] == [32]


def test_resumed_runs_number_their_checkpoints_by_the_models_own_step_count(tmp_path: Path) -> None:
    first = SB3Agent(model_kwargs=TINY_PPO, fresh=True)
    train(first, make_rewards, CheckpointDirectory(tmp_path, "resume"), IDLE, save_freq=64,
          train_timesteps=128, train_logging=TrainLogging.NONE)  # fmt: skip

    for _ in range(2):
        checkpoints = CheckpointDirectory(tmp_path, "resume", mode=CheckpointMode.RESUME)
        resumed = SB3Agent(file_path=checkpoints.latest(), model_kwargs=TINY_PPO)
        train(resumed, make_rewards, checkpoints, IDLE, save_freq=64, train_timesteps=128,
              train_logging=TrainLogging.NONE)  # fmt: skip

    saved = sorted((tmp_path / "resume").glob("*.zip"), key=steps_in)
    assert [steps_in(path) for path in saved] == [64, 128, 192, 256, 320, 384]
    for path in saved:
        assert PPO.load(path).num_timesteps == steps_in(path)


def test_interrupted_training_still_saves_a_final_checkpoint(tmp_path: Path) -> None:
    class InterruptingAgent(ConstantAgent):
        calls = 0

        def predict(self, obs: np.ndarray) -> np.ndarray:
            self.calls += 1
            if self.calls > 10:
                raise KeyboardInterrupt
            return super().predict(obs)

    opponents = OpponentsCfg({"x": WeightedOpponent(1, AgentOpponent(InterruptingAgent))})
    checkpoints = CheckpointDirectory(tmp_path, "interrupted")

    train(SB3Agent(model_kwargs=TINY_PPO, fresh=True), make_rewards, checkpoints, opponents,
          save_freq=1000, train_timesteps=500, train_logging=TrainLogging.NONE)  # fmt: skip

    assert [steps_in(path) for path in checkpoints.checkpoints()] == [10]
    assert PPO.load(checkpoints.latest()).num_timesteps == 10


def test_training_without_logging_creates_no_log_directory(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("TMPDIR", str(tmp_path))
    train(SB3Agent(model_kwargs=TINY_PPO, fresh=True), make_rewards, None, IDLE, train_timesteps=64,
          train_logging=TrainLogging.NONE)  # fmt: skip
    assert list(tmp_path.iterdir()) == []


def test_num_envs_must_be_positive() -> None:
    with pytest.raises(ValueError, match="num_envs"):
        train(SB3Agent(model_kwargs=TINY_PPO, fresh=True), make_rewards, num_envs=0)


def test_plot_results_writes_a_learning_curve(tmp_path: Path) -> None:
    rows = "\n".join(
        f"{reward},{length},{index}.0" for index, (reward, length) in enumerate([(1, 10), (3, 10), (2, 10)])
    )
    (tmp_path / "monitor.csv").write_text('#{"t_start": 0, "env_id": null}\nr,l,t\n' + rows + "\n")

    output = plot_results(tmp_path)

    assert output == tmp_path / "Learning Curve.png" and output.stat().st_size > 0


def test_plot_results_without_finished_episodes_is_skipped(tmp_path: Path) -> None:
    (tmp_path / "monitor.csv").write_text('#{"t_start": 0, "env_id": null}\nr,l,t\n')
    assert plot_results(tmp_path) is None


def test_training_twice_on_one_agent_continues_the_same_model(tmp_path: Path) -> None:
    agent = SB3Agent(model_kwargs=TINY_PPO, fresh=True)
    checkpoints = CheckpointDirectory(tmp_path, "twice", max_saved=None)

    train(agent, make_rewards, checkpoints, IDLE, save_freq=64, train_timesteps=64,
          train_logging=TrainLogging.NONE)  # fmt: skip
    model = agent.model
    train(agent, make_rewards, checkpoints, IDLE, save_freq=64, train_timesteps=64,
          train_logging=TrainLogging.NONE)  # fmt: skip

    assert agent.model is model and model.num_timesteps == 128
    assert [steps_in(path) for path in checkpoints.checkpoints()] == [64, 128]
