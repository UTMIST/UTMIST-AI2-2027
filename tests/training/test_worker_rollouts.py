import _thread
import multiprocessing
import threading
import time
from pathlib import Path

import gymnasium
import numpy as np
import pytest
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.policies import ActorCriticPolicy
from stable_baselines3.common.torch_layers import BaseFeaturesExtractor

from ai2.game import CameraResolution
from ai2.training import (
    CheckpointDirectory,
    OpponentsCfg,
    SelfPlayLatest,
    WeightedOpponent,
    plot_results,
)
from ai2.training.rollout_worker import PolicyBlueprint, Trajectory, policy_weights
from ai2.training.rollouts import learn_in_workers
from ai2.training.vec_env import CLOSE_TIMEOUT_SECONDS, EnvFactory, WorkerError, build_rollout_workers
from tests.training.test_vec_env import FromCheckpoint, make_cartpole, no_rewards
from tests.training.toy_env import ScriptedEpisodes

STEPS = 24


class DoubledExtractor(BaseFeaturesExtractor):
    """A network that only exists in this module, as a participant's would."""

    def __init__(self, observation_space: gymnasium.spaces.Box) -> None:
        super().__init__(observation_space, 8)
        self.layer = torch.nn.Linear(observation_space.shape[0], 8)

    def forward(self, observations: torch.Tensor) -> torch.Tensor:
        return torch.tanh(self.layer(observations)) * 2


class ExplodingEnv(ScriptedEpisodes):
    def step(self, action: np.ndarray) -> tuple[np.ndarray, float, bool, bool, dict[str, object]]:
        raise RuntimeError("env blew up")


def evaluate(policy: ActorCriticPolicy, trajectory: Trajectory) -> tuple[np.ndarray, np.ndarray]:
    with torch.no_grad():
        values, log_probs, _ = policy.evaluate_actions(
            torch.as_tensor(trajectory.observations), torch.as_tensor(trajectory.actions)
        )
    return values.numpy().ravel(), log_probs.numpy()


def test_workers_play_each_rollout_with_the_weights_they_were_just_sent() -> None:
    workers = build_rollout_workers(ScriptedEpisodes, 2)
    try:
        model = PPO(
            "MlpPolicy", workers, device="cpu", policy_kwargs={"features_extractor_class": DoubledExtractor}
        )
        workers.install_policy(PolicyBlueprint.of(model))

        before = workers.collect(policy_weights(model.policy), STEPS)
        with torch.no_grad():
            for parameter in model.policy.parameters():
                parameter.add_(0.3)
        after = workers.collect(policy_weights(model.policy), STEPS)
    finally:
        workers.close()

    for trajectory in before + after:
        assert len(trajectory.rewards) == STEPS
    for trajectory in after:
        values, log_probs = evaluate(model.policy, trajectory)
        np.testing.assert_allclose(trajectory.values, values, atol=1e-5)
        np.testing.assert_allclose(trajectory.log_probs, log_probs, atol=1e-5)
    stale_values, _ = evaluate(model.policy, before[0])
    assert np.abs(stale_values - before[0].values).max() > 1e-2


def test_workers_start_from_different_random_streams() -> None:
    workers = build_rollout_workers(ScriptedEpisodes, 2)
    try:
        model = PPO("MlpPolicy", workers, device="cpu")
        workers.install_policy(PolicyBlueprint.of(model))
        first, second = workers.collect(policy_weights(model.policy), STEPS)
    finally:
        workers.close()

    assert not np.allclose(first.actions, second.actions)


def test_ppo_learns_cartpole_with_rollouts_played_in_workers(tmp_path: Path) -> None:
    workers = build_rollout_workers(make_cartpole, 2)
    try:
        model = PPO("MlpPolicy", workers, n_steps=128, batch_size=64, learning_rate=1e-3, device="cpu")
        learn_in_workers(model, workers, 20_000, monitor_file=tmp_path / "run.monitor.csv")
    finally:
        workers.close()

    mean_reward = np.mean([episode["r"] for episode in model.ep_info_buffer or []])
    assert mean_reward > 100  # an untrained policy averages about 22
    assert model.num_timesteps == 79 * 2 * 128
    assert plot_results(tmp_path) == tmp_path / "Learning Curve.png"


def test_a_worker_that_raises_is_named_and_every_process_exits() -> None:
    already_running = multiprocessing.active_children()
    workers = build_rollout_workers(ExplodingEnv, 2)
    try:
        model = PPO("MlpPolicy", workers, device="cpu")
        workers.install_policy(PolicyBlueprint.of(model))
        with pytest.raises(WorkerError, match=r"worker 0 \(pid \d+, exit code 1\)"):
            workers.collect(policy_weights(model.policy), STEPS)
    finally:
        workers.close()

    assert set(multiprocessing.active_children()) <= set(already_running)


def test_rollout_workers_see_self_play_checkpoints_saved_after_they_started(tmp_path: Path) -> None:
    checkpoints = CheckpointDirectory(tmp_path, "run")
    opponents = OpponentsCfg({"self_play": WeightedOpponent(1, SelfPlayLatest(FromCheckpoint, checkpoints))})
    workers = build_rollout_workers(EnvFactory(no_rewards, opponents, CameraResolution.LOW), 2)
    try:
        workers.reset()
        (checkpoints.path / "rl_model_10_steps.zip").write_text("x")
        workers.reset()
    finally:
        workers.close()

    assert (checkpoints.path / "loaded.txt").read_text().split() == ["rl_model_10_steps.zip"] * 2


def test_interrupting_a_collection_shuts_the_workers_down_without_waiting_for_their_rollouts() -> None:
    already_running = multiprocessing.active_children()
    workers = build_rollout_workers(ScriptedEpisodes, 2)
    model = PPO("MlpPolicy", workers, device="cpu")
    workers.install_policy(PolicyBlueprint.of(model))
    interrupt = threading.Timer(0.5, _thread.interrupt_main)
    interrupt.start()

    with pytest.raises(KeyboardInterrupt):
        workers.collect(policy_weights(model.policy), 100_000)
    started = time.monotonic()
    workers.close()

    assert time.monotonic() - started < CLOSE_TIMEOUT_SECONDS / 2
    assert set(multiprocessing.active_children()) <= set(already_running)
